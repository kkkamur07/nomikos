"""Auto-updating model registry sync and cross-platform caching for nomikos agents.

Fetches the live ``registry.yaml`` from the configured platform API server
(``GET /inference/v1/registry`` with ETag / ``If-None-Match`` support), validates
it against :class:`RegistryDocument`, and caches it atomically under
``Path.home() / ".nomikos" / "registry-cache.yaml"`` (respecting
``NOMIKOS_REGISTRY_CACHE_PATH``, ``NOMIKOS_HOME``, and ``INFERENCE_REGISTRY_PATH``
overrides). Falls back gracefully to the existing valid cache or the bundled
``registry.yaml`` whenever offline or unreachable.
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from nomikos_inference.cli.errors import InsecurePlatformURL, PlatformError
from nomikos_inference.cli.transport import (
    _read_bounded,
    default_platform_url,
    open_request,
    require_secure_platform_url,
)
from nomikos_inference.cli.version import installed_version
from nomikos_inference.registry import (
    DEFAULT_REGISTRY_PATH,
    RegistryDocument,
    get_active_registry_path,
    load_registry,
    set_active_registry_path,
)

logger = logging.getLogger(__name__)

REGISTRY_ENDPOINT_PATH = "/inference/v1/registry"
REGISTRY_CACHE_FILENAME = "registry-cache.yaml"
REGISTRY_CACHE_PATH_ENV = "NOMIKOS_REGISTRY_CACHE_PATH"
NOMIKOS_HOME_ENV = "NOMIKOS_HOME"
INFERENCE_REGISTRY_PATH_ENV = "INFERENCE_REGISTRY_PATH"
REGISTRY_OFFLINE_ENV = "NOMIKOS_REGISTRY_OFFLINE"

REGISTRY_SYNC_TIMEOUT_SECONDS = 5.0
REGISTRY_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB ceiling on registry YAML

_TRUTHY = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class RegistrySyncResult:
    """Outcome of resolving/syncing the agent's model registry."""

    path: Path
    source: Literal["override", "remote", "cache", "bundled"]
    updated: bool = False
    error: str | None = None


def registry_cache_path() -> Path:
    """Cross-platform path for the cached live registry YAML.

    Resolution order:
    1. ``$NOMIKOS_REGISTRY_CACHE_PATH`` (explicit file path override)
    2. ``$NOMIKOS_HOME / "registry-cache.yaml"``
    3. ``Path.home() / ".nomikos" / "registry-cache.yaml"``
    """
    explicit = os.environ.get(REGISTRY_CACHE_PATH_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    home_override = os.environ.get(NOMIKOS_HOME_ENV, "").strip()
    if home_override:
        return Path(home_override).expanduser() / REGISTRY_CACHE_FILENAME
    return Path.home() / ".nomikos" / REGISTRY_CACHE_FILENAME


def _etag_path_for(cache_path: Path) -> Path:
    return cache_path.with_suffix(".etag")


def _is_env_offline() -> bool:
    return os.environ.get(REGISTRY_OFFLINE_ENV, "").strip().lower() in _TRUTHY


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text on Windows, Linux, and macOS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def _read_cached_etag(cache_path: Path) -> str | None:
    etag_path = _etag_path_for(cache_path)
    if not (cache_path.is_file() and etag_path.is_file()):
        return None
    try:
        etag = etag_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return etag or None


def _is_valid_registry_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        load_registry(path)
    except Exception:  # noqa: BLE001
        return False
    return True


def _fetch_remote_registry(
    base_url: str,
    *,
    etag: str | None = None,
    timeout: float = REGISTRY_SYNC_TIMEOUT_SECONDS,
) -> tuple[int, str | None, str | None]:
    """Fetch ``GET /inference/v1/registry``.

    Returns ``(status_code, body_text, response_etag)``.
    """
    safe_base = require_secure_platform_url(base_url)
    url = f"{safe_base}{REGISTRY_ENDPOINT_PATH}"
    # S310: safe_base passed require_secure_platform_url (https, or loopback http).
    request = urllib.request.Request(url, method="GET")  # noqa: S310
    request.add_header("Accept", "application/yaml")
    request.add_header("User-Agent", f"nomikos-inference/{installed_version()}")
    if etag:
        request.add_header("If-None-Match", etag)

    try:
        with open_request(request, timeout) as response:
            raw = _read_bounded(response, REGISTRY_MAX_BYTES, what="the model registry")
            response_etag = response.headers.get("ETag")
            return response.status, raw.decode("utf-8"), response_etag
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return 304, None, exc.headers.get("ETag") if exc.headers else etag
        raise PlatformError(f"Registry sync failed with HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise PlatformError(f"Cannot reach {safe_base}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise PlatformError(f"{safe_base} did not answer within {timeout:g}s") from exc
    except OSError as exc:
        raise PlatformError(f"Cannot reach {safe_base}: {exc}") from exc


def sync_registry(
    *,
    api_url: str | None = None,
    offline: bool = False,
    timeout: float = REGISTRY_SYNC_TIMEOUT_SECONDS,
) -> RegistrySyncResult:
    """Fetch and cache the live model registry, with graceful offline fallback.

    Order of precedence:
    1. Explicit ``INFERENCE_REGISTRY_PATH`` environment variable override.
    2. Live registry fetched from ``api_url`` (or ``$NOMIKOS_API_URL`` / default
       platform URL) when online, validated and written to
       ``registry_cache_path()``.
    3. Existing valid cached registry at ``registry_cache_path()``.
    4. Bundled ``nomikos_inference/registry.yaml``.
    """
    env_override = os.environ.get(INFERENCE_REGISTRY_PATH_ENV, "").strip()
    if env_override:
        return RegistrySyncResult(
            path=Path(env_override).expanduser(),
            source="override",
        )

    cache_path = registry_cache_path()
    fetch_error: str | None = None

    if not offline and not _is_env_offline():
        base_url = (api_url or default_platform_url()).rstrip("/")
        cached_etag = _read_cached_etag(cache_path)
        try:
            status, body_text, response_etag = _fetch_remote_registry(
                base_url, etag=cached_etag, timeout=timeout
            )
            if status == 304 and _is_valid_registry_file(cache_path):
                return RegistrySyncResult(path=cache_path, source="cache", updated=False)
            if status == 200 and body_text is not None:
                parsed = yaml.safe_load(body_text)
                RegistryDocument.model_validate(parsed)
                _atomic_write_text(cache_path, body_text)
                if response_etag:
                    with contextlib.suppress(OSError):
                        _atomic_write_text(_etag_path_for(cache_path), response_etag.strip() + "\n")
                return RegistrySyncResult(path=cache_path, source="remote", updated=True)
            fetch_error = f"unexpected status {status} from {base_url}{REGISTRY_ENDPOINT_PATH}"
        except (InsecurePlatformURL, PlatformError, ValueError, yaml.YAMLError, OSError) as exc:
            fetch_error = str(exc)
            logger.debug("Model registry sync fell back to local copy: %s", exc)

    if _is_valid_registry_file(cache_path):
        return RegistrySyncResult(
            path=cache_path,
            source="cache",
            updated=False,
            error=fetch_error,
        )

    return RegistrySyncResult(
        path=DEFAULT_REGISTRY_PATH,
        source="bundled",
        updated=False,
        error=fetch_error,
    )


def sync_and_activate_registry(
    *,
    api_url: str | None = None,
    offline: bool = False,
    timeout: float = REGISTRY_SYNC_TIMEOUT_SECONDS,
) -> RegistrySyncResult:
    """Sync the registry and activate the resolved path for this process."""
    result = sync_registry(api_url=api_url, offline=offline, timeout=timeout)
    if result.source in {"remote", "cache"}:
        set_active_registry_path(result.path)
    else:
        set_active_registry_path(None)
    return result


@contextlib.contextmanager
def activated_registry(
    *,
    api_url: str | None = None,
    offline: bool = False,
    timeout: float = REGISTRY_SYNC_TIMEOUT_SECONDS,
):
    """Sync and activate the registry for the scope of one CLI command."""
    previous = get_active_registry_path()
    try:
        yield sync_and_activate_registry(api_url=api_url, offline=offline, timeout=timeout)
    finally:
        set_active_registry_path(previous)


__all__ = [
    "INFERENCE_REGISTRY_PATH_ENV",
    "NOMIKOS_HOME_ENV",
    "REGISTRY_CACHE_FILENAME",
    "REGISTRY_CACHE_PATH_ENV",
    "REGISTRY_ENDPOINT_PATH",
    "REGISTRY_OFFLINE_ENV",
    "REGISTRY_SYNC_TIMEOUT_SECONDS",
    "RegistrySyncResult",
    "activated_registry",
    "registry_cache_path",
    "sync_and_activate_registry",
    "sync_registry",
]
