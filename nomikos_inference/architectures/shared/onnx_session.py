"""Open an ONNX Runtime CPU session with centralized options and bounded caching.

Every architecture opened its session the same way: import onnxruntime
lazily, build a CPU session, check the graph, and turn a missing runtime or
an unreadable file into the adapter's own ``...UnavailableError`` while
letting that error through untouched. This module centralizes:

* ``SessionOptions`` (sequential execution, single inter-op thread, bounded
  intra-op threads via ``NOMIKOS_ORT_THREADS``, and CPU memory arena / memory
  pattern disabled by default so peak allocations from large page scans return
  to the OS instead of staying retained in the arena forever);
* a single process-wide bounded LRU session cache (sized by
  ``NOMIKOS_ORT_SESSION_CACHE_SIZE``, default 2) shared across all
  architectures so a worker process never accumulates dozens of live sessions.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from types import ModuleType
from typing import NamedTuple, Protocol, TypeVar, cast

import numpy as np

CheckedT = TypeVar("CheckedT")

CPU_PROVIDERS = ["CPUExecutionProvider"]

ORT_THREADS_ENV = "NOMIKOS_ORT_THREADS"
ORT_CPU_MEM_ARENA_ENV = "NOMIKOS_ORT_CPU_MEM_ARENA"
ORT_SESSION_CACHE_SIZE_ENV = "NOMIKOS_ORT_SESSION_CACHE_SIZE"

DEFAULT_ORT_THREADS = 4
MIN_ORT_THREADS = 1
MAX_ORT_THREADS = 64

DEFAULT_SESSION_CACHE_SIZE = 2
MAX_SESSION_CACHE_SIZE = 32

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES = frozenset({"0", "false", "no", "off"})

_CacheKey = tuple[str, str, tuple[int, int] | None]
_SESSION_CACHE: OrderedDict[_CacheKey, object] = OrderedDict()
_SESSION_CACHE_LOCK = threading.RLock()


class SessionCacheInfo(NamedTuple):
    """Snapshot of the process-wide ONNX session cache."""

    currsize: int
    maxsize: int


class OnnxNodeArg(Protocol):
    """A graph input or output as onnxruntime describes it."""

    @property
    def name(self) -> str: ...

    @property
    def shape(self) -> Sequence[object]: ...


class OnnxModelMeta(Protocol):
    @property
    def custom_metadata_map(self) -> Mapping[str, str]: ...


class OnnxSession(Protocol):
    """The part of ``onnxruntime.InferenceSession`` the adapters use."""

    def run(
        self, output_names: list[str] | None, input_feed: Mapping[str, np.ndarray]
    ) -> Sequence[np.ndarray]: ...

    def get_inputs(self) -> Sequence[OnnxNodeArg]: ...

    def get_outputs(self) -> Sequence[OnnxNodeArg]: ...

    def get_modelmeta(self) -> OnnxModelMeta: ...


def resolve_ort_threads(
    *,
    unavailable: type[Exception],
    default: int = DEFAULT_ORT_THREADS,
    override_env: str | None = None,
) -> int:
    """Resolve ``intra_op_num_threads`` from environment variables.

    When ``override_env`` (for example ``NOMIKOS_PPOCR_DET_THREADS``) is set
    and non-empty it takes precedence over ``NOMIKOS_ORT_THREADS`` for backward
    compatibility; otherwise ``NOMIKOS_ORT_THREADS`` is used, falling back to
    ``default``.
    """
    candidates = [override_env, ORT_THREADS_ENV] if override_env else [ORT_THREADS_ENV]
    for env_name in candidates:
        raw = os.environ.get(env_name)
        if raw is None or raw.strip() == "":
            continue
        try:
            threads = int(raw.strip())
        except ValueError:
            raise unavailable(
                f"{env_name} must be an integer between {MIN_ORT_THREADS} and "
                f"{MAX_ORT_THREADS}, got {raw!r}"
            ) from None
        if not MIN_ORT_THREADS <= threads <= MAX_ORT_THREADS:
            raise unavailable(
                f"{env_name} must be an integer between {MIN_ORT_THREADS} and "
                f"{MAX_ORT_THREADS}, got {raw!r}"
            )
        return threads
    return default


def resolve_cpu_mem_arena(*, unavailable: type[Exception]) -> bool:
    """Resolve whether ONNX Runtime's CPU memory arena should be enabled.

    Disabled by default so peak workspace allocations from large page scans
    return to the OS instead of staying retained for the lifetime of the worker.
    Override with ``NOMIKOS_ORT_CPU_MEM_ARENA=1``.
    """
    raw = os.environ.get(ORT_CPU_MEM_ARENA_ENV)
    if raw is None or raw.strip() == "":
        return False
    normalized = raw.strip().lower()
    if normalized in _TRUTHY_VALUES:
        return True
    if normalized in _FALSY_VALUES:
        return False
    raise unavailable(f"{ORT_CPU_MEM_ARENA_ENV} must be a boolean (0/1/true/false), got {raw!r}")


def resolve_session_cache_size(*, unavailable: type[Exception] | None = None) -> int:
    """Resolve the process-wide ONNX session cache capacity."""
    raw = os.environ.get(ORT_SESSION_CACHE_SIZE_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_SESSION_CACHE_SIZE
    error_cls: type[Exception] = unavailable if unavailable is not None else ValueError
    try:
        size = int(raw.strip())
    except ValueError:
        raise error_cls(
            f"{ORT_SESSION_CACHE_SIZE_ENV} must be an integer between 0 and "
            f"{MAX_SESSION_CACHE_SIZE}, got {raw!r}"
        ) from None
    if not 0 <= size <= MAX_SESSION_CACHE_SIZE:
        raise error_cls(
            f"{ORT_SESSION_CACHE_SIZE_ENV} must be an integer between 0 and "
            f"{MAX_SESSION_CACHE_SIZE}, got {raw!r}"
        )
    return size


def build_session_options(
    ort: ModuleType,
    *,
    unavailable: type[Exception],
    default_threads: int = DEFAULT_ORT_THREADS,
    threads_env_override: str | None = None,
    graph_optimization_level: object | None = None,
) -> object:
    """Build standardized CPU ``onnxruntime.SessionOptions``."""
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = resolve_ort_threads(
        unavailable=unavailable,
        default=default_threads,
        override_env=threads_env_override,
    )
    enable_arena = resolve_cpu_mem_arena(unavailable=unavailable)
    options.enable_cpu_mem_arena = enable_arena
    # When the CPU arena is off, also disable memory pattern planning so
    # dynamic-shape intermediate buffers are freed cleanly back to the OS.
    options.enable_mem_pattern = enable_arena
    if graph_optimization_level is not None:
        options.graph_optimization_level = graph_optimization_level
    return options


def clear_session_cache() -> None:
    """Drop all cached ONNX sessions across all architectures."""
    with _SESSION_CACHE_LOCK:
        _SESSION_CACHE.clear()


def session_cache_info() -> SessionCacheInfo:
    """Return current occupancy and configured capacity of the shared cache."""
    with _SESSION_CACHE_LOCK:
        return SessionCacheInfo(
            currsize=len(_SESSION_CACHE),
            maxsize=resolve_session_cache_size(),
        )


def cached_session_loader(
    namespace: str,
    *,
    unavailable: type[Exception] | None = None,
) -> Callable[
    [Callable[[str, tuple[int, int] | None], CheckedT]],
    Callable[..., CheckedT],
]:
    """Bind an adapter's session loader to the shared process-wide LRU cache.

    The returned callable exposes ``cache_clear()`` and ``cache_info()`` so
    callers and tests can clear or inspect the cache just like ``@lru_cache``.
    """

    def decorator(
        loader: Callable[[str, tuple[int, int] | None], CheckedT],
    ) -> Callable[..., CheckedT]:
        @wraps(loader)
        def wrapper(
            model_path: str,
            fingerprint: tuple[int, int] | None = None,
        ) -> CheckedT:
            maxsize = resolve_session_cache_size(unavailable=unavailable)
            key: _CacheKey = (namespace, model_path, fingerprint)
            with _SESSION_CACHE_LOCK:
                if maxsize == 0:
                    _SESSION_CACHE.clear()
                    return loader(model_path, fingerprint)
                if key in _SESSION_CACHE:
                    _SESSION_CACHE.move_to_end(key)
                    return cast(CheckedT, _SESSION_CACHE[key])
                loaded = loader(model_path, fingerprint)
                _SESSION_CACHE[key] = loaded
                _SESSION_CACHE.move_to_end(key)
                while len(_SESSION_CACHE) > maxsize:
                    _SESSION_CACHE.popitem(last=False)
                return loaded

        wrapper.cache_clear = clear_session_cache  # type: ignore[attr-defined]
        wrapper.cache_info = session_cache_info  # type: ignore[attr-defined]
        return wrapper

    return decorator


def open_checked_session(
    model_path: str,
    *,
    unavailable: type[Exception],
    missing_runtime_message: str,
    load_failure_message: str,
    check: Callable[[OnnxSession], CheckedT],
    session_options: Callable[[ModuleType], object] | None = None,
) -> CheckedT:
    """Open ``model_path`` on the CPU provider and return ``check(session)``.

    ``check`` raises ``unavailable`` for a graph the adapter cannot read; that
    error, and any ``unavailable`` raised while building ``session_options``,
    propagates as it is. A missing onnxruntime becomes ``unavailable`` with
    ``missing_runtime_message`` and every other failure ``unavailable`` with
    ``load_failure_message``, the original chained as the cause.
    """
    try:
        import onnxruntime as ort

        resolved_options = (
            build_session_options(ort, unavailable=unavailable)
            if session_options is None
            else session_options(ort)
        )
        session = ort.InferenceSession(
            model_path, sess_options=resolved_options, providers=CPU_PROVIDERS
        )
        return check(session)
    except unavailable:
        raise
    except ImportError as error:
        raise unavailable(missing_runtime_message) from error
    except Exception as error:
        raise unavailable(load_failure_message) from error


__all__ = [
    "CPU_PROVIDERS",
    "DEFAULT_ORT_THREADS",
    "DEFAULT_SESSION_CACHE_SIZE",
    "MAX_ORT_THREADS",
    "MAX_SESSION_CACHE_SIZE",
    "MIN_ORT_THREADS",
    "ORT_CPU_MEM_ARENA_ENV",
    "ORT_SESSION_CACHE_SIZE_ENV",
    "ORT_THREADS_ENV",
    "OnnxModelMeta",
    "OnnxNodeArg",
    "OnnxSession",
    "SessionCacheInfo",
    "build_session_options",
    "cached_session_loader",
    "clear_session_cache",
    "open_checked_session",
    "resolve_cpu_mem_arena",
    "resolve_ort_threads",
    "resolve_session_cache_size",
    "session_cache_info",
]
