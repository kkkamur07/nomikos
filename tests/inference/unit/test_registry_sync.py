"""Tests for auto-updating model registry sync, caching, and CI validation."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from nomikos_inference.cli.main import main as cli_main
from nomikos_inference.registry import (
    DEFAULT_REGISTRY_PATH,
    load_registry,
    set_active_registry_path,
)
from nomikos_inference.registry.sync import (
    REGISTRY_ENDPOINT_PATH,
    registry_cache_path,
    sync_and_activate_registry,
    sync_registry,
)
from nomikos_inference.registry.validate import validate_registry_sync

REMOTE_MODEL_ID = "latin-bibocr-v2"
REMOTE_REGISTRY_YAML = f"""
models:
  {REMOTE_MODEL_ID}:
    display_name: latin-v2
    task: transcribe
    architecture: bibocr
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 12
    versions:
      stable:
        weights_source: hf://nomikos-project/latin-htr-bibocr@stable
        hub_revision: {"a" * 40}
        artifact_sha256: {"b" * 64}
  blla-segment:
    display_name: seg-v1
    task: segment
    architecture: blla
    device: cpu
    host_eligibility: local
    versions:
      stable:
        weights_source: hf://nomikos-project/segmentation-blla@stable
        hub_revision: {"c" * 40}
        artifact_sha256: {"d" * 64}
""".lstrip()


@pytest.fixture(autouse=True)
def _clean_registry_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOMIKOS_REGISTRY_CACHE_PATH", raising=False)
    monkeypatch.delenv("NOMIKOS_REGISTRY_OFFLINE", raising=False)
    monkeypatch.delenv("INFERENCE_REGISTRY_PATH", raising=False)
    monkeypatch.setenv("NOMIKOS_HOME", str(tmp_path / "nomikos_home"))
    set_active_registry_path(None)
    yield
    set_active_registry_path(None)


class _RegistryServer:
    def __init__(self, body: str, *, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.requests: list[dict[str, str | None]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path != REGISTRY_ENDPOINT_PATH:
                    self.send_response(404)
                    self.end_headers()
                    return
                if_none_match = self.headers.get("If-None-Match")
                parent.requests.append({"path": self.path, "if_none_match": if_none_match})
                if parent.status != 200:
                    self.send_response(parent.status)
                    self.end_headers()
                    return
                etag = f'"{hashlib.sha256(parent.body.encode("utf-8")).hexdigest()}"'
                if if_none_match == etag:
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return
                payload = parent.body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/yaml; charset=utf-8")
                self.send_header("ETag", etag)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _RegistryServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def test_registry_cache_path_uses_home_and_respects_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NOMIKOS_HOME", raising=False)
    monkeypatch.delenv("NOMIKOS_REGISTRY_CACHE_PATH", raising=False)
    assert registry_cache_path() == Path.home() / ".nomikos" / "registry-cache.yaml"

    custom_home = tmp_path / "custom-home"
    monkeypatch.setenv("NOMIKOS_HOME", str(custom_home))
    assert registry_cache_path() == custom_home / "registry-cache.yaml"

    explicit = tmp_path / "explicit" / "reg.yaml"
    monkeypatch.setenv("NOMIKOS_REGISTRY_CACHE_PATH", str(explicit))
    assert registry_cache_path() == explicit


def test_sync_fetches_caches_and_reuses_etag_304() -> None:
    with _RegistryServer(REMOTE_REGISTRY_YAML) as server:
        first = sync_registry(api_url=server.url)
        assert first.source == "remote"
        assert first.updated is True
        assert first.path == registry_cache_path()
        assert first.path.is_file()
        assert REMOTE_MODEL_ID in load_registry(first.path).models

        second = sync_registry(api_url=server.url)
        assert second.source == "cache"
        assert second.updated is False
        assert second.path == first.path
        assert len(server.requests) == 2
        assert server.requests[1]["if_none_match"] is not None


def test_sync_falls_back_to_cache_then_bundled_when_unreachable() -> None:
    # No cache yet, unreachable server -> bundled registry.yaml.
    result = sync_registry(api_url="http://127.0.0.1:1", timeout=0.5)
    assert result.source == "bundled"
    assert result.path == DEFAULT_REGISTRY_PATH
    assert result.error is not None

    # Populate cache, then make server unreachable -> falls back to valid cache.
    with _RegistryServer(REMOTE_REGISTRY_YAML) as server:
        synced = sync_registry(api_url=server.url)
        assert synced.source == "remote"

    offline_result = sync_registry(api_url="http://127.0.0.1:1", timeout=0.5)
    assert offline_result.source == "cache"
    assert offline_result.path == registry_cache_path()
    assert REMOTE_MODEL_ID in load_registry(offline_result.path).models


def test_sync_rejects_invalid_remote_yaml_without_corrupting_cache() -> None:
    with _RegistryServer(REMOTE_REGISTRY_YAML) as server:
        assert sync_registry(api_url=server.url).source == "remote"

    with _RegistryServer("models:\n  broken: {task: not-a-task}\n") as bad_server:
        result = sync_registry(api_url=bad_server.url)
        assert result.source == "cache"
        assert result.error is not None
        assert REMOTE_MODEL_ID in load_registry(result.path).models


def test_sync_respects_inference_registry_path_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override = tmp_path / "override.yaml"
    override.write_text(REMOTE_REGISTRY_YAML, encoding="utf-8")
    monkeypatch.setenv("INFERENCE_REGISTRY_PATH", str(override))

    result = sync_registry(api_url="http://127.0.0.1:1")
    assert result.source == "override"
    assert result.path == override


def test_sync_and_activate_makes_nomikos_fetch_list_see_live_models(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _RegistryServer(REMOTE_REGISTRY_YAML) as server:
        status = cli_main(["fetch", "--list", "--api-url", server.url])
    assert status == 0
    out = capsys.readouterr().out
    assert "latin-v2" in out
    assert "seg-v1" in out


def test_sync_and_activate_offline_env_skips_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOMIKOS_REGISTRY_OFFLINE", "1")
    result = sync_and_activate_registry(api_url="http://127.0.0.1:1")
    assert result.source == "bundled"
    assert result.error is None


def test_validate_registry_sync_passes_for_active_repo() -> None:
    assert validate_registry_sync() == []


def test_validate_registry_sync_flags_archived_v1_model(tmp_path: Path) -> None:
    bad_registry = tmp_path / "registry.yaml"
    bad_registry.write_text(
        DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8")
        + f"""
  greek-calamari-v1:
    display_name: greek-v1
    task: transcribe
    architecture: calamari
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 0
    versions:
      stable:
        weights_source: hf://nomikos-project/greek-htr-calamari@stable
        hub_revision: {"a" * 40}
        artifact_sha256: {"b" * 64}
""",
        encoding="utf-8",
    )
    errors = validate_registry_sync(bad_registry)
    assert any("greek-calamari-v1" in err for err in errors)


@pytest.mark.parametrize(
    ("archived_id", "display_name"),
    [
        ("west_syriac-bibocr-v2-experimental", "syriac-west-v2-experimental"),
        ("east_syriac-bibocr-v2-experimental", "syriac-east-v2-experimental"),
    ],
)
def test_validate_registry_sync_flags_archived_experimental_model(
    tmp_path: Path, archived_id: str, display_name: str
) -> None:
    bad_registry = tmp_path / "registry.yaml"
    bad_registry.write_text(
        DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8")
        + f"""
  {archived_id}:
    display_name: {display_name}
    task: transcribe
    architecture: bibocr
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 12
    versions:
      stable:
        weights_source: hf://nomikos-project/syriac-htr-calamari@stable
        hub_revision: {"a" * 40}
        artifact_sha256: {"b" * 64}
""",
        encoding="utf-8",
    )
    errors = validate_registry_sync(bad_registry)
    assert any(archived_id in err for err in errors)
