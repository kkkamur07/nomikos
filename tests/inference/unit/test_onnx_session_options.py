"""Unit tests for centralized ONNX Runtime SessionOptions and bounded caching.

These tests verify that all five ONNX adapters (``ppocr_det``, ``blla``,
``calamari``, ``bibocr``, ``ppocr_rec``) share the same thread caps, memory
arena policy, and process-wide bounded LRU session cache.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import onnxruntime as ort
import pytest

from nomikos_inference.architectures.bibocr import adapter as bibocr_adapter
from nomikos_inference.architectures.blla import blla as blla_adapter
from nomikos_inference.architectures.calamari import adapter as calamari_adapter
from nomikos_inference.architectures.ppocr_det import ppocr_det
from nomikos_inference.architectures.ppocr_rec import adapter as ppocr_rec_adapter
from nomikos_inference.architectures.shared.onnx_session import (
    DEFAULT_ORT_THREADS,
    DEFAULT_SESSION_CACHE_SIZE,
    build_session_options,
    cached_session_loader,
    clear_session_cache,
    session_cache_info,
)


class _TestUnavailableError(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _clean_ort_env_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_session_cache()
    for env_var in (
        "NOMIKOS_ORT_THREADS",
        "NOMIKOS_PPOCR_DET_THREADS",
        "NOMIKOS_ORT_CPU_MEM_ARENA",
        "NOMIKOS_ORT_SESSION_CACHE_SIZE",
    ):
        monkeypatch.delenv(env_var, raising=False)


# --- SessionOptions configuration --------------------------------------------


def test_default_session_options_cap_threads_and_disable_arena() -> None:
    options = build_session_options(ort, unavailable=_TestUnavailableError)

    assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert options.inter_op_num_threads == 1
    assert options.intra_op_num_threads == DEFAULT_ORT_THREADS
    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False


@pytest.mark.parametrize(("raw", "expected"), [("1", 1), ("2", 2), (" 8 ", 8), ("64", 64)])
def test_ort_threads_from_environment(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: int
) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_THREADS", raw)

    options = build_session_options(ort, unavailable=_TestUnavailableError)

    assert options.intra_op_num_threads == expected


@pytest.mark.parametrize("raw", ["0", "-2", "65", "fast", "2.5"])
def test_bad_ort_threads_raise(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_THREADS", raw)

    with pytest.raises(_TestUnavailableError, match="NOMIKOS_ORT_THREADS"):
        build_session_options(ort, unavailable=_TestUnavailableError)


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_cpu_mem_arena_can_be_enabled_via_env(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_CPU_MEM_ARENA", raw)

    options = build_session_options(ort, unavailable=_TestUnavailableError)

    assert options.enable_cpu_mem_arena is True
    assert options.enable_mem_pattern is True


@pytest.mark.parametrize("raw", ["0", "false", "FALSE", "no", "off", ""])
def test_cpu_mem_arena_falsy_values_keep_arena_off(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_CPU_MEM_ARENA", raw)

    options = build_session_options(ort, unavailable=_TestUnavailableError)

    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False


@pytest.mark.parametrize("raw", ["maybe", "2", "enabled"])
def test_bad_cpu_mem_arena_raises(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_CPU_MEM_ARENA", raw)

    with pytest.raises(_TestUnavailableError, match="NOMIKOS_ORT_CPU_MEM_ARENA"):
        build_session_options(ort, unavailable=_TestUnavailableError)


# --- Per-adapter integration with SessionOptions -----------------------------


def _make_fake_ort_session(
    records: list[dict[str, object]],
    *,
    metadata: dict[str, str] | None = None,
    inputs: list[SimpleNamespace] | None = None,
    outputs: list[SimpleNamespace] | None = None,
) -> type:
    class FakeORTSession:
        def __init__(
            self, path: str, sess_options: object = None, providers: object = None
        ) -> None:
            records.append(
                {
                    "path": path,
                    "options": sess_options,
                    "providers": providers,
                }
            )

        def get_modelmeta(self) -> SimpleNamespace:
            return SimpleNamespace(custom_metadata_map=metadata or {})

        def get_inputs(self) -> list[SimpleNamespace]:
            return inputs or []

        def get_outputs(self) -> list[SimpleNamespace]:
            return outputs or []

    return FakeORTSession


def test_ppocr_det_respects_nomikos_ort_threads_and_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    records: list[dict[str, object]] = []
    monkeypatch.setattr(
        ort,
        "InferenceSession",
        _make_fake_ort_session(
            records,
            inputs=[SimpleNamespace(name="x", shape=[1, 3, None, None])],
            outputs=[SimpleNamespace(name="y", shape=[1, 1, None, None])],
        ),
    )
    artifact = tmp_path / "det.onnx"
    artifact.write_bytes(b"fake")

    monkeypatch.setenv("NOMIKOS_ORT_THREADS", "2")
    ppocr_det._load_ppocr_det_session(str(artifact), None)
    assert records[-1]["options"].intra_op_num_threads == 2
    assert records[-1]["options"].enable_cpu_mem_arena is False
    assert records[-1]["options"].enable_mem_pattern is False
    assert (
        records[-1]["options"].graph_optimization_level
        == ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    )

    # NOMIKOS_PPOCR_DET_THREADS overrides NOMIKOS_ORT_THREADS for backward compatibility.
    clear_session_cache()
    monkeypatch.setenv("NOMIKOS_PPOCR_DET_THREADS", "3")
    ppocr_det._load_ppocr_det_session(str(artifact), None)
    assert records[-1]["options"].intra_op_num_threads == 3


def test_all_other_adapters_apply_centralized_session_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_THREADS", "2")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"fake")

    cases = [
        (
            "blla",
            lambda: blla_adapter._load_blla_session(str(artifact), None),
            {
                "format": "blla-onnx-v1",
                "input_layout": "NCHW",
                "input_height": "1800",
                "input_channels": "3",
            },
            [SimpleNamespace(name="image", shape=[1, 3, 1800, None])],
            [SimpleNamespace(name="logits", shape=[1, 4, 1800, None])],
        ),
        (
            "calamari",
            lambda: calamari_adapter._load_session(str(artifact), None),
            {
                "format": "calamari-onnx-v1",
                "classes": "3",
                "line_height": "48",
                "blank_index": "0",
                "temperature": "1.0",
                "charset": json.dumps(["", "a", "b"]),
            },
            [SimpleNamespace(name="image"), SimpleNamespace(name="image_lengths")],
            [SimpleNamespace(name="logits"), SimpleNamespace(name="out_len")],
        ),
        (
            "bibocr",
            lambda: bibocr_adapter._load_session(str(artifact), None),
            {
                "format": "bibocr-onnx-v1",
                "classes": "3",
                "line_height": "48",
                "blank_index": "0",
                "input_polarity": "ink_bright",
                "paper_value": "0",
                "charset": json.dumps(["", "a", "b"]),
            },
            [SimpleNamespace(name="image"), SimpleNamespace(name="image_lengths")],
            [SimpleNamespace(name="logits"), SimpleNamespace(name="out_len")],
        ),
        (
            "ppocr_rec",
            lambda: ppocr_rec_adapter._load_session(str(artifact), None),
            {
                "format": "ppocr-rec-onnx-v1",
                "classes": "3",
                "line_height": "96",
                "pad": "16",
                "pad_fill": "255",
                "blank_index": "0",
                "temperature": "1.0",
                "input_name": "image",
                "output_names": json.dumps(["logits"]),
                "charset": json.dumps(["", "a", "b"]),
            },
            [SimpleNamespace(name="image")],
            [SimpleNamespace(name="logits")],
        ),
    ]

    for name, invoke, metadata, inputs, outputs in cases:
        clear_session_cache()
        records: list[dict[str, object]] = []
        monkeypatch.setattr(
            ort,
            "InferenceSession",
            _make_fake_ort_session(records, metadata=metadata, inputs=inputs, outputs=outputs),
        )
        invoke()
        assert len(records) == 1, f"{name} did not open a session"
        opts = records[0]["options"]
        assert records[0]["providers"] == ["CPUExecutionProvider"], name
        assert opts.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL, name
        assert opts.inter_op_num_threads == 1, name
        assert opts.intra_op_num_threads == 2, name
        assert opts.enable_cpu_mem_arena is False, name
        assert opts.enable_mem_pattern is False, name


# --- Bounded process-wide LRU session cache ----------------------------------


def test_shared_cache_bounds_sessions_across_architectures() -> None:
    opens: list[tuple[str, str]] = []

    @cached_session_loader("arch_a", unavailable=_TestUnavailableError)
    def load_a(path: str, _fp: tuple[int, int] | None = None) -> str:
        opens.append(("a", path))
        return f"a:{path}"

    @cached_session_loader("arch_b", unavailable=_TestUnavailableError)
    def load_b(path: str, _fp: tuple[int, int] | None = None) -> str:
        opens.append(("b", path))
        return f"b:{path}"

    @cached_session_loader("arch_c", unavailable=_TestUnavailableError)
    def load_c(path: str, _fp: tuple[int, int] | None = None) -> str:
        opens.append(("c", path))
        return f"c:{path}"

    assert session_cache_info().maxsize == DEFAULT_SESSION_CACHE_SIZE == 2

    # Load A then B -> both fit in the shared cache (size 2).
    assert load_a("m1.onnx") == "a:m1.onnx"
    assert load_b("m2.onnx") == "b:m2.onnx"
    assert session_cache_info().currsize == 2

    # Re-access A to promote it to MRU (making B the LRU).
    assert load_a("m1.onnx") == "a:m1.onnx"
    assert opens == [("a", "m1.onnx"), ("b", "m2.onnx")]

    # Loading C evicts B (the LRU across all architectures), keeping A and C.
    assert load_c("m3.onnx") == "c:m3.onnx"
    assert session_cache_info().currsize == 2

    # A is still cached; B must be re-opened (which evicts C).
    assert load_a("m1.onnx") == "a:m1.onnx"
    assert len(opens) == 3
    assert load_b("m2.onnx") == "b:m2.onnx"
    assert len(opens) == 4

    # Calling cache_clear() on any loader clears the shared cache.
    load_a.cache_clear()
    assert session_cache_info().currsize == 0


def test_session_cache_size_zero_disables_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_SESSION_CACHE_SIZE", "0")
    calls = 0

    @cached_session_loader("arch_z", unavailable=_TestUnavailableError)
    def load_z(path: str, _fp: tuple[int, int] | None = None) -> int:
        nonlocal calls
        calls += 1
        return calls

    assert load_z("m.onnx") == 1
    assert load_z("m.onnx") == 2
    assert session_cache_info().currsize == 0


def test_session_cache_evicts_when_fingerprint_changes() -> None:
    calls = 0

    @cached_session_loader("arch_fp", unavailable=_TestUnavailableError)
    def load_fp(path: str, _fp: tuple[int, int] | None = None) -> int:
        nonlocal calls
        calls += 1
        return calls

    assert load_fp("m.onnx", (100, 1)) == 1
    assert load_fp("m.onnx", (100, 1)) == 1
    assert load_fp("m.onnx", (100, 2)) == 2


def test_session_cache_does_not_cache_failures() -> None:
    attempts = 0

    @cached_session_loader("arch_err", unavailable=_TestUnavailableError)
    def load_err(_path: str, _fp: tuple[int, int] | None = None) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _TestUnavailableError("boom")
        return "ok"

    with pytest.raises(_TestUnavailableError, match="boom"):
        load_err("m.onnx")
    assert session_cache_info().currsize == 0
    assert load_err("m.onnx") == "ok"
    assert session_cache_info().currsize == 1


@pytest.mark.parametrize("raw", ["-1", "33", "lots"])
def test_bad_session_cache_size_raises(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("NOMIKOS_ORT_SESSION_CACHE_SIZE", raw)

    @cached_session_loader("arch_bad", unavailable=_TestUnavailableError)
    def load_bad(path: str, _fp: tuple[int, int] | None = None) -> str:
        return path

    with pytest.raises(_TestUnavailableError, match="NOMIKOS_ORT_SESSION_CACHE_SIZE"):
        load_bad("m.onnx")
