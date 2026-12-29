"""`nomikos fetch` and `nomikos transcribe`: parsing, the offline guard, and the writers.

Network-free by construction: the Hub cache points at an empty temporary
directory and the real Hub client is replaced with one that fails the test if
it is ever asked to download.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from PIL import Image

from nomikos_inference.cli import local_models
from nomikos_inference.cli.main import build_parser
from nomikos_inference.cli.main import main as cli_main
from nomikos_inference.cli.page_xml import PAGE_NAMESPACE, page_regions, page_xml, plain_text
from nomikos_inference.contracts.segment import SegmentBlock, SegmentLine, SegmentRunResponse
from nomikos_inference.contracts.transcribe import (
    TranscribeBatchLineResult,
    TranscribeBatchRunResponse,
    TranscribeRunResponse,
)
from nomikos_inference.hub import client as hub_client_module

NS = {"p": PAGE_NAMESPACE}


@pytest.fixture(autouse=True)
def _empty_offline_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from nomikos_inference.registry import set_active_registry_path

    cache = tmp_path / "cache"
    monkeypatch.setenv("HF_CACHE_ROOT", str(cache))
    monkeypatch.setenv("NOMIKOS_HOME", str(tmp_path / "nomikos_home"))
    monkeypatch.setenv("NOMIKOS_REGISTRY_OFFLINE", "1")
    # Set so monkeypatch restores it: `transcribe` writes it for its own process.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    def _no_network(self: object, repo_id: str, revision: str, local_dir: Path) -> None:
        raise AssertionError(f"tried to download {repo_id}@{revision}")

    monkeypatch.setattr(hub_client_module.HuggingFaceHubClient, "snapshot_download", _no_network)
    hub_client_module.set_default_hub_client(None)
    set_active_registry_path(None)
    yield cache
    hub_client_module.set_default_hub_client(None)
    set_active_registry_path(None)


def _png(path: Path, size: tuple[int, int] = (40, 30)) -> Path:
    Image.new("L", size, color=255).save(path)
    return path


# --- argument parsing ---------------------------------------------------------


def test_transcribe_defaults() -> None:
    args = build_parser().parse_args(
        ["transcribe", "a.jpg", "b.png", "--model", "greek-calamari-v1"]
    )
    assert args.images == [Path("a.jpg"), Path("b.png")]
    assert args.segmenter == "blla-segment"
    assert args.out is None
    assert args.format == ("xml", "txt")


def test_transcribe_format_and_out() -> None:
    args = build_parser().parse_args(
        [
            "transcribe",
            "a.tif",
            "--model",
            "m",
            "--segmenter",
            "ppocr-segment",
            "--out",
            "o",
            "--format",
            "TXT",
        ]
    )
    assert args.format == ("txt",)
    assert args.segmenter == "ppocr-segment"
    assert args.out == Path("o")


@pytest.mark.parametrize(
    "argv",
    [
        ["transcribe", "a.jpg"],  # --model is required
        ["transcribe", "--model", "m"],  # at least one image
        ["transcribe", "a.jpg", "--model", "m", "--format", "pdf"],
        ["fetch", "--all", "--list"],
    ],
)
def test_bad_arguments_exit(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(argv)
    assert exc.value.code == 2


def test_fetch_takes_model_ids() -> None:
    args = build_parser().parse_args(["fetch", "greek-calamari-v1", "blla-segment"])
    assert args.models == ["greek-calamari-v1", "blla-segment"]
    assert not args.all and not args.list


def test_fetch_without_models_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["fetch"]) == 1
    assert "name at least one model" in capsys.readouterr().err


def test_cli_startup_imports_no_model_dependencies() -> None:
    # The pairing and upgrade integration tests install the wheel with --no-deps
    # and only `rich`; registering fetch and transcribe must not change that.
    probe = (
        "import sys, nomikos_inference.cli.main; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & "
        "{'pydantic', 'yaml', 'numpy', 'PIL', 'huggingface_hub', 'onnxruntime'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


# --- offline guard ------------------------------------------------------------


def test_resolve_offline_names_the_fetch_command() -> None:
    with pytest.raises(local_models.ModelNotCached) as exc:
        local_models.resolve("greek-v2", offline=True)
    assert "run: nomikos fetch greek-v2" in str(exc.value)
    # Registry id aliases resolve to the same model and display name.
    assert local_models.canonical_id("greek-v2") == "greek-bibocr-v2"
    assert local_models.canonical_id("syriac-west-v2") == "west_syriac-bibocr-v2"
    assert (
        local_models.canonical_id("syriac-west-v2-experimental")
        == "west_syriac-bibocr-v2-experimental"
    )
    assert (
        local_models.canonical_id("syriac-east-v2-experimental")
        == "east_syriac-bibocr-v2-experimental"
    )
    assert local_models.canonical_id("greek-bibocr-v2") == "greek-bibocr-v2"


def test_transcribe_uncached_model_fails_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    image = _png(tmp_path / "page.png")
    status = cli_main(["transcribe", str(image), "--model", "greek-bibocr-v2"])
    err = capsys.readouterr().err
    assert status == 1
    assert "run: nomikos fetch seg-v1" in err
    assert not (tmp_path / "page.xml").exists()
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_transcribe_rejects_a_segment_model_as_recognizer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    image = _png(tmp_path / "page.png")
    status = cli_main(
        ["transcribe", str(image), "--model", "ppocr-segment", "--segmenter", "blla-segment"]
    )
    # The segmenter is checked first and is not cached either; the error names it.
    assert status == 1
    assert "run: nomikos fetch seg-v1" in capsys.readouterr().err
    monkeypatch.setattr(local_models, "resolve", _fake_resolve_checking_task)
    assert cli_main(["transcribe", str(image), "--model", "ppocr-segment"]) == 1
    assert "is a segment model, not a transcribe model" in capsys.readouterr().err


def _fake_resolve_checking_task(model_id: str, *, task: object = None, offline: bool) -> None:
    local_models.model_entry(model_id, task=task)  # type: ignore[arg-type]


def test_transcribe_rejects_pdf_and_unknown_suffix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "notes.gif").write_bytes(b"GIF89a")
    status = cli_main(
        ["transcribe", str(tmp_path / "scan.pdf"), str(tmp_path / "notes.gif"), "--model", "m"]
    )
    err = capsys.readouterr().err
    assert status == 1
    assert "convert to images first" in err
    assert "not a jpg, png or tif image" in err


def test_fetch_list_reports_nothing_downloaded(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["fetch", "--list"]) == 0
    out = capsys.readouterr().out
    rows = [line.split() for line in out.splitlines()[1:] if line.strip()]
    assert rows and all(row[-1] == "no" for row in rows)
    assert {
        "seg-v1",
        "seg-v2",
        "syriac-v2",
        "greek-v2",
        "armenian-v2",
        "coptic-v2",
        "syriac-west-v2",
        "syriac-west-v2-experimental",
        "syriac-east-v2-experimental",
    } == {row[0] for row in rows}


def test_fetch_unknown_model_fails_with_one_line(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["fetch", "no-such-model"]) == 1
    err = capsys.readouterr().err.strip()
    assert err.count("\n") == 0
    assert "unknown model 'no-such-model'" in err


# --- writers ------------------------------------------------------------------

SYRIAC = "ܒܫܡ ܐܒܐ"


def _segment() -> SegmentRunResponse:
    def line(external_id: str, order: int, block: str | None, y: float) -> SegmentLine:
        return SegmentLine(
            external_id=external_id,
            order=order,
            block_external_id=block,
            baseline={"points": [[1.4, y], [30.6, y]]},
            points=[[1.0, y - 5], [30.0, y - 5], [30.0, y + 1], [1.0, y + 1]],
        )

    return SegmentRunResponse(
        blocks=[
            SegmentBlock(
                external_id="b2", order=1, box={"points": [[0, 20], [40, 20], [40, 30], [0, 30]]}
            ),
            SegmentBlock(
                external_id="b1", order=0, box={"points": [[0, 0], [40, 0], [40, 19], [0, 19]]}
            ),
        ],
        # Deliberately out of reading order, with one line whose block is unknown.
        lines=[
            line("l3", 0, "b2", 25),
            line("l2", 1, "b1", 15),
            line("l1", 0, "b1", 8),
            line("lx", 0, "missing", 29),
        ],
    )


def test_page_xml_is_well_formed_with_lines_in_reading_order() -> None:
    segment = _segment()
    regions = page_regions(segment, ["third", None, "first", SYRIAC])
    xml = page_xml(
        regions, image_filename="page.png", image_width=40, image_height=30, creator="test"
    )
    root = ET.fromstring(xml)  # noqa: S314 - parses this test's own output

    assert root.tag == f"{{{PAGE_NAMESPACE}}}PcGts"
    page = root.find("p:Page", NS)
    assert page is not None and page.get("imageWidth") == "40"
    region_ids = [region.get("id") for region in page.findall("p:TextRegion", NS)]
    refs = [
        ref.get("regionRef")
        for ref in page.findall("p:ReadingOrder/p:OrderedGroup/p:RegionRefIndexed", NS)
    ]
    assert region_ids == refs == ["r1", "r2", "r3"]

    lines = page.findall("p:TextRegion/p:TextLine", NS)
    assert len(lines) == 4
    texts = [line.findtext("p:TextEquiv/p:Unicode", namespaces=NS) for line in lines]
    assert texts == ["first", None, "third", SYRIAC]  # rtl text kept exactly as given
    first = lines[0]
    assert first.find("p:Coords", NS).get("points") == "1,3 30,3 30,9 1,9"
    assert first.find("p:Baseline", NS).get("points") == "1,8 31,8"


def test_plain_text_has_one_line_per_text_line() -> None:
    regions = page_regions(_segment(), ["third", None, "first", SYRIAC])
    assert plain_text(regions) == f"first\n\nthird\n{SYRIAC}\n"


def test_page_regions_requires_aligned_texts() -> None:
    with pytest.raises(ValueError):
        page_regions(_segment(), ["only one"])


def test_transcribe_writes_outputs_from_a_fake_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from nomikos_inference.jobs import runner

    segment = _segment()

    def fake_run_model(*, task: object, registry_model_id: str, params: object = None, **_: object):
        if registry_model_id == "blla-segment":
            return segment
        results = [
            TranscribeBatchLineResult(
                line_id=line["line_id"],
                line_index=line["line_index"],
                output=_response(line["line_id"]),
            )
            for line in params["lines"]  # type: ignore[index]
        ]
        return TranscribeBatchRunResponse(lines=results)

    monkeypatch.setattr(local_models, "resolve", lambda *_a, **_k: None)
    monkeypatch.setattr(runner, "run_model", fake_run_model)
    image = _png(tmp_path / "page.png")
    out = tmp_path / "out"

    status = cli_main(["transcribe", str(image), "--model", "greek-calamari-v1", "--out", str(out)])

    assert status == 0
    progress = capsys.readouterr().out.strip()
    assert progress.startswith(f"{image}: 4 lines, ")
    assert progress.endswith(f"-> {out / 'page.xml'}, {out / 'page.txt'}")
    assert (out / "page.txt").read_text(encoding="utf-8") == "l1\nl2\nl3\nlx\n"
    written = ET.parse(out / "page.xml")  # noqa: S314 - parses this test's own output
    assert len(written.getroot().findall(".//p:TextLine", NS)) == 4


def _response(text: str) -> TranscribeRunResponse:
    from nomikos_inference.contracts.transcribe import CharacterConfidence

    return TranscribeRunResponse(
        text=text,
        confidence=0.9,
        character_confidences=[CharacterConfidence(char=c, confidence=0.9) for c in text],
    )
