"""`nomikos transcribe`: segment and transcribe page images on this machine, offline.

Nothing here talks to the platform or to the Hub. `HF_HUB_OFFLINE=1` is set for
this process before anything could import `huggingface_hub`, and every model is
resolved through a client that refuses to download, so a missing model is a
one-line error naming `nomikos fetch` rather than a silent download over a slow
connection.

Default segmenter: `blla-segment` (kraken's BLLA, the platform's preselected
segmenter). The registry has no field tying a recognizer to a segmenter, so the
choice does not depend on `--model`; `--segmenter` overrides it.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from nomikos_inference.cli import console as ui
from nomikos_inference.cli.version import DISTRIBUTION_NAME, installed_version

DEFAULT_SEGMENTER = "blla-segment"
FORMATS = ("xml", "txt")
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})


def _formats(raw: str) -> tuple[str, ...]:
    chosen = tuple(dict.fromkeys(part.strip().lower() for part in raw.split(",") if part.strip()))
    unknown = [part for part in chosen if part not in FORMATS]
    if unknown or not chosen:
        raise argparse.ArgumentTypeError(
            f"choose from {','.join(FORMATS)} (comma separated), got {raw!r}"
        )
    return chosen


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "images", nargs="+", type=Path, metavar="IMAGE", help="Page images (jpg, png, tif)."
    )
    parser.add_argument(
        "--model",
        required=True,
        metavar="MODEL",
        help="Transcription model id, as `nomikos fetch --list` names it.",
    )
    parser.add_argument(
        "--segmenter",
        default=DEFAULT_SEGMENTER,
        metavar="MODEL",
        help=f"Segmentation model id. Defaults to {DEFAULT_SEGMENTER}.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="Where to write the results. Defaults to each image's own folder.",
    )
    parser.add_argument(
        "--format",
        type=_formats,
        default=FORMATS,
        metavar="FORMATS",
        help="Comma-separated outputs: xml (PAGE XML 2019), txt (one line per text line). "
        "Defaults to xml,txt.",
    )
    parser.add_argument(
        "--api-url",
        metavar="URL",
        help="Platform to sync the model registry from when online. Defaults to $NOMIKOS_API_URL, then the hosted API.",
    )


def _image_problem(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "PDF is not supported; convert to images first"
    if suffix not in IMAGE_SUFFIXES:
        return "not a jpg, png or tif image"
    if not path.is_file():
        return "no such file"
    return None


def _transcribe_one(
    image_path: Path,
    *,
    model: str,
    segmenter: str,
    out_dir: Path,
    formats: tuple[str, ...],
) -> tuple[int, list[Path]]:
    from PIL import Image

    from nomikos_inference.cli import local_models, page_xml
    from nomikos_inference.contracts.common import InferenceTask
    from nomikos_inference.contracts.segment import SegmentRunResponse
    from nomikos_inference.contracts.transcribe import TranscribeBatchRunResponse
    from nomikos_inference.jobs.runner import run_model

    image_bytes = image_path.read_bytes()
    segment = run_model(
        task=InferenceTask.segment,
        registry_model_id=segmenter,
        registry_tag=local_models.REGISTRY_TAG,
        image_bytes=image_bytes,
    )
    if not isinstance(segment, SegmentRunResponse):
        raise ValueError(f"{segmenter} did not return a segmentation")

    texts: list[str | None] = [None] * len(segment.lines)
    if segment.lines:
        # Never call transcribe without lines: with none it reads the whole
        # image as a single line, which is not what an empty page means.
        lines = [
            {"line_id": line.external_id, "line_index": index, "points": line.points}
            for index, line in enumerate(segment.lines)
        ]
        result = run_model(
            task=InferenceTask.transcribe,
            registry_model_id=model,
            registry_tag=local_models.REGISTRY_TAG,
            image_bytes=image_bytes,
            params={"lines": lines},
        )
        if not isinstance(result, TranscribeBatchRunResponse):
            raise ValueError(f"{model} did not return line transcriptions")
        for line_result in result.lines:
            if line_result.output is not None:
                texts[line_result.line_index] = line_result.output.text

    regions = page_xml.page_regions(segment, texts)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if "xml" in formats:
        with Image.open(image_path) as image:
            width, height = image.size
        target = out_dir / f"{image_path.stem}.xml"
        target.write_bytes(
            page_xml.page_xml(
                regions,
                image_filename=image_path.name,
                image_width=width,
                image_height=height,
                creator=f"{DISTRIBUTION_NAME} {installed_version()} ({segmenter}, {model})",
            )
        )
        written.append(target)
    if "txt" in formats:
        target = out_dir / f"{image_path.stem}.txt"
        target.write_text(page_xml.plain_text(regions), encoding="utf-8")
        written.append(target)
    return len(segment.lines), written


def run(args: argparse.Namespace) -> int:
    caller_offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    # Before anything below can import huggingface_hub, which reads it once.
    os.environ["HF_HUB_OFFLINE"] = "1"
    # One line deep, like `run`: the CLI starts with only `rich` installed
    # (the pairing and upgrade tests install the wheel with --no-deps), so the
    # registry and its pydantic models load only when this command runs.
    from nomikos_inference.cli import local_models
    from nomikos_inference.contracts.common import InferenceTask
    from nomikos_inference.registry.sync import activated_registry

    errors = ui.err()

    problems = [(path, _image_problem(path)) for path in args.images]
    bad = [(path, problem) for path, problem in problems if problem]
    if bad:
        for path, problem in bad:
            errors.print(ui.value(f"nomikos transcribe: {path}: {problem}"), soft_wrap=True)
        return ui.EXIT_FAILED

    with activated_registry(
        api_url=getattr(args, "api_url", None),
        offline=caller_offline,
    ):
        try:
            resolved_segmenter = local_models.resolve(
                args.segmenter, task=InferenceTask.segment, offline=True
            )
            resolved_model = local_models.resolve(
                args.model, task=InferenceTask.transcribe, offline=True
            )
        except (local_models.LocalModelError, ValueError, OSError) as exc:
            errors.print(ui.value(f"nomikos transcribe: {exc}"), soft_wrap=True)
            return ui.EXIT_FAILED
        local_models.forbid_downloads()

        model_id = (
            resolved_model.registry_model_id
            if resolved_model is not None
            else local_models.canonical_id(args.model)
        )
        segmenter_id = (
            resolved_segmenter.registry_model_id
            if resolved_segmenter is not None
            else local_models.canonical_id(args.segmenter)
        )

        console = ui.out()
        failed = 0
        for image_path in args.images:
            out_dir = args.out if args.out is not None else image_path.parent
            started = time.monotonic()
            try:
                count, written = _transcribe_one(
                    image_path,
                    model=model_id,
                    segmenter=segmenter_id,
                    out_dir=out_dir,
                    formats=args.format,
                )
            except (ValueError, OSError) as exc:
                failed += 1
                errors.print(ui.value(f"nomikos transcribe: {image_path}: {exc}"), soft_wrap=True)
                continue
            seconds = time.monotonic() - started
            console.print(
                ui.value(
                    f"{image_path}: {count} lines, {seconds:.1f}s -> "
                    + ", ".join(str(path) for path in written)
                ),
                soft_wrap=True,
            )
        return ui.EXIT_FAILED if failed else ui.EXIT_OK


__all__ = ["DEFAULT_SEGMENTER", "add_arguments", "run"]
