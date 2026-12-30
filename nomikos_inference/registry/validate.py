"""CI validation for ``nomikos_inference/registry.yaml`` and platform/agent sync.

Run with::

    python -m nomikos_inference.registry.validate
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from nomikos_inference import INFERENCE_ROOT
from nomikos_inference.contracts.common import HostEligibility, InferenceTask
from nomikos_inference.registry import DEFAULT_REGISTRY_PATH, load_registry

ARCHIVED_V1_TRANSCRIBE_IDS = frozenset(
    {
        "greek-calamari-v1",
        "armenian-calamari-v1",
        "coptic-calamari-v1",
        "syriac-calamari-v2",
    }
)

ARCHIVED_EXPERIMENTAL_TRANSCRIBE_IDS = frozenset(
    {
        "west_syriac-bibocr-v2-experimental",
        "east_syriac-bibocr-v2-experimental",
    }
)

ARCHIVED_TRANSCRIBE_IDS = ARCHIVED_V1_TRANSCRIBE_IDS | ARCHIVED_EXPERIMENTAL_TRANSCRIBE_IDS

REQUIRED_SEGMENT_MODELS: dict[str, str] = {
    "blla-segment": "seg-v1",
    "ppocr-segment": "seg-v2",
}


def validate_registry_sync(
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Return a list of validation errors (empty when everything is in sync)."""
    errors: list[str] = []
    root = repo_root or INFERENCE_ROOT.parent

    try:
        registry = load_registry(registry_path)
    except Exception as exc:  # noqa: BLE001
        return [f"Failed to load {registry_path}: {exc}"]

    models = registry.models

    # 1. Archived transcription models (V1 Calamari + deprecated experimental)
    # must not be in the active registry.
    for archived_id in sorted(ARCHIVED_V1_TRANSCRIBE_IDS):
        if archived_id in models:
            errors.append(
                f"Archived V1 transcription model {archived_id!r} must not appear in {registry_path}"
            )
    for archived_id in sorted(ARCHIVED_EXPERIMENTAL_TRANSCRIBE_IDS):
        if archived_id in models:
            errors.append(
                f"Archived experimental transcription model {archived_id!r} must not appear in {registry_path}"
            )

    # 2. Required segmentation models (including seg-v1) must stay active.
    for seg_id, expected_display in REQUIRED_SEGMENT_MODELS.items():
        entry = models.get(seg_id)
        if entry is None:
            errors.append(f"Required segmentation model {seg_id!r} is missing from {registry_path}")
        else:
            if entry.task != InferenceTask.segment:
                errors.append(
                    f"Model {seg_id!r} must have task 'segment', got {entry.task.value!r}"
                )
            if entry.display_name != expected_display:
                errors.append(
                    f"Model {seg_id!r} must have display_name {expected_display!r}, "
                    f"got {entry.display_name!r}"
                )

    # 3. Every active model must carry a display_name and stable tag; transcribe models must be local.
    for model_id, entry in models.items():
        if not entry.display_name:
            errors.append(f"Active model {model_id!r} must define a non-empty display_name")
        if "stable" not in entry.versions:
            errors.append(f"Active model {model_id!r} must define a 'stable' version")
        if (
            entry.task == InferenceTask.transcribe
            and entry.host_eligibility != HostEligibility.local
        ):
            errors.append(
                f"Transcribe model {model_id!r} must have host_eligibility 'local', "
                f"got {entry.host_eligibility.value!r}"
            )

    # 4. Platform seed script (scripts/platform/seed_dev_inference.py) must stay in sync.
    seed_path = root / "scripts" / "platform" / "seed_dev_inference.py"
    if seed_path.is_file():
        errors.extend(_check_seed_sync(seed_path, models))

    # 5. Platform default registry model ids (nomikos/backend/ml/application/model_hosts.py).
    model_hosts_path = root / "nomikos" / "backend" / "ml" / "application" / "model_hosts.py"
    if model_hosts_path.is_file():
        errors.extend(_check_model_hosts_sync(root, models))

    return errors


def _check_seed_sync(seed_path: Path, models: dict) -> list[str]:
    errors: list[str] = []
    scripts_dir = str(seed_path.parent)
    added = False
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
        added = True
    try:
        spec = importlib.util.spec_from_file_location("_validate_seed_dev_inference", seed_path)
        if spec is None or spec.loader is None:
            return [f"Could not load {seed_path}"]
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001
        return [f"Failed to import {seed_path}: {exc}"]
    finally:
        if added and scripts_dir in sys.path:
            sys.path.remove(scripts_dir)

    seeded_ids: set[str] = set()
    for expected_task, pairs in (
        (InferenceTask.segment, getattr(module, "SEGMENT_MODELS", ())),
        (InferenceTask.transcribe, getattr(module, "TRANSCRIBE_MODELS", ())),
    ):
        for registry_id, display_name in pairs:
            seeded_ids.add(registry_id)
            entry = models.get(registry_id)
            if entry is None:
                errors.append(
                    f"seed_dev_inference.py references {registry_id!r} which is not in registry.yaml"
                )
                continue
            if entry.task != expected_task:
                errors.append(
                    f"seed_dev_inference.py seeds {registry_id!r} as {expected_task.value!r}, "
                    f"but registry.yaml has task {entry.task.value!r}"
                )
            if entry.display_name != display_name:
                errors.append(
                    f"seed_dev_inference.py display_name for {registry_id!r} is {display_name!r}, "
                    f"but registry.yaml has {entry.display_name!r}"
                )

    for model_id in sorted(set(models) - seeded_ids):
        errors.append(
            f"Active registry model {model_id!r} is not seeded by scripts/platform/seed_dev_inference.py"
        )
    return errors


def _check_model_hosts_sync(root: Path, models: dict) -> list[str]:
    errors: list[str] = []
    nomikos_dir = str(root / "nomikos")
    added = False
    if nomikos_dir not in sys.path:
        sys.path.insert(0, nomikos_dir)
        added = True
    try:
        from backend.ml.application.model_hosts import DEFAULT_REGISTRY_MODEL_IDS
    except Exception as exc:  # noqa: BLE001
        return [f"Failed to import backend.ml.application.model_hosts: {exc}"]
    finally:
        if added and nomikos_dir in sys.path:
            sys.path.remove(nomikos_dir)

    for task, registry_id in DEFAULT_REGISTRY_MODEL_IDS.items():
        entry = models.get(registry_id)
        if entry is None:
            errors.append(
                f"model_hosts.DEFAULT_REGISTRY_MODEL_IDS[{task.value!r}] points to "
                f"{registry_id!r}, which is not in registry.yaml"
            )
        elif entry.task.value != task.value:
            errors.append(
                f"model_hosts.DEFAULT_REGISTRY_MODEL_IDS[{task.value!r}] points to "
                f"{registry_id!r} whose registry task is {entry.task.value!r}"
            )
    return errors


def main() -> int:
    errors = validate_registry_sync()
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    registry = load_registry()
    print(f"OK: registry.yaml valid and in sync ({len(registry.models)} active models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
