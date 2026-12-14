"""Registry models on this machine: which are downloaded, and how to get one.

`nomikos fetch` and `nomikos transcribe` share this module so the cache they
agree on is the one `run_model` reads: the same `resolve_weights_source`, the
same pinned Hub revision, the same artifact SHA-256. Nothing here has a cache
layout of its own.

The offline half never reaches the network by construction rather than by an
environment variable: it hands the Hub cache a client whose download raises.
A model that is cached and verifies resolves without calling the client at all,
so the only way to reach `snapshot_download` is a model that is not there.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nomikos_inference.contracts.common import InferenceTask
from nomikos_inference.hub.cache import cache_dir_for, resolve_hf_weights_source
from nomikos_inference.hub.client import set_default_hub_client
from nomikos_inference.hub.manifest import load_manifest, manifest_matches_expected
from nomikos_inference.hub.uri import parse_hf_weights_uri
from nomikos_inference.registry import (
    RegistryDocument,
    RegistryModelEntry,
    get_model_entry,
    load_registry,
)
from nomikos_inference.settings import get_inference_settings

REGISTRY_TAG = "stable"
HF_SCHEME = "hf://"


class LocalModelError(ValueError):
    """A one-line, user-facing reason a model cannot be used here."""


class ModelNotCached(LocalModelError):
    """The model is not downloaded, and this process may not download it."""

    def __init__(self, registry_model_id: str) -> None:
        self.registry_model_id = registry_model_id
        super().__init__(
            f"model {registry_model_id!r} is not downloaded. run: nomikos fetch {registry_model_id}"
        )


@dataclass(frozen=True)
class LocalModel:
    registry_model_id: str
    task: InferenceTask
    hub_revision: str
    artifact: Path
    display_name: str = ""


def registry() -> RegistryDocument:
    return load_registry(get_inference_settings().inference_registry_path)


def display_name_for(registry_model_id: str, entry: RegistryModelEntry) -> str:
    """User-facing name matching the platform catalog (falls back to registry id)."""
    return entry.display_name or registry_model_id


def canonical_id(model_name: str) -> str:
    """Resolve a platform display name (e.g. ``greek-v2``) or registry id to its registry id."""
    models = registry().models
    if model_name in models:
        return model_name
    for registry_model_id, entry in models.items():
        if entry.display_name == model_name:
            return registry_model_id
    return model_name


def model_entry(model_name: str, *, task: InferenceTask | None = None) -> RegistryModelEntry:
    registry_model_id = canonical_id(model_name)
    try:
        entry = get_model_entry(registry(), registry_model_id, REGISTRY_TAG)
    except KeyError as exc:
        raise LocalModelError(f"unknown model {model_name!r}; see: nomikos fetch --list") from exc
    if task is not None and entry.task != task:
        raise LocalModelError(
            f"model {model_name!r} is a {entry.task.value} model, not a {task.value} model"
        )
    if not entry.versions[REGISTRY_TAG].weights_source.startswith(HF_SCHEME):
        raise LocalModelError(f"model {model_name!r} is not published on the Hub")
    return entry


def is_cached(registry_model_id: str, entry: RegistryModelEntry) -> bool:
    """Whether the pinned revision is in the cache, by its manifest only.

    Cheap and side-effect free, for listing. It does not hash the artifact;
    `resolve` does that before anything runs.
    """
    version = entry.versions[REGISTRY_TAG]
    manifest = load_manifest(cache_dir(registry_model_id))
    return manifest is not None and manifest_matches_expected(
        manifest,
        repo_id=parse_hf_weights_uri(version.weights_source).repo_id,
        hub_revision=version.hub_revision or "",
        artifact_sha256=version.artifact_sha256 or "",
    )


class _NoNetworkHubClient:
    """A Hub client that refuses to download, naming the model that was missing."""

    def __init__(self, registry_model_id: str | None = None) -> None:
        self._registry_model_id = registry_model_id

    def snapshot_download(self, repo_id: str, revision: str, local_dir: Path) -> None:
        # A ValueError subclass, so the Hub cache re-raises it unchanged
        # instead of wrapping it in its generic download-failed message.
        raise ModelNotCached(self._registry_model_id or repo_id)


def resolve(
    model_name: str,
    *,
    task: InferenceTask | None = None,
    offline: bool,
) -> LocalModel:
    """The verified artifact for a model, downloading it only when ``offline`` is false."""
    registry_model_id = canonical_id(model_name)
    entry = model_entry(model_name, task=task)
    shown_name = display_name_for(registry_model_id, entry)
    version = entry.versions[REGISTRY_TAG]
    artifact = resolve_hf_weights_source(
        version.weights_source,
        registry_model_id=registry_model_id,
        registry_tag=REGISTRY_TAG,
        hub_revision=version.hub_revision,
        artifact_sha256=version.artifact_sha256,
        architecture=entry.architecture.value,
        hub_client=_NoNetworkHubClient(shown_name) if offline else None,
    )
    return LocalModel(
        registry_model_id=registry_model_id,
        task=entry.task,
        hub_revision=version.hub_revision or "",
        artifact=artifact,
        display_name=shown_name,
    )


def forbid_downloads() -> None:
    """Make every later Hub resolve in this process refuse to download.

    `run_model` resolves weights through the default client. Once the models a
    command needs have been resolved offline, this keeps a later call from
    silently going to the network if something changed underneath it.
    """
    set_default_hub_client(_NoNetworkHubClient())


def cache_dir(registry_model_id: str) -> Path:
    return cache_dir_for(registry_model_id, REGISTRY_TAG)


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


__all__ = [
    "REGISTRY_TAG",
    "LocalModel",
    "LocalModelError",
    "ModelNotCached",
    "cache_dir",
    "canonical_id",
    "directory_size",
    "display_name_for",
    "forbid_downloads",
    "human_size",
    "is_cached",
    "model_entry",
    "registry",
    "resolve",
]
