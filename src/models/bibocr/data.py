"""Line-image dataset and CTC batching for PyTorch Bibocr."""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from ...augmentation.augmentation import (
    build_variant_plan,
    plan_for_augmented_variant,
    resolve_random_strength,
)
from ...metrics.languages import language_labels
from .augmentation import (
    augment_legacy_line_image,
    jitter_syriac_line_width,
    seed_augmentation_rng,
)
from .centernorm import load_line_image_centernorm
from .codec import CharacterCodec

_SYRIAC_2024_PREFIX = "syriac_2024_"
_SYRIAC_2024_TRAIN_REPEATS = 2


_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff"})


@dataclass(frozen=True)
class LineSample:
    image_path: Path
    text: str
    language: str


class BibocrLineDataset(Dataset[dict[str, object]]):
    """Read paired line images and ``.gt.txt`` transcriptions for one split."""

    def __init__(
        self,
        root: Path,
        split: str,
        codec: CharacterCodec,
        line_height: int,
        *,
        strict_encoding: bool = True,
        center_normalization: bool = True,
        cache_images_in_ram: bool = False,
    ) -> None:
        self.codec = codec
        self.line_height = line_height
        self.center_normalization = center_normalization
        self.strict_encoding = strict_encoding
        self.cache_images_in_ram = cache_images_in_ram
        self.samples = collect_samples(root, split)
        self._decoded_images: dict[int, Tensor] = {}
        self._encoded_targets: dict[int, Tensor] = {}
        self._encoded_labels: dict[int, Tensor] = {}
        self._packed_pixels: Tensor | None = None
        self._packed_offsets: Tensor | None = None
        self._packed_widths: Tensor | None = None
        if not self.samples:
            raise ValueError(f"No labeled Bibocr samples found for split {split!r} in {root}.")
        if self.cache_images_in_ram:
            self._preload_ram_cache()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        return {
            "image": self._decoded_image(index, sample.image_path),
            "targets": self._encoded_target(index, sample.text),
            # Logical-order ids: Trainer metrics rebuild the reference from these.
            "labels": self._encoded_label(index, sample.text),
            "text": sample.text,
            "language": sample.language,
        }

    def _preload_ram_cache(self) -> None:
        """Decode and center-normalize all source lines once into shared RAM.

        Packing all uint8 lines into one contiguous shared-memory tensor uses
        only three shared-memory descriptors regardless of dataset size, avoids
        per-worker copy-on-write duplication across DataLoader workers, and
        keeps downstream augmentations freshly randomized on every access.
        """
        def _load_one(sample: LineSample) -> Tensor:
            return _load_line_image(
                sample.image_path, self.line_height, self.center_normalization
            )

        if len(self.samples) > 32:
            workers = min(8, os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                images = list(pool.map(_load_one, self.samples))
        else:
            images = [_load_one(sample) for sample in self.samples]

        widths: list[int] = []
        offsets: list[int] = [0]
        for image in images:
            if (
                image.dtype != torch.uint8
                or image.ndim != 3
                or image.shape[1:] != (self.line_height, 1)
            ):
                raise ValueError(
                    f"Expected uint8 (width, {self.line_height}, 1) line tensor, got "
                    f"{image.dtype} {tuple(image.shape)}."
                )
            widths.append(int(image.shape[0]))
            offsets.append(offsets[-1] + int(image.numel()))

        packed_pixels = torch.empty(offsets[-1], dtype=torch.uint8)
        for index, image in enumerate(images):
            packed_pixels[offsets[index] : offsets[index + 1]] = image.reshape(-1)

        self._packed_pixels = packed_pixels.share_memory_()
        self._packed_offsets = torch.tensor(offsets, dtype=torch.long).share_memory_()
        self._packed_widths = torch.tensor(widths, dtype=torch.long).share_memory_()

        for index, sample in enumerate(self.samples):
            self._encoded_target(index, sample.text)
            self._encoded_label(index, sample.text)

    def _decoded_image(self, index: int, image_path: Path) -> Tensor:
        if self._packed_pixels is not None:
            assert self._packed_offsets is not None and self._packed_widths is not None
            start = int(self._packed_offsets[index])
            end = int(self._packed_offsets[index + 1])
            width = int(self._packed_widths[index])
            return self._packed_pixels[start:end].view(width, self.line_height, 1)
        cached = self._decoded_images.get(index)
        if cached is not None:
            return cached
        image = _load_line_image(image_path, self.line_height, self.center_normalization)
        self._decoded_images[index] = image
        return image

    def _encoded_target(self, index: int, text: str) -> Tensor:
        cached = self._encoded_targets.get(index)
        if cached is not None:
            return cached
        encoded = self.codec.encode(
            self.codec.to_target_order(text), strict=self.strict_encoding
        )
        self._encoded_targets[index] = encoded
        return encoded

    def _encoded_label(self, index: int, text: str) -> Tensor:
        cached = self._encoded_labels.get(index)
        if cached is not None:
            return cached
        encoded = self.codec.encode(text, strict=False)
        if self.cache_images_in_ram:
            self._encoded_labels[index] = encoded
        return encoded


class BibocrAugmentedDataset(Dataset[dict[str, object]]):
    """Expose each training sample together with legacy Bibocr augmentations."""

    def __init__(
        self,
        dataset: Dataset[dict[str, object]],
        copies: Mapping[str, int],
        probability: float = 1.0,
        operations_per_copy: int | None = None,
    ) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Bibocr augmentation probability must be between zero and one.")
        self.dataset = dataset
        self.plan = build_variant_plan(copies, operations_per_copy)
        self.n_augmentations = len(self.plan)
        self.probability = probability

    def __len__(self) -> int:
        return len(self.dataset) * self._variants_per_sample

    def __getitem__(self, index: int) -> dict[str, object]:
        sample_index, variant = divmod(index, self._variants_per_sample)
        sample = dict(self.dataset[sample_index])
        image = sample["image"]
        if not isinstance(image, Tensor):
            raise TypeError("Bibocr augmentation requires tensor images.")
        if variant:
            strength, operation_count = plan_for_augmented_variant(variant, self.plan)
            strength, operation_count = resolve_random_strength(strength, operation_count)
            # "none" copies are exact duplicates of the original: no jitter, no ops.
            if strength != "none" and numpy.random.random() < self.probability:
                if sample.get("language") == "syriac":
                    image = jitter_syriac_line_width(image, str(sample.get("text", "")))
                image = augment_legacy_line_image(image, strength, operation_count)
        sample["image"] = image
        return sample

    @property
    def _variants_per_sample(self) -> int:
        return self.n_augmentations + 1 if self.probability > 0.0 else 1


class RemappedDataset(Dataset[dict[str, object]]):
    """Address ``dataset`` through an index list so repeats share the same cache."""

    def __init__(self, dataset: Dataset[dict[str, object]], indices: list[int]) -> None:
        self.dataset = dataset
        self.indices = indices
        if not indices:
            raise ValueError("RemappedDataset requires at least one index.")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        return self.dataset[self.indices[index]]


def repeat_syriac_2024_train(dataset: BibocrLineDataset) -> Dataset[dict[str, object]]:
    """See each ``syriac_2024_`` train line twice without copying files or GT."""
    indices: list[int] = []
    for index, sample in enumerate(dataset.samples):
        repeats = (
            _SYRIAC_2024_TRAIN_REPEATS
            if sample.image_path.name.startswith(_SYRIAC_2024_PREFIX)
            else 1
        )
        indices.extend([index] * repeats)
    if len(indices) == len(dataset.samples):
        return dataset
    return RemappedDataset(dataset, indices)


def collect_samples(root: Path, split: str) -> list[LineSample]:
    """Support canonical flat packs and the source ``images/labels`` layout."""
    root = _resolve_virtual_root(root)
    manifest = root / f"gt_{split}.txt"
    trocr_images = root / "image"
    if manifest.is_file() and trocr_images.is_dir():
        samples: list[tuple[Path, str]] = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line:
                image_name, text = line.split("\t", 1)
                samples.append((trocr_images / image_name, text))
        return _with_languages(root, split, samples)

    flat_split = root / split
    images_dir = flat_split if flat_split.is_dir() else root / "images" / split
    labels_dir = flat_split if flat_split.is_dir() else root / "labels" / split
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return []

    samples = []
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{image_path.stem}.gt.txt"
        if label_path.is_file():
            samples.append((image_path, label_path.read_text(encoding="utf-8")))
    return _with_languages(root, split, samples)


def _with_languages(root: Path, split: str, samples: list[tuple[Path, str]]) -> list[LineSample]:
    languages = language_labels(root, split, [image_path.name for image_path, _ in samples])
    return [
        LineSample(image_path=image_path, text=text, language=language)
        for (image_path, text), language in zip(samples, languages, strict=True)
    ]


def _resolve_virtual_root(root: Path) -> Path:
    marker = root / "source.txt"
    if not marker.is_file():
        return root
    source = Path(marker.read_text(encoding="utf-8").strip()).expanduser()
    if not source.is_absolute():
        source = marker.parent / source
    resolved = source.resolve()
    if not resolved.is_dir():
        raise ValueError(f"Bibocr source marker points to a missing directory: {resolved}")
    return resolved


def collate_ctc(samples: list[dict[str, object]]) -> dict[str, object]:
    """Pad variable-width images and concatenate CTC label targets."""
    images = [sample["image"] for sample in samples]
    targets = [sample["targets"] for sample in samples]
    references = [sample["labels"] for sample in samples]
    if not all(isinstance(image, Tensor) for image in images) or not all(
        isinstance(target, Tensor) for target in [*targets, *references]
    ):
        raise TypeError("Invalid Bibocr batch.")
    typed_images = [image for image in images if isinstance(image, Tensor)]
    typed_targets = [target for target in targets if isinstance(target, Tensor)]
    typed_references = [target for target in references if isinstance(target, Tensor)]
    widths = torch.tensor([image.shape[0] for image in typed_images], dtype=torch.long)
    height = typed_images[0].shape[1]
    # Keep uint8 images as uint8 through pin_memory & H2D transfer (4x less
    # memory bandwidth); BibocrTorchModel.forward casts to float32 / 255 on GPU.
    batch_dtype = (
        torch.uint8
        if all(image.dtype == torch.uint8 for image in typed_images)
        else torch.float32
    )
    batch = torch.zeros((len(typed_images), int(widths.max()), height, 1), dtype=batch_dtype)
    labels = torch.zeros(
        (len(typed_references), max(target.numel() for target in typed_references)),
        dtype=torch.long,
    )
    for index, image in enumerate(typed_images):
        batch[index, : image.shape[0]] = image
    for index, target in enumerate(typed_references):
        labels[index, : target.numel()] = target
    return {
        "image": batch,
        "image_lengths": widths,
        "targets": torch.cat(typed_targets),
        "target_lengths": torch.tensor(
            [target.numel() for target in typed_targets], dtype=torch.long
        ),
        # Padded labels are used solely by Hugging Face Trainer's evaluation
        # loop, in logical order; CTC loss continues to consume the concatenated
        # targets above.
        "labels": labels,
        "texts": [str(sample["text"]) for sample in samples],
        "languages": [str(sample["language"]) for sample in samples],
    }


def bibocr_worker_init_fn(worker_id: int) -> None:
    """Prevent OpenCV/PyTorch thread oversubscription inside DataLoader workers."""
    del worker_id
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    worker_seed = torch.initial_seed() % 2**32
    numpy.random.seed(worker_seed)
    random.seed(worker_seed)
    seed_augmentation_rng(worker_seed)


class LengthBucketBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Opt-in mega-batch length-bucketed sampler to reduce within-batch padding waste.

    Groups indices into randomized mega-batches (``pool_mult * batch_size``),
    sorts within each mega-batch by approximate line width, slices into
    ``batch_size`` mini-batches, and shuffles mini-batch order every epoch.
    Strictly opt-in (``training.length_bucket_batching=false`` by default).
    """

    def __init__(
        self,
        widths: list[int],
        batch_size: int,
        *,
        pool_mult: int = 32,
        seed: int = 1111,
        drop_last: bool = False,
    ) -> None:
        self.widths = widths
        self.batch_size = batch_size
        self.pool_size = max(batch_size, batch_size * pool_mult)
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.widths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        indices = list(range(len(self.widths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.pool_size):
            pool = indices[start : start + self.pool_size]
            pool.sort(key=self.widths.__getitem__)
            for b_start in range(0, len(pool), self.batch_size):
                batch = pool[b_start : b_start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        rng.shuffle(batches)
        yield from batches


def to_ink_bright(pixels: numpy.ndarray) -> numpy.ndarray:
    """Return a uint8 line with ink = 255 and paper = 0.

    All stored crops are paper-bright (the Esteban crops were re-polarised on
    disk on 2026-10-08).
    """
    return 255 - numpy.asarray(pixels, dtype=numpy.uint8)


def load_line_image_ink_bright(path: Path, line_height: int) -> Tensor:
    """Load a line as an ink-bright ``(width, height, 1)`` uint8 tensor at ``line_height``."""
    with Image.open(path) as source:
        image = source.convert("L")
        width = max(1, round(image.width * line_height / image.height))
        image = image.resize((width, line_height), Image.Resampling.BILINEAR)
        pixels = to_ink_bright(numpy.asarray(image))
    return torch.from_numpy(pixels.T.copy()).unsqueeze(-1)


def _load_line_image(path: Path, line_height: int, center_normalization: bool = True) -> Tensor:
    # Center normalization is the pipeline default; the winning recipe and all
    # shipped ResNet checkpoints assume it. The switch exists for ablations and
    # is recorded in the checkpoint so evaluation loads lines the same way.
    if center_normalization:
        return load_line_image_centernorm(path, line_height)
    return load_line_image_ink_bright(path, line_height)
