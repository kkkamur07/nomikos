#!/usr/bin/env python3
"""Standalone TrOCR (base) fine-tuning on current Byzantine Greek split (Vat. gr. 2228).
Matches benchmarking/harness/finetune_trocr.py hyperparameters identically:
microsoft/trocr-base-handwritten, epochs=30, lr=5e-5, batch_size=8, bf16, patience=5, beams=4, seed=42.

Lossless throughput optimizations applied (zero hyperparameter/accuracy change):
- TF32 matmul + cuDNN enabled on Ampere+ GPUs.
- Optional RAM caching of deterministic 384x384 uint8 RGB images + pre-tokenized labels
  (normalizes uint8 -> fp32 on GPU: 4x less H2D bandwidth, 4x less RAM, zero repeated disk/PIL/resize work).
- persistent_workers + prefetch_factor when disk-streaming (--no-cache-images).
- Fused CUDA AdamW (falls back gracefully if unavailable).
- Zero per-step GPU->CPU .item() syncs (single sync per epoch).
- Higher lossless eval_batch_size (64 greedy, 32 beam4) + torch.inference_mode().
- Optional opt-in --compile (compiles training forward only; model.state_dict() & generate() untouched).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jiwer
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

HARD_MAX_LENGTH = 256
DATA_DIR = Path("data/processed/greek/finetuning")
OUT_DIR = Path("gcp_results/trocr_greek")
MAX_CACHE_BYTES = 12 * 1024**3  # 12 GiB safety cap for uint8 image cache


def read_gt(data_dir: Path, split: str) -> list[tuple[str, str]]:
    pairs = []
    for line in (data_dir / f"gt_{split}.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, text = line.split("\t", 1)
        pairs.append((name, text))
    return pairs


def score(refs: list[str], preds: list[str]) -> dict[str, dict[str, float]]:
    def _m(rs: list[str], ps: list[str]) -> dict[str, float]:
        cer = float(jiwer.cer(rs, ps))
        wer = float(jiwer.wer(rs, ps))
        acc = sum(1 for r, p in zip(rs, ps, strict=True) if r == p) / max(1, len(rs))
        return {"cer": cer, "wer": wer, "exact_match": acc, "lines": len(rs)}

    return {
        "raw": _m(refs, preds),
        "nfc": _m(
            [unicodedata.normalize("NFC", r) for r in refs],
            [unicodedata.normalize("NFC", p) for p in preds],
        ),
    }


def _worker_init_fn(_worker_id: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


class LineDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        split: str,
        processor: TrOCRProcessor,
        max_length: int,
        cache_images: bool = True,
    ) -> None:
        self.pairs = read_gt(data_dir, split)
        self.image_dir = data_dir / "image"
        self.processor = processor
        self.max_length = max_length

        # Pre-tokenize all labels once (deterministic, negligible RAM).
        self.encoded_labels = [
            torch.tensor(
                processor.tokenizer(text, truncation=True, max_length=max_length).input_ids,
                dtype=torch.long,
            )
            for _, text in self.pairs
        ]

        ip = processor.image_processor
        self.target_h = int(ip.size["height"])
        self.target_w = int(ip.size["width"])
        self.resample = ip.resample

        est_bytes = len(self.pairs) * 3 * self.target_h * self.target_w
        self.cached_uint8: list[torch.Tensor] | None = None
        if cache_images and est_bytes <= MAX_CACHE_BYTES:
            t0 = time.time()

            def _load_u8(name: str) -> torch.Tensor:
                with Image.open(self.image_dir / name) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (self.target_w, self.target_h):
                        rgb = rgb.resize((self.target_w, self.target_h), resample=self.resample)
                    arr = np.asarray(rgb, dtype=np.uint8)
                return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()

            n_threads = min(16, max(1, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                self.cached_uint8 = list(pool.map(_load_u8, [n for n, _ in self.pairs]))
            print(
                f"[trocr] cached {split}: {len(self.cached_uint8)} images "
                f"({est_bytes / 1024**3:.2f} GiB uint8) in {time.time() - t0:.1f}s",
                flush=True,
            )

    @property
    def is_cached(self) -> bool:
        return self.cached_uint8 is not None

    def __len__(self) -> int:
        return len(self.pairs)

    def names(self) -> list[str]:
        return [n for n, _ in self.pairs]

    def texts(self) -> list[str]:
        return [t for _, t in self.pairs]

    def __getitem__(self, idx: int):
        labels = self.encoded_labels[idx]
        if self.cached_uint8 is not None:
            return {"pixel_values_u8": self.cached_uint8[idx], "labels": labels}
        name, _ = self.pairs[idx]
        with Image.open(self.image_dir / name) as im:
            image = im.convert("RGB")
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values[0]
        return {"pixel_values": pixel_values, "labels": labels}


def make_collator(pad_token_id: int, decoder_start_token_id: int):
    def collate(batch):
        width = max(len(b["labels"]) for b in batch)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            labels[i, : len(b["labels"])] = b["labels"]
        decoder_input_ids = labels.new_full(labels.shape, pad_token_id)
        decoder_input_ids[:, 0] = decoder_start_token_id
        decoder_input_ids[:, 1:] = labels[:, :-1]
        decoder_input_ids[decoder_input_ids == -100] = pad_token_id
        out = {
            "decoder_input_ids": decoder_input_ids,
            "labels": labels,
        }
        if "pixel_values_u8" in batch[0]:
            out["pixel_values_u8"] = torch.stack([b["pixel_values_u8"] for b in batch])
        else:
            out["pixel_values"] = torch.stack([b["pixel_values"] for b in batch])
        return out

    return collate


class PixelNormalizer:
    """Exact ViTImageProcessor rescale + normalize executed on GPU from uint8."""

    def __init__(self, processor: TrOCRProcessor, device: torch.device) -> None:
        ip = processor.image_processor
        self.rescale_factor = float(ip.rescale_factor)
        self.mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def to_pixel_values(self, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
        if "pixel_values_u8" in batch:
            x = batch["pixel_values_u8"].to(device, non_blocking=True).float()
            x.mul_(self.rescale_factor).sub_(self.mean).div_(self.std)
            return x
        return batch["pixel_values"].to(device, non_blocking=True)


def make_loader(
    dataset: LineDataset,
    batch_size: int,
    shuffle: bool,
    collate_fn,
    num_workers: int,
) -> DataLoader:
    # When images + labels are already cached in RAM, in-process indexing avoids
    # worker IPC/fork overhead while pin_memory keeps H2D transfers asynchronous.
    workers = 0 if dataset.is_cached else num_workers
    kwargs: dict = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "collate_fn": collate_fn,
        "num_workers": workers,
        "pin_memory": True,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
        kwargs["worker_init_fn"] = _worker_init_fn
    return DataLoader(dataset, **kwargs)


@torch.inference_mode()
def generate(
    model,
    loader,
    dataset,
    tokenizer,
    normalizer: PixelNormalizer,
    device: torch.device,
    max_length: int,
    num_beams: int,
    amp_dtype: torch.dtype,
):
    model.eval()
    texts: list[str] = []
    for batch in loader:
        pixel_values = normalizer.to_pixel_values(batch, device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=True):
            out = model.generate(
                pixel_values=pixel_values,
                max_new_tokens=max_length,
                num_beams=num_beams,
                early_stopping=num_beams > 1,
                use_cache=True,
            )
        texts.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    return dict(zip(dataset.names(), texts, strict=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR-base on Byzantine Greek (losslessly optimized).")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--base", type=str, default="microsoft/trocr-base-handwritten")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=64, help="Greedy eval batch size (beam4 uses half).")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-cache-images",
        action="store_true",
        help="Disable uint8 RAM image caching (falls back to persistent_workers disk streaming).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Opt-in torch.compile(model, dynamic=True) for training forward only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir: Path = args.data_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16
    base = args.base

    processor = TrOCRProcessor.from_pretrained(base)
    tokenizer = processor.tokenizer
    model = VisionEncoderDecoderModel.from_pretrained(base).to(device)
    normalizer = PixelNormalizer(processor, device)

    stats = {
        s: max(len(tokenizer(t).input_ids) for _, t in read_gt(data_dir, s))
        for s in ("train", "val", "test")
    }
    max_length = min(HARD_MAX_LENGTH, max(128, max(stats.values()) + 8))
    print(f"[trocr_greek] token lengths={stats} -> max_length={max_length}", flush=True)

    decoder_start_token_id = tokenizer.sep_token_id
    pad_token_id = tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id
    for cfg in (model.config, model.config.decoder, model.generation_config):
        for k, v in (
            ("decoder_start_token_id", decoder_start_token_id),
            ("pad_token_id", pad_token_id),
            ("eos_token_id", eos_token_id),
        ):
            with contextlib.suppress(AttributeError):
                setattr(cfg, k, v)
    model.generation_config.use_cache = True
    model.config.vocab_size = model.config.decoder.vocab_size

    cache_images = not args.no_cache_images
    datasets = {
        s: LineDataset(data_dir, s, processor, max_length, cache_images=cache_images)
        for s in ("train", "val", "test")
    }
    collate = make_collator(pad_token_id, decoder_start_token_id)
    train_loader = make_loader(datasets["train"], args.batch_size, True, collate, args.num_workers)
    greedy_bs = max(1, args.eval_batch_size)
    beam4_bs = max(1, args.eval_batch_size // 2)
    val_greedy_loader = make_loader(datasets["val"], greedy_bs, False, collate, args.num_workers)
    test_greedy_loader = make_loader(datasets["test"], greedy_bs, False, collate, args.num_workers)
    test_beam4_loader = make_loader(datasets["test"], beam4_bs, False, collate, args.num_workers)

    # Keep `model` unwrapped so state_dict() and model.generate() are untouched.
    train_model = torch.compile(model, dynamic=True) if args.compile else model

    epochs = args.epochs
    lr = args.lr
    patience = args.patience
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay, fused=True)
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="linear",
        cycle_momentum=False,
    )

    best_cer = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    bad_epochs = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.time()
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        nb = 0
        for batch in train_loader:
            pixel_values = normalizer.to_pixel_values(batch, device)
            decoder_input_ids = batch["decoder_input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=True):
                loss = train_model(
                    pixel_values=pixel_values,
                    decoder_input_ids=decoder_input_ids,
                    labels=labels,
                ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler.last_epoch < total_steps - 1:
                scheduler.step()
            running_loss += loss.detach()
            nb += 1

        avg_loss = running_loss.item() / max(1, nb)
        val_preds = generate(
            model, val_greedy_loader, datasets["val"], tokenizer, normalizer, device, max_length, 1, amp_dtype
        )
        m = score(datasets["val"].texts(), [val_preds[n] for n in datasets["val"].names()])
        val_cer_raw, val_cer_nfc = m["raw"]["cer"], m["nfc"]["cer"]
        improved = val_cer_raw < best_cer - 1e-6
        elapsed = time.time() - ep_t0
        print(
            f"[epoch {epoch:2d}/{epochs}] loss={avg_loss:.4f} val_cer={val_cer_raw:.4f} nfc={val_cer_nfc:.4f} {elapsed:.0f}s"
            + (" *best*" if improved else ""),
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_cer": val_cer_raw,
                "val_cer_nfc": val_cer_nfc,
                "seconds": round(elapsed, 1),
            }
        )
        if improved:
            best_cer, best_epoch, bad_epochs = val_cer_raw, epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[early stop] epoch {epoch}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    results = {
        "system": "trocr",
        "base_checkpoint": base,
        "dataset": "greek_vat_gr_2228",
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_cer": best_cer,
        "max_length": max_length,
        "train_wall_time_s": round(time.time() - t_start, 1),
    }
    for label, beams, loader in (
        ("beam4", 4, test_beam4_loader),
        ("greedy", 1, test_greedy_loader),
    ):
        t0 = time.time()
        preds = generate(
            model, loader, datasets["test"], tokenizer, normalizer, device, max_length, beams, amp_dtype
        )
        m = score(datasets["test"].texts(), [preds[n] for n in datasets["test"].names()])
        results[label] = {"metrics": m, "decode_wall_time_s": round(time.time() - t0, 1)}
        print(
            f"[TEST {label}] raw CER={m['raw']['cer']*100:.2f}% nfc CER={m['nfc']['cer']*100:.2f}% "
            f"exact={m['nfc']['exact_match']*100:.2f}%",
            flush=True,
        )

    (out_dir / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[trocr_greek] DONE", flush=True)


if __name__ == "__main__":
    main()
