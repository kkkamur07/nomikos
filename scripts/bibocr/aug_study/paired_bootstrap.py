"""Paired significance tests for tiered vs flat augmentation on the BibOCR test sets.

Runs the project's own ``evaluate_checkpoint`` on both arms, keeps the per-line
(reference, prediction) pairs it scores, then runs a paired bootstrap and a paired
sign-flip permutation test on the corpus CER difference (flat minus tiered).

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/bibocr/aug_study/paired_bootstrap.py --out DIR

Only test-line sampling noise is measured. Each arm is one training seed, so
seed-to-seed variation is not covered.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest import mock

import numpy
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from src.metrics.metrics import edit_distance  # noqa: E402
from src.models.bibocr import trainer as trainer_module  # noqa: E402
from src.models.bibocr.arch import apply as apply_arch  # noqa: E402
from src.models.bibocr.evaluate import evaluate_checkpoint  # noqa: E402

RUNS = REPO / "final-checkpoints/bibocr/aug_study"
DATA_CONFIGS = REPO / "config/bibocr/data/finetuning"
# dataset: (tiered run, flat run, expected tiered CER %, expected flat CER %)
PAIRS = {
    "coptic": ("coptic_aug_tiered_seed1", "coptic_aug_all_seed1", 7.50, 7.47),
    "armenian": ("armenian_aug_tiered_seed1", "armenian_aug_all_seed1", 7.52, 8.56),
    "greek": ("greek_aug_tiered_seed1", "greek_aug_all_seed1", 2.69, 3.14),
    "east_syriac": (
        "east_syriac_aug_tiered_display_seed1", "east_syriac_aug_all_display_seed1", 11.00, 11.91,
    ),
    "west_syriac": (
        "west_syriac_aug_tiered_display_seed1", "west_syriac_aug_all_display_seed1", 7.12, 7.79,
    ),
}


def line_pairs(run: Path, data: OmegaConf, device: str) -> tuple[list[str], list[str], float, float]:
    """Return references, predictions, recomputed CER and the CER stored at training time."""
    cfg = OmegaConf.load(run / "config.yaml")
    if cfg.data.dir != data.dir or cfg.data.test_split != data.test_split:
        raise ValueError(f"{run.name} was trained on a different data root than the data config.")
    apply_arch(str(cfg.model.arch))
    captured: list[tuple[list[str], list[str]]] = []
    original = trainer_module.compute_text_metrics

    def capture(references, predictions):
        captured.append((list(references), list(predictions)))
        return original(references, predictions)

    with mock.patch.object(trainer_module, "compute_text_metrics", capture):
        metrics = evaluate_checkpoint(
            run / "best.pt",
            Path(data.dir),
            split=str(data.test_split),
            batch_size=int(cfg.training.batch_size),
            workers=int(cfg.training.num_workers),
            device=device,
        )
    (references, predictions), = captured
    stored = json.loads((run / "test_metrics.json").read_text(encoding="utf-8"))["cer"]
    return references, predictions, metrics["cer"], stored


def paired_tests(
    ref_len: numpy.ndarray, tiered: numpy.ndarray, flat: numpy.ndarray, resamples: int, seed: int
) -> dict[str, object]:
    """Bootstrap and sign-flip tests; all CER values are in percent."""
    n = len(ref_len)
    difference = flat - tiered
    observed = int(difference.sum())
    rng = numpy.random.default_rng(seed)
    index = rng.integers(0, n, size=(resamples, n))
    # Both arms share the resampled denominator, so this equals CER(flat) - CER(tiered).
    boot = 100.0 * difference[index].sum(axis=1) / ref_len[index].sum(axis=1)
    signs = rng.integers(0, 2, size=(resamples, n)) * 2 - 1
    extreme = int((numpy.abs((signs * difference).sum(axis=1)) >= abs(observed)).sum())
    low, high = numpy.percentile(boot, [2.5, 97.5])
    return {
        "n_lines": n,
        "ref_chars": int(ref_len.sum()),
        "errors_tiered": int(tiered.sum()),
        "errors_flat": int(flat.sum()),
        "cer_tiered": 100.0 * tiered.sum() / ref_len.sum(),
        "cer_flat": 100.0 * flat.sum() / ref_len.sum(),
        "diff_flat_minus_tiered": 100.0 * observed / ref_len.sum(),
        "bootstrap_mean_diff": float(boot.mean()),
        "ci95": [float(low), float(high)],
        "bootstrap_fraction_tiered_better": float((boot > 0).mean()),
        "bootstrap_p_one_sided": float((boot <= 0).mean()),
        "permutation_p_two_sided": (extreme + 1) / (resamples + 1),
        "lines_tiered_better": int((difference > 0).sum()),
        "lines_flat_better": int((difference < 0).sum()),
        "lines_tied": int((difference == 0).sum()),
    }


def markdown(summary: dict[str, dict[str, object]]) -> str:
    rows = [
        "| dataset | n lines | CER tiered | CER flat | diff (flat minus tiered) | bootstrap mean diff "
        "| 95% CI | bootstrap p (one-sided) | permutation p (two-sided) | wins/losses/ties |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in summary.items():
        rows.append(
            f"| {name} | {r['n_lines']} | {r['cer_tiered']:.2f} | {r['cer_flat']:.2f} "
            f"| {r['diff_flat_minus_tiered']:+.2f} | {r['bootstrap_mean_diff']:+.2f} "
            f"| [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['bootstrap_p_one_sided']:.4f} "
            f"| {r['permutation_p_two_sided']:.4f} "
            f"| {r['lines_tiered_better']}/{r['lines_flat_better']}/{r['lines_tied']} |"
        )
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, object]] = {}
    for name, (tiered_run, flat_run, *expected) in PAIRS.items():
        data = OmegaConf.load(DATA_CONFIGS / f"{name}.yaml").data
        references, tiered_text, *tiered_cer = line_pairs(RUNS / tiered_run, data, args.device)
        flat_references, flat_text, *flat_cer = line_pairs(RUNS / flat_run, data, args.device)
        if references != flat_references:
            raise ValueError(f"{name}: the two arms were scored on different references.")
        ref_len = numpy.array([len(text) for text in references])
        tiered, flat = (
            numpy.array([edit_distance(r, p) for r, p in zip(references, texts, strict=True)])
            for texts in (tiered_text, flat_text)
        )
        result = paired_tests(ref_len, tiered, flat, args.resamples, args.seed)
        result["stored_cer_tiered"], result["stored_cer_flat"] = (
            100.0 * tiered_cer[1], 100.0 * flat_cer[1],
        )
        result["matches_expected"] = [
            bool(round(result["cer_tiered"], 2) == expected[0]),
            bool(round(result["cer_flat"], 2) == expected[1]),
        ]
        result["matches_stored_exactly"] = [
            bool(abs(result["cer_tiered"] - result["stored_cer_tiered"]) < 1e-9),
            bool(abs(result["cer_flat"] - result["stored_cer_flat"]) < 1e-9),
        ]
        summary[name] = result
        with (args.out / f"{name}.tsv").open("w", encoding="utf-8") as handle:
            handle.write("ref_len\terr_tiered\terr_flat\n")
            for row in zip(ref_len, tiered, flat, strict=True):
                handle.write("\t".join(map(str, row)) + "\n")
        print(name, json.dumps(result), flush=True)

    payload = {"resamples": args.resamples, "seed": args.seed, "datasets": summary}
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    table = markdown(summary)
    (args.out / "summary.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
