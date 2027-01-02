#!/usr/bin/env python3
"""Framework-independent OCR scorer (standard library only).

Usage: score.py <predictions.tsv> [--out metrics.json]
       score.py --selftest

Input: UTF-8 TSV without header, columns image, reference, hypothesis.
Reference and hypothesis are NFC-normalised, then compared per Unicode code
point. cer = total edits / total reference characters over the whole file,
identical to the "cer" key of src/metrics/metrics.py.
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path


def edit_counts(ref, hyp):
    """Return (substitutions, deletions, insertions) of one minimal alignment."""
    # each cell: (cost, substitutions, deletions, insertions)
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, r in enumerate(ref, 1):
        cur = [(i, 0, i, 0)]
        for j, h in enumerate(hyp, 1):
            diag, up, left = prev[j - 1], prev[j], cur[-1]
            best = diag if r == h else (diag[0] + 1, diag[1] + 1, diag[2], diag[3])
            if up[0] + 1 < best[0]:
                best = (up[0] + 1, up[1], up[2] + 1, up[3])
            if left[0] + 1 < best[0]:
                best = (left[0] + 1, left[1], left[2], left[3] + 1)
            cur.append(best)
        prev = cur
    return prev[-1][1:]


def score(pairs):
    """Score an iterable of (reference, hypothesis) strings."""
    n = chars = subs = dels = ins = exact = 0
    for ref, hyp in pairs:
        ref = unicodedata.normalize("NFC", ref)
        hyp = unicodedata.normalize("NFC", hyp)
        s, d, i = edit_counts(ref, hyp)
        n += 1
        chars += len(ref)
        subs, dels, ins = subs + s, dels + d, ins + i
        exact += ref == hyp
    edits = subs + dels + ins
    return {
        "n_lines": n,
        "ref_chars": chars,
        "edits": edits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "cer": edits / chars if chars else 0.0,
        "exact_match": exact / n if n else 0.0,
    }


def read_tsv(path):
    pairs = []
    # split on "\n" only: str.splitlines would also break on U+2028 and similar
    lines = Path(path).read_bytes().decode("utf-8").split("\n")
    for number, line in enumerate(lines, 1):
        line = line.rstrip("\r")
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            sys.exit(f"{path}:{number}: expected 3 tab separated columns, got {len(fields)}")
        pairs.append((fields[1], fields[2]))
    if not pairs:
        sys.exit(f"{path}: no lines to score")
    return pairs


def selftest():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.metrics.metrics import compute_text_metrics

    pairs = [
        ("kitten", "sitting"),
        ("abc", ""),
        ("same line", "same line"),
        ("ποιῆσειν οὐκ", unicodedata.normalize("NFD", "ποιῆσειν οὐ")),
        ("ⲛⲉⲓⲕⲟⲟⲩⲉϩⲛ̇ϣⲙ̇", "ⲛⲉⲕⲟⲟⲩⲉϩⲛϣⲙ̇ⲁ"),
        ("ܐܵܕܫܹ̈ܐ ܘܓܸܢܣܹ̈ܐ܁", "ܐܕܫܹܐ ܘܓܸܢܣܹ̈ܐ"),
        ("Վս երախաիցն․ ձեռն", "Վս երաիցն. ձեոն"),
    ]
    for subset in [pairs] + [[p] for p in pairs]:
        mine = score(subset)
        nfc = [[unicodedata.normalize("NFC", s) for s in col] for col in zip(*subset, strict=True)]
        ref = compute_text_metrics(*nfc)
        if mine["cer"] != ref["cer"] or mine["exact_match"] != ref["exact_match"]:
            raise AssertionError((subset, mine, ref))
    print(f"selftest ok ({len(pairs)} strings match src/metrics/metrics.py)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="?")
    parser.add_argument("--out", help="write metrics as JSON")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.predictions:
        parser.error("predictions.tsv is required")
    m = score(read_tsv(args.predictions))
    if args.out:
        Path(args.out).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"{args.predictions}: CER {100 * m['cer']:.2f}% ({m['edits']}/{m['ref_chars']}), "
          f"exact match {100 * m['exact_match']:.2f}%, {m['n_lines']} lines")


if __name__ == "__main__":
    main()
