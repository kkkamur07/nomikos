# Why the Coptic model does not output word spaces (2026-12-02)

Researcher feedback: "Coptic is working pretty well ... it is not recognizing the blank space -> model failure."

## Finding

The model does what its training data taught it. The Coptic ground truth is transcribed in scriptio continua: 97.7% of the 2,821 lines contain no space at all (0.04 spaces per line, against 5 to 7 per line for Greek and Syriac). The space symbol is in the model's 39-symbol codec and the serving decoder keeps every space the network emits, so nothing in the pipeline removes spaces; the network almost never predicts one because almost no training line contains one. The only word or clause separator the scribes and transcribers use consistently is the middle dot U+00B7 (0.46 per line), and the model has it in its codec and emits it.

## Evidence

Space rate per script, measured on the HF release PAGE-XML (the same text as the release parquet; the Coptic release has 2,821 lines, the training split 2,258 + 282 + 283 = 2,823):

| Script | Lines | Chars | Spaces | Space rate (per char) | Spaces per line | Lines without a space |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coptic | 2,821 | 34,479 | 123 | 0.0036 | 0.04 | 97.7% |
| Greek | 204 | 10,317 | 1,395 | 0.1352 | 6.84 | 1.5% |
| Syriac | 143 | 7,067 | 747 | 0.1057 | 5.22 | 2.1% |
| Armenian | 1,704 | 25,913 | 2,861 | 0.1104 | 1.68 | 12.3% |

Coptic per manuscript: Borg. copt. 109 has 119 spaces in 60 of 1,028 lines; Naples IB.10 has 4 spaces in 4 of 1,793 lines. The Vatican spaces look like transcribed ink gaps, not word division (for example `ⲁ ⲱϥⲛⲏⲩⲉⲕ`, `ⲉϩⲣⲁⲓ̈ⲙ̇ ⲏⲩⲉ·`). A typical Naples line: `ϩⲛ̇ⲟⲩⲙⲉ·ⲁⲩⲱϩⲛ̇`.

Top non-letter codepoints in Coptic GT: U+0307 combining dot above 2,254; U+00B7 middle dot 1,301; U+FE26 combining conjoining macron 103; U+0308 combining diaeresis 78. Only U+0020 occurs as whitespace (no U+00A0 or other space characters), so there is no hidden separator being normalized away.

Codec: the `charset` metadata of the pinned `best.onnx` (hub revision b103b562, read from the last 16 KB of the file, no full download) has 39 entries: blank plus U+0020, U+003A, U+00B7, U+0307, U+0308, U+0323, U+FE26 and 31 letters. Space and middle dot are both present.

Decoder: `nomikos_inference/architectures/calamari/adapter.py` `_decode_greedy` drops only the CTC blank and repeated labels and joins the rest unchanged; the old edge-whitespace trim was removed under ADR 0007, and it never touched inner spaces. Exports strip only line edges.

Metric echo: the model card reports test CER 0.082 but WER 0.591 and exact match 0.431. With almost no spaces, each line is one "word", so WER is close to 1 minus exact match (0.569). The WER figure says nothing about word recognition on this data.

## Hypotheses checked

1. GT has few spaces: proven (table above).
2. Codec lacks space or decoder trims: ruled out (space in codec, no inner trim).
3. Different separator normalized away: ruled out; the separator is U+00B7, which is kept end to end. No U+00A0 or U+2E31 in the data.
4. Train/serve normalization skew: not the cause. Serving was verified byte-identical to `best.pt` on all 2,823 platform lines (registry.yaml comment), and nothing collapses whitespace.

## Root cause

A data convention, not a model or pipeline bug. The manuscripts are written without word division, and the transcriptions follow the manuscript. A line recognizer trained on such text cannot learn where an editor would put word breaks: there is no visual gap for it to see and no spaced text for it to learn from.

## Options and cost

| Option | What it gives | Cost | Recommendation |
| --- | --- | --- | --- |
| Post-hoc word segmentation of the model output (bound-group tokenizer, for example the Coptic Scriptorium NLP tools, or a lexicon-based segmenter) as an optional display or export layer | Word-divided text without touching the model or the diplomatic transcription | Days: integrate and evaluate a tokenizer on a handful of hand-divided pages; output must stay an editorial layer, kept separate from the approved diplomatic text | Recommended first step, if the researcher wants word division |
| Re-transcribe GT with editorial word division and retrain | Model emits spaces directly | Weeks of expert time to word-divide 2,821 lines, plus retraining; the network must infer spaces from context only, so expect added space errors and a CER hit | Not recommended; changes the transcription convention for both manuscripts |
| Fix the decoder | Nothing; there is nothing to fix | None | Not applicable |

## What to tell the researcher

The model is not failing to see the spaces: the manuscripts have none, and the training transcriptions follow the manuscript (scriptio continua, with the middle dot as the only separator, which the model does output). Word division is an editorial step. If they want word-divided text, we can add it as a separate, optional segmentation layer on top of the transcription, and we would like a few pages they have word-divided by hand to measure how well it works. If instead they see clear blank gaps in the ink that the model skips, please send the page and line, since that would be a different (and real) recognition error.
