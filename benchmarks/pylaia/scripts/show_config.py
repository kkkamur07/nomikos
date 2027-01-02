#!/usr/bin/env python3
"""Print the network, its size and the outcome of a PyLaia training as
"#   key: value". The options are in command.txt already.

Usage: show_config.py runs/<lang>
"""
import csv
import sys
from pathlib import Path

import torch
from laia.common.loader import ModelLoader

checkpoints = Path(sys.argv[1]) / "checkpoints"
model = ModelLoader(str(checkpoints), device="cpu").load()
rows = {
    "network": " > ".join(" ".join(str(m).split()) for m in model.modules()
                          if not list(m.children()) and not isinstance(m, torch.nn.Identity)),
    "parameters": sum(p.numel() for p in model.parameters()),
    "outputs": f"{model.linear.out_features} (symbol table, <ctc> included)",
}
with open(checkpoints / "experiment" / "metrics.csv", encoding="utf-8") as f:
    epochs = [r for r in csv.DictReader(f) if r.get("va_cer")]
best = min(epochs, key=lambda r: float(r["va_cer"]))
rows["epochs trained"] = len(epochs)
rows["best epoch"] = f"{best['epoch']} (counted from 0), va_cer {float(best['va_cer']):.4f}, va_loss {float(best['va_loss']):.4f}"
rows["best checkpoint"] = (checkpoints / "best.ckpt").resolve().name
for key, value in rows.items():
    print(f"#   {key}: {value}")
