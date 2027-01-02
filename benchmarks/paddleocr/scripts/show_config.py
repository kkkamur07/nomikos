#!/usr/bin/env python3
"""Print the size of the network and the outcome of a training as
"#   key: value". The settings are in command.txt already.

Usage: show_config.py runs/<lang>
"""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PaddleOCR"))
import paddle  # noqa: E402
from ppocr.modeling.architectures import build_model  # noqa: E402

run = Path(sys.argv[1])
config = yaml.safe_load((run / "config.yml").read_text(encoding="utf-8"))
classes = len(Path(config["Global"]["character_dict_path"]).read_bytes().split(b"\n")) - 1 + 2
config["Architecture"]["Head"]["out_channels"] = classes
paddle.set_device("cpu")
model = build_model(config["Architecture"])
count = lambda layer: sum(int(p.size) for p in layer.parameters())
rows = {
    "parameters": count(model),
    "parameters by part": f"rectification {count(model.transform)}, backbone {count(model.backbone)}, head {count(model.head)}",
    "outputs": f"{classes} (blank and space included)",
}
log = (run / "train.log").read_text(encoding="utf-8", errors="replace")
iters = re.search(r"train dataloader has (\d+) iters", log)
if iters:
    rows["steps"] = f"{iters[1]} per epoch, {int(iters[1]) * config['Global']['epoch_num']} in total"
best = re.findall(r"best metric, (.*)", log)
if best:
    rows["best checkpoint"] = best[-1]
memory = re.findall(r"max_mem_allocated: (\d+) MB", log)
if memory:
    rows["peak memory allocated"] = f"{memory[-1]} MB"
for key, value in rows.items():
    print(f"#   {key}: {value}")
