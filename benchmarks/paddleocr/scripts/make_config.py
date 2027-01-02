#!/usr/bin/env python3
"""Write the PaddleOCR training config of one dataset.

Usage: make_config.py <lang> <run_dir> [--epochs N] [--batch N]

Starts from PaddleOCR/configs/rec/rec_svtrnet.yml (SVTR-Tiny), puts in the
SVTR-Small architecture and changes what the data forces. Prints every value
that differs from rec_svtrnet.yml as "#   key: default -> value".
"""
import argparse
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "PaddleOCR" / "configs" / "rec" / "rec_svtrnet.yml"

# rec_svtr_small_8local_7global_stn_en.yml, shipped by PaddleOCR in
# rec_svtr_small_none_ctc_en_train.tar next to the pretrained weights
SMALL = {
    "embed_dim": [96, 192, 256],
    "depth": [3, 6, 6],
    "num_heads": [3, 6, 8],
    "mixer": ["Local"] * 8 + ["Global"] * 7,
}
# 512 halved until the training fits into 27 GB, the part of GPU 0 that is free
BATCH = {"coptic": 512, "armenian": 256, "greek": 64, "east_syriac": 128, "west_syriac": 256}
# The default 20 epochs are 80 steps on the small datasets. Train for at least
# this many steps and validate about every EVAL_STEPS.
MIN_STEPS, EVAL_STEPS = 10000, 100


def flatten(node, prefix=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from flatten(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(node, list) and node and all(isinstance(v, dict) for v in node):
        for value in node:
            yield from flatten(value, prefix)
    else:
        yield prefix, node


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lang")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()

    default = dict(flatten(yaml.safe_load(BASE.read_text(encoding="utf-8"))))
    config = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    data = ROOT / "runs" / args.lang / "data"
    stats = json.loads((data / "stats.json").read_text(encoding="utf-8"))
    run = args.run_dir.resolve()

    # The loader resizes to height 64, the STN then samples height 32. The
    # width covers the 95th percentile of the training aspect ratios at height
    # 64, rounded up to a multiple of 16. One output step is 8 loader pixels.
    height = config["Train"]["dataset"]["transforms"][3]["SVTRRecResizeImg"]["image_shape"][1]
    width = 16 * math.ceil(stats["train"]["aspect_ratio_p95"] * height / 16)
    steps = width // 8
    needed = max(stats[s]["max_ctc_steps"] for s in ("train", "val"))
    if steps < needed:
        raise SystemExit(f"{args.lang}: {steps} output steps, the longest line needs {needed}")

    batch = min(args.batch or BATCH[args.lang], config["Train"]["loader"]["batch_size_per_card"])
    per_epoch = stats["train"]["lines"] // batch  # drop_last
    if not per_epoch:
        raise SystemExit(f"{args.lang}: batch {batch} is larger than the training set")

    g = config["Global"]
    lr = config["Optimizer"]["lr"]
    warmup = lr["warmup_epoch"] / g["epoch_num"]  # a tenth of the training
    g["epoch_num"] = args.epochs or max(g["epoch_num"], math.ceil(MIN_STEPS / per_epoch))
    lr["warmup_epoch"] = max(1, round(warmup * g["epoch_num"]))
    g["save_model_dir"] = str(run / "checkpoints")
    g["save_epoch_step"] = g["epoch_num"]  # best_accuracy and latest are always kept
    g["eval_batch_epoch"] = math.ceil(EVAL_STEPS / per_epoch)  # replaces eval_batch_step
    g["character_dict_path"] = str(data / "dict.txt")
    g["character_type"] = args.lang
    g["max_text_length"] = max(stats[s]["max_text_length"] for s in ("train", "val"))
    g["use_space_char"] = True
    g["save_res_path"] = str(run / "predictions" / "test.txt")
    g["infer_img"] = str(data / "test")
    g["d2s_train_image_shape"] = [3, height, width]

    arch = config["Architecture"]
    arch["Backbone"].update(SMALL)
    arch["Backbone"]["img_size"] = [height // 2, width // 2]
    arch["Backbone"]["out_char_num"] = steps
    arch["Transform"]["tps_outputsize"] = [height // 2, width // 2]

    for section, split in (("Train", "train"), ("Eval", "val")):
        dataset = config[section]["dataset"]
        dataset["name"] = "SimpleDataSet"
        dataset["data_dir"] = str(data)
        dataset["label_file_list"] = [str(data / f"{split}_list.txt")]
        for op in dataset["transforms"]:
            if "SVTRRecResizeImg" in op:
                op["SVTRRecResizeImg"]["image_shape"] = [3, height, width]
        loader = config[section]["loader"]
        loader["batch_size_per_card"] = min(loader["batch_size_per_card"], batch)

    run.mkdir(parents=True, exist_ok=True)
    with (run / "config.yml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    for key, value in flatten(config):
        if key not in default:
            print(f"#   {key}: (not set) -> {value}")
        elif default[key] != value:
            print(f"#   {key}: {default[key]} -> {value}")


if __name__ == "__main__":
    main()
