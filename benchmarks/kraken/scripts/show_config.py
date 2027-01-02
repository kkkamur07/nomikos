#!/usr/bin/env python3
"""Print the hyperparameters of a PP-OCRv6 training run as "# key: value".

Usage: show_config.py [key=value ...]       ppocrv6 defaults plus overrides
       show_config.py --checkpoint X.ckpt   values stored in a checkpoint
"""
import argparse
import json

KEYS = ("variant", "height", "optimizer", "lrate", "weight_decay", "momentum", "schedule",
        "warmup", "cos_min_lr", "quit", "epochs", "lag", "batch_size",
        "accumulate_grad_batches", "gradient_clip_val", "resize")
DATA_KEYS = ("max_width", "padding", "augment", "normalization", "normalize_whitespace", "bidi_reordering")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("overrides", nargs="*")
parser.add_argument("--checkpoint")
args = parser.parse_args()

if args.checkpoint:
    import torch
    # only for checkpoints written by our own runs: this unpickles objects
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config, data = state["_module_config"], state["datamodule_hyper_parameters"]["data_config"]
    print("# effective hyperparameters (read from the checkpoint)")
else:
    from kraken.configs import (
        PPOCRv6RecognitionTrainingConfig,
        PPOCRv6RecognitionTrainingDataConfig,
    )
    values = {}
    for item in args.overrides:
        key, value = item.split("=", 1)
        if key not in KEYS + DATA_KEYS:
            parser.error(f"unknown key {key}")
        try:
            values[key] = json.loads(value)
        except ValueError:
            values[key] = value
    config = PPOCRv6RecognitionTrainingConfig(**{k: v for k, v in values.items() if k in KEYS})
    data = PPOCRv6RecognitionTrainingDataConfig(**{k: v for k, v in values.items() if k in DATA_KEYS})
    print("# expected hyperparameters (ppocrv6 defaults plus overrides)")
for source, keys in ((config, KEYS), (data, DATA_KEYS)):
    for key in keys:
        print(f"#   {key}: {getattr(source, key, 'n/a')}")
