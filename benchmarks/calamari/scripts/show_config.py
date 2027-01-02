#!/usr/bin/env python3
"""Print the main settings of a Calamari training as "#   key: value".

Usage: show_config.py runs/<lang>/checkpoints/best.ckpt.json
"""
import json
import sys


def name(obj):
    return obj["__cls__"].split(":")[1].replace("ProcessorParams", "").replace("LayerParams", "")


def options(obj, skip=("__cls__", "modes", "replacements", "name", "ctc_decoder_params")):
    out = []
    for key, value in obj.items():
        if key in skip:
            continue
        if isinstance(value, dict):
            value = f"{value['x']}x{value['y']}" if "x" in value else name(value)
        out.append(f"{key}={value}")
    return f"({', '.join(out)})" if out else ""


with open(sys.argv[1], encoding="utf-8") as _f:
    p = json.load(_f)
data, model, stop = p["scenario"]["data"], p["scenario"]["model"], p["early_stopping"]
rows = {
    "network": " > ".join(name(x) + options(x) for x in model["layers"]),
    "classes": f"{model['classes']} (codec from the data, blank included)",
    "line_height": data["line_height"],
    "input_channels": data["input_channels"],
    "optimizer": name(p["optimizer"]) + options(p["optimizer"]),
    "learning_rate": f"{p['learning_rate']['lr']} {name(p['learning_rate'])}",
    "ema_decay": p["ema_decay"],
    "batch_size": p["gen"]["setup"]["train"]["batch_size"],
    "epochs": f"{p['epochs']} at most, per stage",
    "early_stopping": f"{stop['monitor']} ({stop['mode']}), frequency {stop['frequency']}, n_to_go {stop['n_to_go']}, "
                      f"counts only below {stop['upper_threshold']}",
    "data_aug_retrain_on_original": p["data_aug_retrain_on_original"],
    "random_seed": p["random_seed"],
    "warmstart": p["warmstart"]["model"],
    "best model saved in": f"stage {p['current_stage']} (0 augmented data, 1 original data), "
                           f"epoch {p['current_epoch']}, {stop['monitor']} {stop['current']}",
}
for key, value in rows.items():
    print(f"#   {key}: {value}")
for part in ("pre_proc", "post_proc"):
    print(f"#   {part}:")
    for proc in data[part]["processors"]:
        print(f"#     {name(proc)}{options(proc)} [{', '.join(proc['modes'])}]")
