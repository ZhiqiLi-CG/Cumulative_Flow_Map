"""Train the CFM x1-prediction flow-matching model for SDF generation from 64 surface points (Sec. 5.5):

    accelerate launch --multi_gpu --num_processes 4 sdf/train.py --config sdf/configs/shapenet_sdf_cfm_x1fm.yaml \
        --data data/shapenet_sdf --out runs/sdf_cfm_x1fm

`--data` holds split/<synset>/{train,val,test}.lst and sdf/<synset>/<model>.npz. data.batch_size is the batch per
process. A run resumes from <out>/latest.pt.
"""
import argparse
import os

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from torch.utils.data import DataLoader

from dataset import build_dataset
from ema import EMA
from model import build_model
from trainer import train


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="SDF data folder")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. train.max_steps=1000")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    t, d = cfg["train"], cfg["data"]
    accelerator = Accelerator(mixed_precision="fp16" if t["mixed_precision"] else "no",
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    os.makedirs(args.out, exist_ok=True)

    latest = os.path.join(args.out, "latest.pt")
    ckpt = torch.load(latest, map_location="cpu", weights_only=False) if os.path.exists(latest) else None
    start_step = ckpt["epoch"] if ckpt else 0
    set_seed(t["seed"] + start_step, device_specific=True)

    model = build_model(cfg)
    if ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t["learning_rate"]),
                                  betas=(t["adam_beta1"], t["adam_beta2"]), weight_decay=t["weight_decay"])
    loader = DataLoader(build_dataset("train", os.path.join(args.data, "split"), os.path.join(args.data, "sdf")),
                        batch_size=d["batch_size"], shuffle=True, drop_last=True, num_workers=d["num_workers"])
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    ema = EMA(model, decay=t["ema_decay"])
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        ema.load_state_dict({k: v for k, v in ckpt["ema_state_dict"].items() if not k.startswith("model.")}, strict=False)
        if accelerator.is_main_process:
            print(f"resuming from {latest} at step {start_step}", flush=True)
    del ckpt
    train(cfg, accelerator, model, ema, optimizer, loader, args.out, start_step=start_step)


if __name__ == "__main__":
    main()
