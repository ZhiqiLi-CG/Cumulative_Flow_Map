"""Train the SDF model of Table 3b / Fig. 7.

    python train.py --config configs/shapenet_sdf_x1fm.yaml --split-root <dir with ShapeNetV2_point> \
        --sdf-root <dir with per-shape npz> --out <run_dir>

An interrupted run resumes from <run_dir>/latest.pt.
"""
import argparse
import os

import torch
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from cfm_sdf import EMA, CFMFunctional, build_dataset
from common import build_accelerator, build_model, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-root", required=True)
    parser.add_argument("--sdf-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-from", default=None, help="checkpoint to initialise model and EMA from")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    o, t = cfg["optimizer"], cfg["train"]

    accelerator = build_accelerator(cfg)
    os.makedirs(args.out, exist_ok=True)

    dataset = build_dataset("train", args.split_root, args.sdf_root)
    dataloader = DataLoader(dataset, batch_size=cfg["data"]["batch_size"], shuffle=True, drop_last=True,
                            num_workers=cfg["data"]["num_workers"])

    set_seed(cfg["seed"], device_specific=True)
    model = build_model(cfg)
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": o["learning_rate"], "initial_lr": o["learning_rate"]}],
        betas=(o["adam_beta1"], o["adam_beta2"]), weight_decay=o["weight_decay"])

    latest = os.path.join(args.out, "latest.pt")
    checkpoint, resume = None, False
    if os.path.exists(latest):
        checkpoint, resume = torch.load(latest, weights_only=False, map_location="cpu"), True
    elif args.init_from:
        checkpoint = torch.load(args.init_from, weights_only=False, map_location="cpu")
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])

    def warmup(step):
        if step < o["warmup_steps"] and o["warmup_steps"] > 0:
            return step / o["warmup_steps"]
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup)
    model, optimizer, scheduler, dataloader = accelerator.prepare(model, optimizer, scheduler, dataloader)
    ema = EMA(model, decay=cfg["ema_decay"])
    start_step = 0
    if checkpoint is not None:
        ema.load_state_dict(checkpoint["ema_state_dict"])
    if resume:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_step = checkpoint["epoch"]

    def cycle(iterable):
        while True:
            for i in iterable:
                yield i

    trainer = CFMFunctional(accelerator, model, ema, device=accelerator.device, flow_ratio=t["flow_ratio"])
    trainer.train(cycle(dataloader), optimizer, max_steps=t["max_steps"], scheduler=scheduler,
                  save_int=t["save_int"], save_path=args.out, start_step=start_step)


if __name__ == "__main__":
    main()
