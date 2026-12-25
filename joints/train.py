"""Trains the joint-prediction model on RigNet, first as a multi-step DDIM model and then with CFM-DDIM:

    python joints/train.py --config joints/configs/rignet_ddim.yaml --data data/rignet --out runs/joints_ddim
    python joints/train.py --config joints/configs/rignet_cfm_ddim.yaml --data data/rignet --out runs/joints_cfm_ddim \
        --init-from runs/joints_ddim/epoch_2100.pt

--init-from loads the network and the optimizer state. A run resumes from the newest epoch_*.pt of its folder.
"""
import argparse
import glob
import os

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from cfm import CFMDDIM
from dataset import RigNetJoints
from network import JointNet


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


def newest_checkpoint(out):
    files = glob.glob(os.path.join(out, "epoch_*.pt"))
    return max(files, key=lambda p: int(os.path.basename(p)[len("epoch_"):-len(".pt")]), default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="folder written by prepare_rignet.py")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--init-from", help="checkpoint a new run starts from")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. train.save_epochs=10")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    t_cfg, device = cfg["train"], torch.device("cuda")
    schedule = t_cfg["lr_schedule"]
    os.makedirs(args.out, exist_ok=True)

    model = JointNet(**cfg["model"]).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=schedule[0][1], weight_decay=t_cfg["weight_decay"])
    start, resume = 0, newest_checkpoint(args.out)
    if resume or args.init_from:
        ckpt = torch.load(resume or args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start = ckpt["epoch"] if resume else 0
        print(f"{'resuming' if resume else 'starting'} from {resume or args.init_from}", flush=True)
        del ckpt
    seed = t_cfg["seed"] + start
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = t_cfg["tf32"]

    loader = DataLoader(RigNetJoints(args.data, "train", cfg["data"]["num_points"]), batch_size=t_cfg["batch_size"],
                        shuffle=True, drop_last=True, num_workers=cfg["data"]["num_workers"])
    diffusion = CFMDDIM(cfg["generative"], device)
    accum = t_cfg["grad_accum"]
    for epoch in range(start, schedule[-1][0]):
        lr = next(lr for last, lr in schedule if epoch < last)
        for group in optimizer.param_groups:
            group["lr"] = lr
        total = 0.0
        for i, (points, joints) in enumerate(loader):
            points, joints = points.to(device), joints.to(device)
            t, r = diffusion.sample_t_r(len(points), t_cfg["time_dist"], t_cfg["flow_ratio"], device)
            loss = diffusion.loss(model, joints, points, t, r).mean()
            (loss * t_cfg["loss_scale"] / accum).backward()
            total += loss.item()
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        line = f"epoch {epoch + 1}  lr {lr:.3e}  loss {total / len(loader):.6f}"
        print(line, flush=True)
        with open(os.path.join(args.out, "log.txt"), "a") as f:
            f.write(line + "\n")
        if (epoch + 1) % t_cfg["save_epochs"] == 0 or epoch + 1 == schedule[-1][0]:
            path = os.path.join(args.out, f"epoch_{epoch + 1}.pt")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1}, path + ".tmp")
            os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
