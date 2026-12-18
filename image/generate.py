"""Generate images from a checkpoint with a given number of sampling steps.

    python generate.py --config configs/celebahq_latent_dit_cfm_ddim.yaml --ckpt <run>/epoch_400000.pt \
        --steps 1 --out <dir> --num 50000

Sampling schedules
  ddim_x1  --steps 1 : [T-1, 0]
           --steps 2 : [T-1, 500, 0]
           --steps 4 : [T-1, 800, 650, 500, 0]            (the schedules of the original evaluation code)
           other N   : N uniformly spaced DDIM steps, each evaluated at (t, r = next t)
           --time-points a,b,c,... overrides the schedule (decreasing, ending at 0)
           --instantaneous : evaluate at (t, r = t), i.e. plain multi-step DDIM
  fm_u / fm_x1 : N uniform steps on [0, 1]; --time-points overrides (increasing, 0 ... 1)
The EMA weights are used unless --no-ema is given.
"""
import argparse
import os

import numpy as np
import torch
from accelerate import Accelerator
from torchvision.utils import save_image

from cfm_image.models import EMA
from cfm_image.utils import decode_latents_general, load_state_dict_compatible
from train import build_model, build_trainer, load_config

DDIM_SCHEDULES = {1: [999, 0], 2: [999, 500, 0], 4: [999, 800, 650, 500, 0]}


@torch.no_grad()
def sample_batch(cfg, trainer, model, xt, steps, time_points, instantaneous):
    T = cfg["generative"]["T"]
    if cfg["method"] == "ddim_x1":
        if instantaneous:
            seq = [int(v) for v in np.linspace(0, T - 1, steps).round()] if steps > 1 else [T - 1]
            x = xt
            seq_next = [-1] + seq[:-1]
            for i, j in zip(reversed(seq), reversed(seq_next)):
                t = torch.full((xt.shape[0], 1), i, device=xt.device, dtype=torch.long)
                at = trainer.alpha_bar[t].view(-1, 1, 1, 1)
                at_next = trainer.alpha_bar[j].view(1, 1, 1, 1) if j != -1 else torch.ones(1, 1, 1, 1, device=xt.device)
                x0 = model.real_forward(x, t, t)
                eps = (x - torch.sqrt(at) * x0) / torch.sqrt(1 - at)
                x = torch.sqrt(at_next) * x0 + torch.sqrt(1 - at_next) * eps
            return x0
        if time_points is None and steps in DDIM_SCHEDULES and T == 1000:
            time_points = DDIM_SCHEDULES[steps]
        if time_points is not None:
            return trainer.sample_few_step(model, xt, time_points)
        seq = sorted(set(int(v) for v in np.linspace(0, T - 1, steps).round()))
        xs, x0_preds = trainer.sample_ddim(seq, model, xt.shape[0], xt, progress=False)
        return x0_preds[-1].to(xt.device)
    if time_points is None:
        time_points = np.linspace(0.0, 1.0, steps + 1).tolist()
    return trainer.sample_few_step(model, xt, time_points)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--time-points", default=None)
    parser.add_argument("--instantaneous", action="store_true")
    parser.add_argument("--num", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vae", default=None)
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]

    accelerator = Accelerator()
    device = accelerator.device
    model = build_model(cfg)
    checkpoint = torch.load(args.ckpt, weights_only=False, map_location='cpu')
    load_state_dict_compatible(model, checkpoint['model_state_dict'])
    model = model.to(device)
    ema = EMA(model, decay=0.9999)
    ema.load_state_dict(checkpoint['ema_state_dict'])
    ema.to(device)
    vae = None
    if d["type"] == "latent":
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(args.vae or d["vae"]).to(device)
    trainer = build_trainer(cfg, accelerator, model, ema, vae)
    if not args.no_ema:
        ema.train(False)
    model.eval()

    time_points = None
    if args.time_points:
        time_points = [float(v) for v in args.time_points.split(",")]
        if cfg["method"] == "ddim_x1":
            time_points = [int(v) for v in time_points]

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    generated = 0
    while generated < args.num:
        current_bs = min(args.batch_size, args.num - generated)
        xt = torch.randn((current_bs, d["channel"], d["n_x"], d["n_x"]), device=device)
        x = sample_batch(cfg, trainer, model, xt, args.steps, time_points, args.instantaneous)
        if vae is not None:
            imgs = decode_latents_general(vae, x / d["vae_latent_scale"], return_type="tensor").to("cpu")
        else:
            imgs = ((x + 1) / 2).clamp(0, 1).to("cpu")
        for i in range(current_bs):
            save_image(imgs[i], os.path.join(args.out, f"{generated + i:06d}.png"))
        generated += current_bs
    print(f"Generated {generated} images in {args.out}")


if __name__ == "__main__":
    main()
