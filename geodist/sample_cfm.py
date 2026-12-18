"""Few-step sampling for the CFM-EDM network (Algorithm 2 of the paper, EDM instantiation).

NOTE: this file is NOT part of the original research code. The original repository contains
the CFM-EDM training loss (models_cfm_edm.py) but no sampler for its (x, sigma, sigma_r)
network; this script is a direct transcription of Algorithm 2 with
    F[m, x, t, r] = x + (r - t) * (x - m) / t,     m = D_{t -> r}(x),
on the Karras sigma schedule of the baseline sampler (sigma_max = 80, sigma_min = 0.002,
rho = 7). The last step jumps to sigma_min and returns the network output.

    python sample_cfm.py --pth <run>/checkpoint-999.pth --num-steps 6 --output <dir> --N 1000000
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import trimesh

from models_cfm_edm import EDMPrecond


@torch.no_grad()
def cfm_edm_sampler(net, latents, num_steps, sigma_min=0.002, sigma_max=80, rho=7):
    step_indices = torch.arange(num_steps + 1, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / num_steps * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    x = latents.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        denoised = net(x, t_cur.expand(1), t_next.expand(1)).to(torch.float64)
        if i == num_steps - 1:
            return denoised
        x = x + (t_next - t_cur) * (x - denoised) / t_cur


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Few-step CFM-EDM inference')
    parser.add_argument('--pth', required=True, type=str)
    parser.add_argument('--N', default=1000000, type=int)
    parser.add_argument('--num-steps', default=6, type=int)
    parser.add_argument('--output', required=True, type=str)
    parser.add_argument('--depth', default=6, type=int)
    parser.add_argument('--seed', default=0, type=int)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    model = EDMPrecond(depth=args.depth).cuda()
    model.load_state_dict(torch.load(args.pth, map_location='cpu', weights_only=False)['model'], strict=True)
    model.eval()
    noise = torch.randn(args.N, 3).cuda()
    sample = cfm_edm_sampler(model, noise, args.num_steps)
    trimesh.PointCloud(sample.detach().cpu().numpy()).export(os.path.join(args.output, 'sample.ply'))
