"""Few-step sampling of a CFM network on geometry distributions (Algorithm 2 of the paper).

The EMA weights of the checkpoint are sampled with the Euler jump sampler of the variant:
the Karras sigma schedule (sigma_max = 80, rho = 7) for CFM-EDM, uniform time steps for the
flow-matching variants.

    python sample_cfm.py --variant cfm_edm --pth <run>/checkpoint-<epoch>.pth --num-steps 6 --output <dir> --N 1000000
"""
import argparse
import importlib
import os
from pathlib import Path

import torch
import trimesh

from ema import EMA
from train import VARIANTS


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Few-step CFM inference')
    parser.add_argument('--variant', default='cfm_edm', choices=list(VARIANTS))
    parser.add_argument('--pth', required=True, type=str)
    parser.add_argument('--N', default=1000000, type=int)
    parser.add_argument('--num-steps', default=6, type=int)
    parser.add_argument('--output', required=True, type=str)
    parser.add_argument('--depth', default=6, type=int)
    parser.add_argument('--seed', default=0, type=int)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    Path(args.output).mkdir(parents=True, exist_ok=True)
    module, net_name, _ = VARIANTS[args.variant]
    model = getattr(importlib.import_module(module), net_name)(depth=args.depth).cuda()
    checkpoint = torch.load(args.pth, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    ema = EMA(model, decay=0.9999)
    ema.load_state_dict(checkpoint['ema'], strict=True)
    ema.train(False)    # copies the EMA weights into the model
    noise = torch.randn(args.N, 3).cuda()
    sample = model.sample(batch_seeds=noise, num_steps=args.num_steps)
    trimesh.PointCloud(sample.detach().cpu().numpy()).export(os.path.join(args.output, 'sample.ply'))
