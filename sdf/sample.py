"""Sample SDF grids conditioned on 64 surface points (Fig. 7; input of the Chamfer / F-score evaluation).

    python sample.py --config configs/shapenet_sdf_x1fm.yaml --ckpt <run_dir>/latest.pt \
        --split-root ... --sdf-root ... --out <sample_dir> --steps 4

For every shape writes <name>_sdf.npy (grid), <name>_cond.npy (the 64 conditioning points),
<name>_gt.npy (50000 ground-truth surface points), <name>.obj (marching cubes at level 0) and
<name>_points.npy (50000 points sampled on that mesh).
"""
import argparse
import os

import numpy as np
import torch
import trimesh
from accelerate.utils import set_seed
from skimage import measure
from torch.utils.data import DataLoader
from tqdm import tqdm

from cfm_sdf import CFMFunctional, build_dataset
from common import build_accelerator, load_config, load_for_inference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split-root", required=True)
    parser.add_argument("--sdf-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--res", type=int, default=128, help="grid has res+1 samples per axis")
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-shapes", type=int, default=None)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    accelerator = build_accelerator(cfg)
    torch.manual_seed(args.seed)
    set_seed(args.seed, device_specific=True)
    model = load_for_inference(cfg, args.ckpt, accelerator, use_ema=not args.no_ema)
    trainer = CFMFunctional(accelerator, model, None, device=accelerator.device)

    dataset = build_dataset(args.split or cfg["data"]["eval_split"], args.split_root, args.sdf_root, return_name=True)
    loader = DataLoader(dataset, batch_size=cfg["data"]["eval_batch_size"], shuffle=False, num_workers=1)
    os.makedirs(args.out, exist_ok=True)

    n = args.res + 1
    axis = torch.linspace(-1, 1, n)
    X, Y, Z = torch.meshgrid(axis, axis, axis, indexing="ij")
    coords = torch.stack([X, Y, Z], dim=-1).reshape(-1, 3)

    done = 0
    for batch in tqdm(loader):
        names = batch[6]
        batch = [b.to(accelerator.device) for b in batch[:6]]
        B = batch[5].shape[0]
        grid_query = coords.unsqueeze(0).expand(B, -1, -1).to(accelerator.device)
        sdf, cond = trainer.sample(batch, model, grid_query, n_steps=args.steps)
        sdf = sdf.float().reshape(B, n, n, n).cpu().numpy()
        for j in range(B):
            base = os.path.join(args.out, names[j])
            np.save(base + "_sdf.npy", sdf[j])
            np.save(base + "_cond.npy", cond[j].cpu().numpy())
            np.save(base + "_gt.npy", batch[4][j].cpu().numpy())
            try:
                verts, faces, normals, _ = measure.marching_cubes(sdf[j], level=0.0)
            except ValueError:
                continue  # no zero level set
            verts = (verts - args.res / 2) / (args.res / 2)
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
            mesh.export(base + ".obj")
            np.save(base + "_points.npy", np.asarray(mesh.sample(50000), dtype=np.float32))
        done += B
        if args.max_shapes and done >= args.max_shapes:
            break


if __name__ == "__main__":
    main()
