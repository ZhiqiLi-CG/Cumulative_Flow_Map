"""Few-step SDF generation for every shape of the test split from 64 of its surface points, with the EMA weights,
and its Chamfer distance, F-score and boundary loss (Table 3b):

    python sdf/eval.py --config sdf/configs/shapenet_sdf_cfm_x1fm.yaml --data data/shapenet_sdf \
        --ckpt runs/sdf_cfm_x1fm/epoch_350000.pt --steps 4

The SDF is evaluated on a 129^3 grid over [-1, 1]^3 and meshed with marching cubes at level 0; 50,000 points sampled
on the mesh are compared with 50,000 points of the shape's surface (Chamfer distance: sum of the two mean
nearest-neighbour distances; F-score at threshold 0.02). The boundary loss is the root mean square of the generated
SDF at 1/30 of the surface points. Chamfer distance and F-score are averaged over the shapes with a zero level set.
"""
import argparse
import os

import numpy as np
import torch
import trimesh
from skimage import measure
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import build_dataset
from model import build_model
from train import load_config
from trainer import NUM_COND, decode_chunked, sample

RES = 128            # the grid has RES + 1 samples per axis
NUM_POINTS = 50000   # points sampled on the generated surface
THRESHOLD = 0.02     # F-score distance threshold
SEED = 42


def surface_points(sdf):
    """Points on the zero level set of an SDF grid over [-1, 1]^3 (None if there is none)."""
    try:
        verts, faces, normals, _ = measure.marching_cubes(sdf, level=0.0)
    except (ValueError, RuntimeError):
        return None
    mesh = trimesh.Trimesh(vertices=(verts - RES / 2) / (RES / 2), faces=faces, vertex_normals=normals)
    return np.asarray(mesh.sample(NUM_POINTS), dtype=np.float32)


def chamfer_fscore(ref, gen):
    d = torch.cdist(ref[None], gen[None])[0]
    d_ref, d_gen = d.min(dim=1).values, d.min(dim=0).values
    precision, recall = (d_ref < THRESHOLD).float().mean(), (d_gen < THRESHOLD).float().mean()
    fscore = 2 * recall * precision / (recall + precision) if recall + precision > 0 else torch.zeros(())
    return (d_ref.mean() + d_gen.mean()).item(), fscore.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="SDF data folder")
    parser.add_argument("--ckpt", required=True, help="epoch_<step>.pt written by train.py")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config(args.config)
    dev = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = build_model(cfg)
    ema = torch.load(args.ckpt, map_location="cpu", weights_only=False)["ema_state_dict"]
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            p.copy_(ema[f"shadow_params.{i}"])
    model.to(dev).eval()

    dataset = build_dataset("test", os.path.join(args.data, "split"), os.path.join(args.data, "sdf"))
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=4)
    axis = torch.linspace(-1, 1, RES + 1)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 3).to(dev)
    chamfer, fscore, sq_sum, sq_n, empty = [], [], 0.0, 0, 0
    for batch in tqdm(loader, desc="Evaluating"):
        surface, categories = batch[4].to(dev), batch[5].to(dev)
        B, N = surface.shape[:2]
        point_cond = torch.gather(surface, 1, torch.randint(0, N, (B, NUM_COND, 1), device=dev).expand(-1, -1, 3))
        x, t_emb, r_emb = sample(model, categories, point_cond, args.steps)
        boundary = torch.gather(surface, 1, torch.randint(0, N, (B, N // 30, 1), device=dev).expand(-1, -1, 3))
        with torch.no_grad():
            b = model.decode(boundary, x, t_emb, r_emb).squeeze(-1)
        sq_sum, sq_n = sq_sum + (b ** 2).sum().item(), sq_n + b.numel()
        sdf = decode_chunked(model, grid.expand(B, -1, -1), x, t_emb, r_emb).reshape(B, RES + 1, RES + 1, RES + 1)
        for j in range(B):
            pts = surface_points(sdf[j].cpu().numpy())
            if pts is None:
                empty += 1
                continue
            c, f = chamfer_fscore(surface[j], torch.from_numpy(pts).to(dev))
            chamfer.append(c)
            fscore.append(f)
    print(f"{args.steps} steps, {len(chamfer) + empty} shapes, {empty} without a zero level set")
    print(f"Chamfer distance: {np.mean(chamfer):.4f}   F-score: {np.mean(fscore):.4f}   "
          f"Boundary loss: {(sq_sum / sq_n) ** 0.5:.4f}")


if __name__ == "__main__":
    main()
