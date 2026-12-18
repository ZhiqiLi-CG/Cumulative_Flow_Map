"""Metrics of Table 3b.

Boundary loss (and Eikonal residual), computed with the model:
    python eval.py boundary --config configs/shapenet_sdf_x1fm.yaml --ckpt <ckpt> \
        --split-root ... --sdf-root ... --steps 4

Chamfer distance and F-score (threshold 0.02) on the output of sample.py:
    python eval.py chamfer --samples <sample_dir>
"""
import argparse
import glob
import os

import numpy as np
import torch
from tqdm import tqdm


def chamfer_distance_separate(x, y):
    x, y = x.contiguous(), y.contiguous()
    diff_xy = torch.cdist(x, y, p=2)
    dist_x = diff_xy.min(dim=2).values
    dist_y = diff_xy.min(dim=1).values
    return dist_x, dist_y


def chamfer(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chamfers, fscores = [], []
    files = sorted(glob.glob(os.path.join(args.samples, "*_points.npy")))
    for f in tqdm(files):
        pts_gen = np.load(f)
        pts_gt = np.load(f.replace("_points.npy", "_gt.npy")).astype(np.float32)
        if pts_gt.shape[0] > args.sample_size:
            pts_gt = pts_gt[np.random.choice(pts_gt.shape[0], size=args.sample_size, replace=False)]
        if pts_gen.shape[0] > args.sample_size:
            pts_gen = pts_gen[np.random.choice(pts_gen.shape[0], size=args.sample_size, replace=False)]
        x = torch.from_numpy(pts_gt).unsqueeze(0).to(device)
        y = torch.from_numpy(pts_gen).unsqueeze(0).to(device)
        dist1, dist2 = chamfer_distance_separate(x, y)
        chamfers.append((dist1.mean() + dist2.mean()).item())
        threshold = 0.02
        recall = torch.sum(dist2 < threshold).float() / dist2.numel()
        precision = torch.sum(dist1 < threshold).float() / dist1.numel()
        fscore = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else torch.tensor(0.0)
        fscores.append(float(fscore))
    n_all = len(glob.glob(os.path.join(args.samples, "*_sdf.npy")))
    print(f"shapes with a surface: {len(files)} / {n_all}")
    print(f"Chamfer: {np.mean(chamfers):.6f}")
    print(f"F-score: {np.mean(fscores):.6f}")


def boundary(args):
    from accelerate.utils import set_seed
    from torch.utils.data import DataLoader

    from cfm_sdf import CFMFunctional, build_dataset
    from common import build_accelerator, load_config, load_for_inference

    cfg = load_config(args.config, args.set)
    accelerator = build_accelerator(cfg)
    torch.manual_seed(args.seed)
    set_seed(args.seed, device_specific=True)
    model = load_for_inference(cfg, args.ckpt, accelerator, use_ema=not args.no_ema)
    trainer = CFMFunctional(accelerator, model, None, device=accelerator.device)
    dataset = build_dataset(args.split or cfg["data"]["eval_split"], args.split_root, args.sdf_root)
    loader = DataLoader(dataset, batch_size=cfg["data"]["eval_batch_size"], shuffle=False, num_workers=1)

    all_val_sum, all_val_n, all_eik = 0.0, 0, 0.0
    for k, batch in enumerate(tqdm(loader)):
        batch = [b.to(accelerator.device) for b in batch]
        val_sum, val_n, eik = trainer.eval(batch, model, n_steps=args.steps)
        all_val_sum += val_sum
        all_val_n += val_n
        all_eik += eik
        if args.max_batches and k + 1 >= args.max_batches:
            break
    print(f"Total samples: {all_val_n}")
    print(f"Mean Boundary Loss: {all_val_sum/all_val_n:.8f} {(all_val_sum/all_val_n)**0.5:.8f}")
    print(f"Mean Eikonal Loss: {all_eik/all_val_n:.8f} {(all_eik/all_val_n)**0.5:.8f}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("chamfer")
    p.add_argument("--samples", required=True)
    p.add_argument("--sample-size", type=int, default=50000)
    p = sub.add_parser("boundary")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split-root", required=True)
    p.add_argument("--sdf-root", required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--split", default=None)
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    {"chamfer": chamfer, "boundary": boundary}[args.cmd](args)


if __name__ == "__main__":
    main()
