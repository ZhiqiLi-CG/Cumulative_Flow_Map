"""Predicts the joints of every shape of the RigNet test split and compares them with the reference joints (Table 3a):

    python joints/eval.py --config joints/configs/rignet_cfm_ddim.yaml --data data/rignet \
        --ckpt runs/joints_cfm_ddim/epoch_200.pt --steps 10

The generated points are rounded to a grid of spacing 1/32 and duplicates are removed, which gives the predicted
joints. IoU, precision and recall count the pairs of a Hungarian matching that are closer than 0.1, with the bounding
box of the shape scaled to [-1, 1]. CD-J2J is the mean of the two average nearest-neighbour distances between the
joint sets, with the bounding box scaled to [-0.75, 0.75]. All four are averaged over the shapes. --out writes the
predicted joints of each shape as <out>/<name>.ply.
"""
import argparse
import os

import numpy as np
import torch
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from tqdm import tqdm

from cfm import CFMDDIM
from dataset import RigNetJoints
from network import JointNet
from train import load_config

GRID = 32            # grid points per unit length
TOLERANCE = 0.1      # largest distance of a matched pair
CD_SCALE = 0.75      # half size of the bounding box for CD-J2J
BATCH = 30
SEED = 4780


def joint_set(points):
    """Returns the distinct joints of a generated point set [N, 3]."""
    return np.unique(np.clip(np.round(points * GRID), -2 * GRID, 2 * GRID) / GRID, axis=0)


def joint_metrics(pred, ref):
    """Returns CD-J2J, IoU, precision and recall."""
    d = cdist(pred, ref)
    chamfer = CD_SCALE * (d.min(1).mean() + d.min(0).mean()) / 2
    matched = (d[linear_sum_assignment(d)] <= TOLERANCE).sum()
    return chamfer, 2 * matched / (len(pred) + len(ref)), matched / len(pred), matched / len(ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="folder written by prepare_rignet.py")
    parser.add_argument("--ckpt", required=True, help="epoch_<n>.pt written by train.py")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--out", help="folder for the predicted joints")
    args = parser.parse_args()
    cfg, device = load_config(args.config), torch.device("cuda")
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    model = JointNet(**cfg["model"])
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False)["model"])
    model.to(device).eval()
    diffusion = CFMDDIM(cfg["generative"], device)
    dataset = RigNetJoints(args.data, "test", cfg["data"]["num_points"])
    items = [dataset[i] for i in range(len(dataset))]
    scores = []
    for i in tqdm(range(0, len(items), BATCH), desc="Evaluating"):
        points = torch.stack([p for p, _ in items[i:i + BATCH]]).to(device)
        generated = diffusion.sample(model, points, args.steps).transpose(1, 2).cpu().numpy()
        for k, x in enumerate(generated):
            pred, ref = joint_set(x), np.unique(items[i + k][1].numpy().T, axis=0)
            scores.append(joint_metrics(pred, ref))
            if args.out:
                os.makedirs(args.out, exist_ok=True)
                trimesh.PointCloud(pred).export(os.path.join(args.out, f"{dataset.shapes[i + k]['name']}.ply"))
    chamfer, iou, precision, recall = 100 * np.mean(scores, axis=0)
    print(f"{args.steps} steps, {len(scores)} shapes")
    print(f"CD-J2J: {chamfer:.2f}%   IoU: {iou:.1f}%   Precision: {precision:.1f}%   Recall: {recall:.1f}%")


if __name__ == "__main__":
    main()
