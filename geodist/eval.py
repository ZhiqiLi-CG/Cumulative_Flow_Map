"""Chamfer distance (sum of the two mean nearest-neighbour distances) between a generated
point cloud and reference surface samples.

    python eval.py --ply <dir>/sample.ply --reference <normalised mesh .obj> --scale <scale.npy>
"""
import trimesh
from scipy.spatial import cKDTree as KDTree
import numpy as np

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--ply', required=True, type=str)
parser.add_argument('--reference', required=True, type=str,
                    help='reference point cloud (.ply) or the normalised mesh (.obj), from which --N points are sampled')
parser.add_argument('--N', default=1000000, type=int)
parser.add_argument('--scale', required=True, type=str)
args = parser.parse_args()

scale = np.load(args.scale)

prediction = trimesh.load(args.ply).vertices * scale
if args.reference.endswith('.ply'):
    reference = trimesh.load(args.reference).vertices * scale
else:
    np.random.seed(0)
    reference, _ = trimesh.sample.sample_surface(trimesh.load(args.reference), args.N)
    reference = reference * scale

tree = KDTree(prediction)
dist, _ = tree.query(reference)
d1 = dist
gt_to_gen_chamfer = np.mean(dist)
gt_to_gen_chamfer_sq = np.mean(np.square(dist))

tree = KDTree(reference)
dist, _ = tree.query(prediction)
d2 = dist
gen_to_gt_chamfer = np.mean(dist)
gen_to_gt_chamfer_sq = np.mean(np.square(dist))

cd = gt_to_gen_chamfer + gen_to_gt_chamfer
print(cd)