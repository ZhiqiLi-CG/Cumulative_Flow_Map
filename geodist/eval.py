"""Chamfer distance (sum of the two mean nearest-neighbour distances) between a generated
point cloud and a reference mesh.

    python eval.py --ply <dir>/sample.ply --reference <mesh .obj> --vertices
"""
import trimesh
from scipy.spatial import cKDTree as KDTree
import numpy as np

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--ply', required=True, type=str)
parser.add_argument('--reference', required=True, type=str,
                    help='reference point cloud (.ply) or mesh (.obj), from which --N points are sampled')
parser.add_argument('--N', default=1000000, type=int)
parser.add_argument('--scale', default=None, type=str, help='optional .npy scale factor applied to both point sets')
parser.add_argument('--vertices', action='store_true', help='use the vertices of the reference mesh instead of sampled surface points')
args = parser.parse_args()

scale = np.load(args.scale) if args.scale else 1.0

prediction = trimesh.load(args.ply).vertices * scale
if args.reference.endswith('.ply') or args.vertices:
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