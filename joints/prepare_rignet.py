"""Prepares the training and test shapes from the pre-processed RigNet dataset:

    python joints/prepare_rignet.py --rignet data/rignet_raw --out data/rignet

Reads <rignet>/{train,test}_final.txt, obj_remesh/ and rig_info_remesh/ and writes <out>/{train,test}.pkl. Each shape
is stored with its name, its joints and up to 20,000 points spread evenly on its surface. The z axis points up, and the
bounding box is centered and scaled to [-1, 1].
"""
import argparse
import os
import pickle
from multiprocessing import Pool

import numpy as np
import trimesh

ROTATION = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])      # maps the y axis to the z axis
NUM_POINTS = 20000


def read_joints(path):
    with open(path) as f:
        return np.array([line.split()[2:5] for line in f if line.startswith("joints ")], dtype=np.float64)


def process(job):
    root, name, seed = job
    mesh = trimesh.load(os.path.join(root, "obj_remesh", f"{name}.obj"), force="mesh")
    vertices = np.asarray(mesh.vertices) @ ROTATION.T
    joints = read_joints(os.path.join(root, "rig_info_remesh", f"{name}.txt")) @ ROTATION.T
    low, high = vertices.min(0), vertices.max(0)
    center, scale = (low + high) / 2, 2.0 / (high - low).max()
    vertices, joints = (vertices - center) * scale, (joints - center) * scale
    points, _ = trimesh.sample.sample_surface_even(trimesh.Trimesh(vertices, mesh.faces), NUM_POINTS, seed=seed)
    return {"name": name, "joints": joints, "points": np.asarray(points)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rignet", required=True, help="unpacked RigNet dataset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for split in ("train", "test"):
        with open(os.path.join(args.rignet, f"{split}_final.txt")) as f:
            names = f.read().split()
        with Pool(args.workers) as pool:
            shapes = pool.map(process, [(args.rignet, name, i) for i, name in enumerate(names)], chunksize=4)
        with open(os.path.join(args.out, f"{split}.pkl"), "wb") as f:
            pickle.dump(shapes, f)
        print(f"{split}: {len(shapes)} shapes")


if __name__ == "__main__":
    main()
