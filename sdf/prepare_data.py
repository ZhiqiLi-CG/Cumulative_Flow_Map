"""SDF samples of the ShapeNet-CoreV2 meshes with the preprocessing of sdf_gen (`preprocess/box.py`, MIT License):

    python sdf/prepare_data.py --meshes data/ShapeNetCore --sdf_gen sdf_gen --out data/shapenet_sdf/sdf

Writes <out>/<synset>/<model>.npz (vol_points, vol_sdf, near_points, near_sdf, surface_points) for every shape of
sdf_gen/shapenet_split/<synset>/{train,val,test}.lst from <meshes>/<synset>/<model>/models/model_normalized.obj.
Shapes whose file exists are skipped, so the script can be started again.
"""
import argparse
import glob
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np


def work(job):
    src, dst = job
    if os.path.exists(dst) or not os.path.exists(src):
        return
    from box import process
    np.random.seed(zlib.crc32(dst.encode()) % 2 ** 32)
    tmp = dst[:-len(".npz")] + f".part{os.getpid()}.npz"
    process(src, tmp)
    if os.path.exists(tmp):
        os.replace(tmp, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meshes", required=True)
    parser.add_argument("--sdf_gen", required=True, help="clone of https://github.com/1zb/sdf_gen")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.path.insert(0, os.path.join(os.path.abspath(args.sdf_gen), "preprocess"))
    jobs = []
    for lst in sorted(glob.glob(os.path.join(args.sdf_gen, "shapenet_split", "*", "*.lst"))):
        synset = os.path.basename(os.path.dirname(lst))
        os.makedirs(os.path.join(args.out, synset), exist_ok=True)
        for m in open(lst).read().split():
            m = m.replace(".npz", "")
            jobs.append((os.path.join(args.meshes, synset, m, "models", "model_normalized.obj"),
                         os.path.join(args.out, synset, m + ".npz")))
    with Pool(len(os.sched_getaffinity(0)), initializer=sys.path.insert,
              initargs=(0, os.path.join(os.path.abspath(args.sdf_gen), "preprocess"))) as pool:
        for _ in pool.imap_unordered(work, jobs, chunksize=4):
            pass


if __name__ == "__main__":
    main()
