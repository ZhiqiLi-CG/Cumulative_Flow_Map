"""FID between a folder of generated images and the real image folder (clean-fid, mode "clean").

    python fid.py --real <CelebA-HQ-256 folder> --fake <generated folder>
"""
import argparse

from cleanfid import fid

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True)
    parser.add_argument("--fake", required=True)
    args = parser.parse_args()
    score = fid.compute_fid(args.real, args.fake, num_workers=4, batch_size=50, mode="clean")
    print(f"FID: {score}")
