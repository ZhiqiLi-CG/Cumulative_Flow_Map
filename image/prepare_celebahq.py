"""Extract the images of a parquet copy of CelebA-HQ 256x256 into one class folder.

    python prepare_celebahq.py --parquet <folder with *.parquet> --out <celeba>

writes <celeba>/all/00000.png ... (30,000 images).
"""
import argparse
import glob
import os

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = os.path.join(args.out, "all")
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.parquet, "**", "*.parquet"), recursive=True))
    n = 0
    for path in files:
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(batch_size=256, columns=["image"]):
            for item in batch.column("image").to_pylist():
                with open(os.path.join(out, f"{n:05d}.png"), "wb") as f:
                    f.write(item["bytes"])
                n += 1
    print(f"wrote {n} images to {out}")


if __name__ == "__main__":
    main()
