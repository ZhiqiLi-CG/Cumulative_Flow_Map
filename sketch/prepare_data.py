"""Prepare ControlSketch for training and evaluation: add the CLIP image features to every sample
(as `utils/get_features.py` of SwiftSketch does) and write the data cache `<root>/<split>/<class>_data.pt`
read by train.py and metric.py."""
import argparse
import os
import sys

import numpy as np
import torch

from model import CLIPMidlleFeutures
from utils.get_data import create_data_set
from utils.parser_util import train_args
import utils.sketch_utils as sketch_utils

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="controlsketch_data")
parser.add_argument("--classes", nargs="+", default=["cat", "fish", "rabbit"])
parser.add_argument("--splits", nargs="+", default=["train", "validation"])
own = parser.parse_args()
sys.argv = sys.argv[:1]
args = train_args()

key = f"{args.image_features_type}_features"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
features_model = CLIPMidlleFeutures(device, 3).to(device)
tmp_dir = os.path.join(own.root, ".tmp")
os.makedirs(tmp_dir, exist_ok=True)
for split in own.splits:
    for cls in own.classes:
        folder = os.path.join(own.root, split, cls)
        added = 0
        for f_ in os.listdir(folder):
            path = os.path.join(folder, f_)
            entry = sketch_utils.load_entry(path, features_key=key)
            if key in entry:
                continue
            masked = sketch_utils.create_masked_image(entry["image"], entry["mask"])
            data = dict(np.load(path, allow_pickle=True))
            data[key] = features_model(masked).cpu().numpy()
            tmp = os.path.join(tmp_dir, f_)
            np.savez_compressed(tmp, **data)
            os.replace(tmp, path)
            added += 1
        print(f"{folder}: features added to {added} samples", flush=True)
        create_data_set([folder], args.target_key_name, args.image_features_type, args.canvas_width, args.canvas_height,
                        args.scaling_factor, args.cat_data_size, args.sort_by, args.use_data_cache,
                        os.path.join(own.root, split), f"{cls}_data")
os.rmdir(tmp_dir)
