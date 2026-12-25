"""The RigNet shapes as surface points, each paired with its closest skeleton joint."""
import os
import pickle

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset


class RigNetJoints(Dataset):
    """Each item is a pair (points, joints) of arrays [3, num_points] with coordinates in [-1, 1], where joints[:, i]
    is the joint closest to points[:, i]."""

    def __init__(self, root, split, num_points):
        with open(os.path.join(root, f"{split}.pkl"), "rb") as f:
            self.shapes = pickle.load(f)
        self.num_points = num_points

    def __len__(self):
        return len(self.shapes)

    def __getitem__(self, i):
        points, joints = self.shapes[i]["points"], self.shapes[i]["joints"]
        points = points[np.random.choice(len(points), self.num_points, replace=False)]
        points = points[np.lexsort(points.T)]                # sorted by z, then y, then x
        nearest = joints[cKDTree(joints).query(points)[1]]
        return torch.from_numpy(points.T.copy()).float(), torch.from_numpy(nearest.T.copy()).float()
