# --------------------------------------------------------
# Data pipeline adapted from
# Functional Diffusion: https://github.com/1zb/functional-diffusion (MIT License)
# 3DShape2VecSet:       https://github.com/1zb/3DShape2VecSet (MIT License)
# --------------------------------------------------------
import os

import numpy as np
import torch
from torch.utils import data

SYNSET_IDS = [
    '02691156', '02747177', '02773838', '02801938', '02808440', '02818832', '02828884', '02843684', '02871439',
    '02876657', '02880940', '02924116', '02933112', '02942699', '02946921', '02954340', '02958343', '02992529',
    '03001627', '03046257', '03085013', '03207941', '03211117', '03261776', '03325088', '03337140', '03467517',
    '03513137', '03593526', '03624134', '03636649', '03642806', '03691459', '03710193', '03759954', '03761084',
    '03790512', '03797390', '03928116', '03938244', '03948459', '03991062', '04004475', '04074963', '04090263',
    '04099429', '04225987', '04256520', '04330267', '04379243', '04401088', '04460130', '04468005', '04530566',
    '04554684',
]
CATEGORY_IDS = {c: i for i, c in enumerate(SYNSET_IDS)}


class ShapeNetSDF(data.Dataset):
    """ShapeNet-CoreV2 SDF samples.

    `split_root/<synset>/{train,val,test}.lst` list the shapes of each split, `sdf_root/<synset>/<model>.npz` holds
    `vol_points`, `vol_sdf` (uniform samples in [-1, 1]^3), `near_points`, `near_sdf` (samples near the surface) and
    `surface_points`. Each item is (query points, query SDF, context points, context SDF, surface points, category):
    1,024 uniform and 1,024 near-surface query samples, 49,152 uniform context samples and `surface_size` surface points.
    """

    def __init__(self, split_root, sdf_root, split, surface_size, num_context=1024 * 48, replica=16):
        self.split = split
        self.sdf_root = sdf_root
        self.surface_size = surface_size
        self.num_context = num_context
        self.replica = replica
        self.models = []
        for c in sorted(os.listdir(split_root)):
            if c not in CATEGORY_IDS or not os.path.isdir(os.path.join(sdf_root, c)):
                continue
            with open(os.path.join(split_root, c, split + '.lst')) as f:
                names = [m.strip().replace('.npz', '') for m in f.read().split('\n') if m.strip()]
            self.models += [(c, m) for m in names if os.path.exists(os.path.join(sdf_root, c, m + '.npz'))]

    def __len__(self):
        return len(self.models) * self.replica if self.split == 'train' else len(self.models)

    def __getitem__(self, idx):
        category, model = self.models[idx % len(self.models)]
        d = np.load(os.path.join(self.sdf_root, category, model + '.npz'))
        rng = np.random.default_rng()
        vol_points, vol_sdf = d['vol_points'], d['vol_sdf']
        near_points, near_sdf = d['near_points'], d['near_sdf']
        surface = d['surface_points']
        surface = surface[rng.choice(surface.shape[0], self.surface_size, replace=False)]
        ind = rng.choice(vol_points.shape[0], self.num_context, replace=False)
        context_points, context_sdf = vol_points[ind], vol_sdf[ind]
        ind = rng.choice(vol_points.shape[0], 1024, replace=False)
        vol_points, vol_sdf = vol_points[ind], vol_sdf[ind]
        ind = rng.choice(near_points.shape[0], 1024, replace=False)
        near_points, near_sdf = near_points[ind], near_sdf[ind]
        points = torch.from_numpy(np.concatenate([vol_points, near_points], axis=0))
        sdf = torch.from_numpy(np.concatenate([vol_sdf, near_sdf], axis=0)).float()
        return (points, sdf, torch.from_numpy(context_points), torch.from_numpy(context_sdf).float(),
                torch.from_numpy(surface), CATEGORY_IDS[category])


def build_dataset(split, split_root, sdf_root):
    """Training items carry 8,192 surface points, evaluation items 50,000 (the reference surface of the metrics)."""
    return ShapeNetSDF(split_root, sdf_root, split, surface_size=1024 * 8 if split == 'train' else 50000)
