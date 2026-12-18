"""ShapeNet SDF dataset: one .npz per shape, split lists as in 3DShape2VecSet / Functional Diffusion.

Layout:
    <split_root>/ShapeNetV2_point/<category>/{train,val,test}.lst   shape ids, one per line
    <sdf_root>/<category>/<shape id>.npz    with arrays
        vol_points (N,3), vol_sdf (N,), near_points (M,3), near_sdf (M,), surface_points (S,3)
"""
import os

import numpy as np
import torch
from torch.utils import data

category_ids = {
    '02691156': 0, '02747177': 1, '02773838': 2, '02801938': 3, '02808440': 4, '02818832': 5,
    '02828884': 6, '02843684': 7, '02871439': 8, '02876657': 9, '02880940': 10, '02924116': 11,
    '02933112': 12, '02942699': 13, '02946921': 14, '02954340': 15, '02958343': 16, '02992529': 17,
    '03001627': 18, '03046257': 19, '03085013': 20, '03207941': 21, '03211117': 22, '03261776': 23,
    '03325088': 24, '03337140': 25, '03467517': 26, '03513137': 27, '03593526': 28, '03624134': 29,
    '03636649': 30, '03642806': 31, '03691459': 32, '03710193': 33, '03759954': 34, '03761084': 35,
    '03790512': 36, '03797390': 37, '03928116': 38, '03938244': 39, '03948459': 40, '03991062': 41,
    '04004475': 42, '04074963': 43, '04090263': 44, '04099429': 45, '04225987': 46, '04256520': 47,
    '04330267': 48, '04379243': 49, '04401088': 50, '04460130': 51, '04468005': 52, '04530566': 53,
    '04554684': 54,
}


class ShapeNetSDF(data.Dataset):
    def __init__(self, split_root, sdf_root, split, categories=None, sampling=True, num_samples=4096,
                 return_surface=True, surface_sampling=True, pc_size=2048, replica=16, return_name=False):
        self.pc_size = pc_size
        self.num_samples = num_samples
        self.sampling = sampling
        self.split = split
        self.return_surface = return_surface
        self.surface_sampling = surface_sampling
        self.return_name = return_name
        self.sdf_root = sdf_root
        self.point_folder = os.path.join(split_root, 'ShapeNetV2_point')
        self.real_categories = []
        if categories is None:
            categories = os.listdir(self.point_folder)
            categories = [c for c in categories
                          if os.path.isdir(os.path.join(self.point_folder, c)) and c.startswith('0')]
        categories.sort()

        self.models = []
        for c in categories:
            subpath = os.path.join(self.point_folder, c)
            assert os.path.isdir(subpath)
            if not os.path.exists(os.path.join(self.sdf_root, c)):
                continue
            self.real_categories.append(category_ids[c])
            with open(os.path.join(subpath, split + '.lst'), 'r') as f:
                models_c = f.read().split('\n')
            for m in models_c:
                if m.strip() == "":
                    continue
                npz_path = os.path.join(self.sdf_root, c, m)
                if not npz_path.endswith(".npz"):
                    npz_path += ".npz"
                if os.path.exists(npz_path):
                    self.models.append({'category': c, 'model': m.replace('.npz', '')})
                else:
                    print(f"[WARN] Missing file: {npz_path}")
        self.replica = replica

    def all_category(self):
        return self.real_categories

    def __getitem__(self, idx):
        idx = idx % len(self.models)
        category = self.models[idx]['category']
        model = self.models[idx]['model']

        data = np.load(os.path.join(self.sdf_root, category, model + ".npz"))
        vol_points = data['vol_points']
        vol_sdf = data['vol_sdf']
        near_points = data['near_points']
        near_label = data['near_sdf']
        surface = data['surface_points']

        if self.return_surface:
            if self.surface_sampling:
                ind = np.random.default_rng().choice(surface.shape[0], self.pc_size, replace=False)
                surface = surface[ind]
            surface = torch.from_numpy(surface)

        ind = np.random.default_rng().choice(vol_points.shape[0], self.num_samples, replace=False)
        vol_points2 = vol_points[ind]
        vol_sdf2 = vol_sdf[ind]

        if self.sampling:
            ind = np.random.default_rng().choice(vol_points.shape[0], 1024, replace=False)
            vol_points = vol_points[ind]
            vol_sdf = vol_sdf[ind]

            ind = np.random.default_rng().choice(near_points.shape[0], 1024, replace=False)
            near_points = near_points[ind]
            near_label = near_label[ind]

        vol_points = torch.from_numpy(vol_points)
        vol_sdf = torch.from_numpy(vol_sdf).float()
        vol_points2 = torch.from_numpy(vol_points2)
        vol_sdf2 = torch.from_numpy(vol_sdf2).float()
        near_points = torch.from_numpy(near_points)
        near_label = torch.from_numpy(near_label).float()

        # query set: 1024 volume + 1024 near-surface points; context set: num_samples volume points
        points = torch.cat([vol_points, near_points], dim=0)
        labels = torch.cat([vol_sdf, near_label], dim=0)

        if self.return_surface:
            out = (points, labels, vol_points2, vol_sdf2, surface, category_ids[category])
        else:
            out = (points, labels, category_ids[category])
        if self.return_name:
            out = out + (f"{category}_{model}",)
        return out

    def __len__(self):
        if self.split != 'train':
            return len(self.models)
        return len(self.models) * self.replica


def build_dataset(split, split_root, sdf_root, return_name=False):
    """Training uses 8192 surface points per shape, evaluation 50000 (the trainer then draws 64)."""
    pc_size = 1024 * 8 if split == 'train' else 50000
    return ShapeNetSDF(split_root, sdf_root, split=split, sampling=True, num_samples=1024 * 48,
                       return_surface=True, surface_sampling=True, pc_size=pc_size, return_name=return_name)
