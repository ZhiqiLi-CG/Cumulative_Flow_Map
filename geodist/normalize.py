"""Normalise a mesh: centre, scale into [-1, 1], then standardise by the mean / std of its
surface samples (the networks are trained on unit-variance point distributions)."""
import argparse 

import trimesh

import numpy as np

parser = argparse.ArgumentParser('Inference', add_help=False)
parser.add_argument('--path', required=True, type=str)
parser.add_argument('--output', required=True, type=str)
parser.add_argument('--scale', default=None, type=str,
                    help='if given, save the std of the surface samples here (.npy); eval.py uses it to '
                         'report distances in the coordinates of the [-1, 1]-normalised mesh')

args = parser.parse_args()

model = trimesh.load(args.path, process=False)

def normalize_meshes(mesh):
    mesh.vertices -= (mesh.vertices.max(axis=0) + mesh.vertices.min(axis=0)) / 2

    scale = (1 / np.abs(mesh.vertices).max()) * 0.99

    mesh.vertices *= scale

    points, _ = trimesh.sample.sample_surface(mesh, 10000000)

    mesh.vertices -= points.mean()
    mesh.vertices /= points.std()

    return mesh, points.std()

model, scale = normalize_meshes(model)
if args.scale is not None:
    np.save(args.scale, np.float64(scale))

model.export(args.output)