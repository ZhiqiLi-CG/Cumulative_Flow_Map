"""Joint-prediction metrics of Table 3a (CD-J2J, IoU, precision, recall) on the output of infer.py.

    python cal_metric.py --samples <model_dir>/<experiment_name>/syn_firstx
"""
import argparse
import glob
import os

import numpy as np
import open3d as o3d


def cd_j2j(pred_xyz: np.ndarray, ref_xyz: np.ndarray, halve: bool = False) -> float:
    """
    pred_xyz: (Np, 3)
    ref_xyz:  (Ng, 3)
    CD-J2J = mean_{pred} NN-dist + mean_{ref} NN-dist (optionally /2).
    """
    P = np.asarray(pred_xyz, dtype=np.float64)
    G = np.asarray(ref_xyz, dtype=np.float64)
    assert P.ndim == 2 and G.ndim == 2 and P.shape[1] == 3 and G.shape[1] == 3

    Np, Ng = P.shape[0], G.shape[0]
    if Np == 0 and Ng == 0:
        return 0.0
    if Np == 0:
        return float("inf")
    if Ng == 0:
        return float("inf")

    D = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=-1)

    pred_to_ref = D.min(axis=1).mean()

    ref_to_pred = D.min(axis=0).mean()
    cd = ((pred_to_ref)+(ref_to_pred)) / 2
    return cd * 0.5 if halve else cd


def hungarian_iou_prec_rec(pred_xyz, ref_xyz, tol=0.1):
    P = np.asarray(pred_xyz, np.float64)
    G = np.asarray(ref_xyz,  np.float64)
    Np, Ng = len(P), len(G)
    from scipy.optimize import linear_sum_assignment
    if Np == 0 and Ng == 0:
        return 1.0, 1.0, 1.0
    if Np == 0 or Ng == 0:
        return 0.0, 0.0, 0.0

    D = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=-1)

    pred_idx, ref_idx = linear_sum_assignment(D)  # K=min(Np,Ng) pairs
    pair_dists = D[pred_idx, ref_idx]

    if np.isscalar(tol):
        tol_ref = np.full((Ng,), float(tol))
    else:
        tol_ref = np.asarray(tol, np.float64)  # shape (Ng,)
        assert tol_ref.shape == (Ng,)

    good_pair = pair_dists <= tol_ref[ref_idx]

    good_pred = np.zeros(Np, dtype=bool)
    good_ref  = np.zeros(Ng, dtype=bool)
    good_pred[pred_idx[good_pair]] = True
    good_ref[ref_idx[good_pair]]   = True

    good = int(good_pair.sum())

    precision = good / Np
    recall    = good / Ng

    precision_matched_only = good / len(pred_idx)  # denominator = #assigned preds
    recall_matched_only    = good / len(ref_idx)   # same K, so identical denom

    iou = (good_pred.sum() + good_ref.sum()) / (Np + Ng)

    return float(iou), float(precision), float(recall)

def all_metrics(pred_xyz: np.ndarray, ref_xyz: np.ndarray, tol: float = 0.1, cd_halve: bool = True):
    cd = cd_j2j(pred_xyz, ref_xyz, halve=cd_halve)
    iou, prec, rec = hungarian_iou_prec_rec(pred_xyz, ref_xyz, tol=tol)
    return {
        "CD_J2J": cd,
        "IoU": iou,
        "Prec": prec,
        "Rec": rec,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True, help="folder with *_genpts_discrete.ply and *_gtpts.ply")
    args = parser.parse_args()

    cd_all = 0
    iou_all = 0
    prec_all = 0
    rec_all = 0
    count = 0
    for gen_path in sorted(glob.glob(os.path.join(args.samples, "*_00_genpts_discrete.ply"))):
        pcd = o3d.io.read_point_cloud(gen_path)
        pred = np.unique(np.asarray(pcd.points, dtype=np.float32), axis=0) * 2
        pcd = o3d.io.read_point_cloud(gen_path.replace("_genpts_discrete.ply", "_gtpts.ply"))
        ref = np.unique(np.asarray(pcd.points, dtype=np.float32), axis=0) * 2

        metrics = all_metrics(pred, ref, tol=0.1, cd_halve=False)
        cd_all += metrics["CD_J2J"]
        iou_all += metrics["IoU"]
        prec_all += metrics["Prec"]
        rec_all += metrics["Rec"]
        count += 1

    print(f"shapes: {count}")
    print(f"CD-J2J {cd_all / count:.4f}  IoU {iou_all / count:.4f}  Prec {prec_all / count:.4f}  Rec {rec_all / count:.4f}")


if __name__ == "__main__":
    main()
