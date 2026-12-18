"""Equivalence check of geodist/ against the original research code (branch `geodist`).

Both the baseline EDM model and the CFM-EDM (discrete loss) model are trained for a few
iterations with the original `train_one_epoch` / loss and with the ones in this repository,
from the same seed on the same mesh; the losses must agree. For the baseline the Heun
sampler output for fixed weights and noise is compared as well (the original repository has
no sampler for the CFM-EDM network).

    python tests/equivalence_geodist.py --orig <checkout of branch geodist> [--steps 3]

The original code draws the data indices and the (t, r) pairs from
`np.random.default_rng()` (operating-system entropy), and trimesh samples the surface from
an unseeded generator; for this check both sides get seeded replacements.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


class Recorder:
    def __init__(self, criterion):
        self.criterion = criterion
        self.losses = []

    def __call__(self, *args, **kwargs):
        loss = self.criterion(*args, **kwargs)
        self.losses.append(loss.item())
        return loss


def run(side, variant, orig_root, work, steps):
    import trimesh
    counter = [0]

    def seeded_rng(*a, **k):
        counter[0] += 1
        return np.random.Generator(np.random.PCG64(1000 + counter[0]))
    np.random.default_rng = seeded_rng

    mesh_path = os.path.join(work, "mesh.obj")
    if not os.path.exists(mesh_path):
        trimesh.creation.torus(major_radius=1.0, minor_radius=0.4).export(mesh_path)

    if side == "orig":
        sys.path.insert(0, orig_root)
        os.chdir(orig_root)
        if variant == "edm":
            import models as M
            from engine import train_one_epoch
        else:
            import models_discrete as M
            from engine_discrete import train_one_epoch
        kwargs = {}
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "geodist"))
        if variant == "edm":
            import models as M
        else:
            import models_cfm_edm as M
        from engine import train_one_epoch
        kwargs = {"renorm": (M.MPConv, M.normalize) if variant == "cfm_edm" else None}
    from util.misc import NativeScalerWithGradNormCount as NativeScaler

    torch.manual_seed(0)
    np.random.seed(0)
    counter[0] = 0
    trimesh.util._RANDOM_DEFAULT = np.random.Generator(np.random.PCG64(7))   # surface sampling
    device = torch.device("cuda")
    model = M.EDMPrecond(channels=3, depth=6).to(device)
    with torch.no_grad():       # the scalar gains start at zero (zero network output); open them
        for p in model.parameters():
            if p.ndim == 0:
                p.fill_(0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = Recorder(M.EDMLoss(dist="Gaussian"))
    args = types.SimpleNamespace(accum_iter=1, lr=1e-3, min_lr=5e-7, warmup_epochs=0, epochs=10)
    loader = {"obj_file": mesh_path, "batch_size": 4096, "epoch_size": steps, "texture_path": None,
              "noise_mesh": None}
    # epoch 1, so that the cosine schedule gives a non-zero learning rate
    train_one_epoch(model, loader, optimizer, criterion, device, 1, NativeScaler(), None,
                    log_writer=None, args=args, **kwargs)
    out = {"losses": criterion.losses}

    if variant == "edm":
        model.eval()
        g = torch.Generator().manual_seed(5)
        noise = torch.randn(2048, 3, generator=g).to(device)
        sample, _ = model.sample(batch_seeds=noise, num_steps=6)
        out["sample"] = sample.cpu()
    else:
        # how often the finite-difference term of the committed loss is active
        loss = M.EDMLoss(dist="Gaussian")
        t, r = loss.sample_t_r(100000, loss.T, device)
        s = t + 1.0 / loss.T
        sigma_r = (r * loss.P_std + loss.P_mean).exp()
        sigma_s = (s * loss.P_std + loss.P_mean).exp()
        out["active_fraction"] = (sigma_r > sigma_s).float().mean().item()
    torch.save(out, os.path.join(work, f"{variant}_{side}.pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--side", default=None)
    parser.add_argument("--case", default=None)
    parser.add_argument("--work", default=None)
    args = parser.parse_args()
    if args.side:
        run(args.side, args.case, args.orig, args.work, args.steps)
        return

    work = tempfile.mkdtemp(prefix="cfm_equiv_geodist_")
    ok = True
    for variant in ("edm", "cfm_edm"):
        for side in ("orig", "clean"):
            cmd = [sys.executable, os.path.abspath(__file__), "--side", side, "--case", variant, "--work", work,
                   "--steps", str(args.steps), "--orig", os.path.abspath(args.orig)]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if res.returncode != 0:
                print(res.stdout[-4000:])
                raise SystemExit(f"{variant}/{side} failed")
        a = torch.load(os.path.join(work, f"{variant}_orig.pt"))
        b = torch.load(os.path.join(work, f"{variant}_clean.pt"))
        print(f"== geodist {variant}")
        print("   losses original :", " ".join(f"{v:.8f}" for v in a["losses"]))
        print("   losses clean    :", " ".join(f"{v:.8f}" for v in b["losses"]))
        d = max(abs(x - y) for x, y in zip(a["losses"], b["losses"]))
        print(f"   max |loss difference| = {d:.3e}")
        ok &= d < 1e-5 and len(a["losses"]) == args.steps == len(b["losses"])
        if "sample" in a:
            d = (a["sample"] - b["sample"]).abs().max().item()
            print(f"   sampler (Heun, 6 steps) max |difference| = {d:.3e}   (output std {a['sample'].std().item():.3f})")
            ok &= d < 1e-4
        if "active_fraction" in a:
            print(f"   fraction of (t, r) samples with sigma_r > sigma_s (finite-difference term active): "
                  f"original {a['active_fraction']:.4f}, clean {b['active_fraction']:.4f}")
    print("EQUIVALENCE", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
