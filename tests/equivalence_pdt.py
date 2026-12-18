"""Equivalence check of pdt/ against the original research code (branch `pdt`).

The full model of the training script (PVCNN + DiT-3D + CFM-DDIM loss) is built on both
sides from the same seed, trained for a few iterations on the same synthetic batches, and
the losses compared; then the 5-step DDIM sampler and the 1-step sampler are compared for
fixed weights and noise. The original is run twice to show the run-to-run noise of the
PVCNN CUDA operators.

    python tests/equivalence_pdt.py --orig <checkout of branch pdt> [--steps 3]

Needs a CUDA compiler (the PVCNN operators are built on import). The dataset module, which
is not involved, is stubbed (the original branch deleted it in its last commit).
"""
import argparse
import importlib
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def run(side, orig_root, work, steps, tag):
    root = os.path.abspath(orig_root if side == "orig" else os.path.join(HERE, "..", "pdt"))
    stub = types.ModuleType("datasets")
    stub.__path__ = []
    sub = types.ModuleType("datasets.rignet_2048")
    sub.TriangleNodesWithFaces = None
    sys.modules["datasets"], sys.modules["datasets.rignet_2048"] = stub, sub
    import accelerate  # noqa: F401  (before the wandb stub: accelerate probes for wandb on import)
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    sys.path.insert(0, root)
    os.chdir(root)
    script = importlib.import_module("train_rignet_mean" if side == "orig" else "train")

    opt = types.SimpleNamespace(embed_dim=64, attention=True, dropout=0.1, model_type="DiT-tiny",
                                use_pretrained=False, npoints=2048, num_classes=55, pe_output=False,
                                time_dist="uniform")
    torch.manual_seed(0)
    np.random.seed(0)
    betas = script.get_betas("exp", 3e-7, 0.1, 1000)
    model = script.MyModel(opt, betas, "mse", "xstart", "fixedsmall").cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    gen = torch.Generator().manual_seed(1)
    B, N = 4, 2048
    losses = []
    model.train()
    for _ in range(steps):
        x = (torch.rand(B, 3, N, generator=gen) * 2 - 1).cuda()
        ref = (torch.rand(B, 3, N, generator=gen) * 2 - 1).cuda()
        noise = torch.randn(B, 3, N, generator=gen).cuda()
        y = torch.zeros(B, dtype=torch.long).cuda()
        loss = model.get_loss_iter(x, ref, noise, y).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    ref = (torch.rand(2, 3, N, generator=gen) * 2 - 1).cuda()
    y = torch.zeros(2, dtype=torch.long).cuda()
    out = {"losses": losses}
    with torch.no_grad():
        torch.manual_seed(5)
        res = model.diffusion.sample_ddim(model._denoise, shape=(2, 3, N), data_ref=ref, cond=None,
                                          device=ref.device, y=y, clip_denoised=False)
        out["ddim_5"] = (res[-1] if isinstance(res, list) else res).cpu()
        torch.manual_seed(5)
        out["one_step"] = model.diffusion.sample_ddim_mean(model._denoise, shape=(2, 3, N), data_ref=ref,
                                                           cond=None, device=ref.device, y=y,
                                                           clip_denoised=False).cpu()
    torch.save(out, os.path.join(work, f"{tag}.pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--side", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--work", default=None)
    args = parser.parse_args()
    if args.side:
        run(args.side, args.orig, args.work, args.steps, args.tag)
        return
    work = tempfile.mkdtemp(prefix="cfm_equiv_pdt_")
    for side, tag in (("orig", "orig"), ("orig", "orig_again"), ("clean", "clean")):
        cmd = [sys.executable, os.path.abspath(__file__), "--side", side, "--tag", tag, "--work", work,
               "--steps", str(args.steps), "--orig", os.path.abspath(args.orig)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0:
            print(res.stdout[-6000:])
            raise SystemExit(f"{tag} failed")
    a, a2, b = (torch.load(os.path.join(work, f"{t}.pt")) for t in ("orig", "orig_again", "clean"))
    print("== pdt CFM-DDIM")
    for name, r in (("original      ", a), ("original again", a2), ("clean         ", b)):
        print(f"   losses {name}:", " ".join(f"{v:.8f}" for v in r["losses"]))
    d = max(abs(x - y) for x, y in zip(a["losses"], b["losses"]))
    floor = max(abs(x - y) for x, y in zip(a["losses"], a2["losses"]))
    print(f"   max |loss difference| original vs clean = {d:.3e}   (original vs original again: {floor:.3e})")
    ok = d <= max(1e-5, 10 * floor) and len(a["losses"]) == args.steps == len(b["losses"])
    for key in ("ddim_5", "one_step"):
        d = (a[key] - b[key]).abs().max().item()
        floor = (a[key] - a2[key]).abs().max().item()
        print(f"   sampler {key:8s} max |difference| = {d:.3e}   (original vs original again: {floor:.3e}; "
              f"output std {a[key].std().item():.3f})")
        ok &= d <= max(1e-4, 10 * floor)
    print("EQUIVALENCE", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
