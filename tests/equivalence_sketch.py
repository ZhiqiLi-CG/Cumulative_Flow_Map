"""Equivalence check of sketch/ against the original research code (branch `sketch`, folder one_step_sketch).

The cumulative-flow-map loss (`OneStepSketch.forward`) is evaluated through a few optimiser
steps with the (t, r) sampling and noising of the trainer class, from the same seed and
weights, on both code bases; then the multi-step DDIM and the one-step samplers are compared.

    python tests/equivalence_sketch.py --orig <checkout of branch sketch>/one_step_sketch [--steps 3]

The differentiable rasteriser (pydiffvg) and the LPIPS network only enter through the
auxiliary perceptual term; both sides get the same stand-ins for them (a fixed linear
"renderer" and a squared distance), and the CLIP / svg packages, which are not used by the
loss, are stubbed. The committed original train loop is toggled to the SwiftSketch baseline
(the CFM lines are commented out), so the loop is driven from this file on both sides.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def fake_render(points, width, height, return_svg_content=False):
    bs = points.shape[0]
    return points.reshape(bs, -1)[:, :192].reshape(bs, 8, 8, 3), None


def run(side, orig_root, work, steps):
    root = orig_root if side == "orig" else os.path.join(HERE, "..", "sketch")
    root = os.path.abspath(root)
    for name in ("pydiffvg", "svgpathtools", "clip", "CLIP_", "CLIP_.clip"):
        sys.modules[name] = types.SimpleNamespace(CubicBezier=None, svg2paths2=None, clip=None)
    sys.path.insert(0, root)
    os.chdir(root)
    import model as model_mod
    import train as train_mod
    model_mod.rander_image_from_points = fake_render

    # as in the training script: forward-mode AD needs the math attention kernel
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    import numpy as np
    np.random.seed(0)
    net = model_mod.OneStepSketch(latent_dim=128, num_layers=2, num_heads=4, cond_mode="image",
                                  arch="trans_dec", normalize_model_output=1).to(device)
    ema = model_mod.EMA(net, decay=0.9999)
    lpips = lambda a, b, mode="train": ((a - b) ** 2).mean(dim=(1, 2, 3))
    diffusion = types.SimpleNamespace(num_timesteps=50, loss_func=types.SimpleNamespace(loss_mapper={"LPIPS": lpips}))
    args = types.SimpleNamespace(scaling_factor=2.0, canvas_width=224, canvas_height=224)
    bs, nstrokes = 8, 32
    fix_x0 = torch.randn(bs, nstrokes, 4, 2, device=device)
    wrapper = train_mod.DDIM_X1(net, ema, nstrokes, fix_x0, 50, device=device, diffusion=diffusion)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)

    losses = []
    gen = torch.Generator().manual_seed(1)
    net.train()
    for _ in range(steps):
        target = (torch.rand(bs, nstrokes, 4, 2, generator=gen) * 2 - 1).to(device)
        target_img = torch.rand(bs, 3, 8, 8, generator=gen).to(device)
        feats = torch.randn(bs, 1024, 14, 14, generator=gen).to(device)
        t, r = wrapper.sample_t_r(bs, wrapper.T, device)
        noise, xt = wrapper.simulate(t, target, wrapper.alpha_bar, device)
        loss, mse = net(xt, t, r, feats, False, target, target_img, diffusion, args, wrapper.alpha_bar, wrapper.beta)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append((loss.item(), mse.item()))

    sample_batch = (None, None, [f for f in torch.randn(bs, 1024, 14, 14, generator=gen)])
    _, preds = wrapper.sample_ddim(range(0, 50, 5), net, fix_x0, sample_batch)
    _, preds_one = wrapper.sample_ddim_mean(50, net, bs, fix_x0, sample_batch)
    torch.save({"losses": losses, "ddim": preds[-1], "one_step": preds_one[-1]}, os.path.join(work, f"{side}.pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--side", default=None)
    parser.add_argument("--work", default=None)
    args = parser.parse_args()
    if args.side:
        run(args.side, args.orig, args.work, args.steps)
        return
    work = tempfile.mkdtemp(prefix="cfm_equiv_sketch_")
    for side in ("orig", "clean"):
        cmd = [sys.executable, os.path.abspath(__file__), "--side", side, "--work", work,
               "--steps", str(args.steps), "--orig", os.path.abspath(args.orig)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0:
            print(res.stdout[-4000:])
            raise SystemExit(f"{side} failed")
    a, b = torch.load(os.path.join(work, "orig.pt")), torch.load(os.path.join(work, "clean.pt"))
    print("== sketch CFM-DDIM")
    print("   losses original (total, mse):", " ".join(f"{v[0]:.8f}/{v[1]:.8f}" for v in a["losses"]))
    print("   losses clean    (total, mse):", " ".join(f"{v[0]:.8f}/{v[1]:.8f}" for v in b["losses"]))
    d = max(abs(x - y) for u, v in zip(a["losses"], b["losses"]) for x, y in zip(u, v))
    print(f"   max |loss difference| = {d:.3e}")
    ok = d < 1e-5 and len(a["losses"]) == args.steps == len(b["losses"])
    for key in ("ddim", "one_step"):
        d = (a[key] - b[key]).abs().max().item()
        print(f"   sampler {key:9s} max |difference| = {d:.3e}   (output std {a[key].std().item():.3f})")
        ok &= d < 1e-4
    print("EQUIVALENCE", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
