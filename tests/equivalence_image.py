"""Equivalence check of image/ against the original research code.

For each of the three image methods (CFM-DDIM on DiT-B/2, JVP u-FM on DiT-B/2, x1-FM on
JiT-B/16) the original training loop and the one in this repository are run for a few
steps from the same weights, seed and data; the per-step losses must agree. Then the
samplers are run from the same weights and noise and their outputs compared.

    python tests/equivalence_image.py --orig-dit <checkout of branch DiT> \
        --orig-jit <checkout of branch JiT_new> [--steps 3]

Needs a CUDA device (the JiT rotary embedding is created on the GPU).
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
CASES = {
    #  name      (model key, image size, channels, T)
    "ddim_x1": ("DiT-B/2", 32, 4, 1000),
    "fm_u": ("DiT-B/2", 32, 4, 8),
    "fm_x1": ("JiT-B/16", 256, 3, 8),
}
BATCH = 8


class Recorder(torch.nn.Module):
    """Wraps the model so that every training loss is recorded at full precision."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.losses = []

    def forward(self, *args, **kwargs):
        loss, mse = self.inner(*args, **kwargs)
        self.losses.append(loss.item())
        return loss, mse


class FakeVAE:
    """Stands in for the VAE so that the image-writing samplers can be compared exactly."""
    device = torch.device("cuda")

    def decode(self, z):
        return types.SimpleNamespace(sample=z[:, :3])


def make_batches(n, c, s, steps):
    g = torch.Generator().manual_seed(1234)
    return [[torch.randn(BATCH, c, s, s, generator=g)] for _ in range(steps)]


def cycle(batches):
    while True:
        for b in batches:
            yield b


def perturb(model):
    """The networks start with a zero output layer; add seeded noise to every weight so
    that the model output and its derivatives are non-trivial."""
    g = torch.Generator().manual_seed(4321)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.02 * torch.randn(p.shape, generator=g))


def run(side, name, orig_root, work, steps):
    model_key, size, chan, T = CASES[name]
    out = {}
    os.chdir(work)                      # the original code writes scratch files to the cwd
    from accelerate import Accelerator
    accelerator = Accelerator()
    device = accelerator.device

    captured = []
    if side == "orig":
        sys.path.insert(0, orig_root)
        hp = types.ModuleType("hyperparameters")
        hp.accelerator = accelerator
        hp.loss_acc_step = 1
        sys.modules["hyperparameters"] = hp
        import model as M
        import generative as G
        if name == "ddim_x1":
            net = M.Uncond_DiT_models[model_key]()
        elif name == "fm_u":
            net = M.Uncond_DiT_U_Ori_models[model_key]()
        else:
            net = M.Uncond_JiT_FM_models[model_key]()
        EMA = M.EMA
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "image"))
        from cfm_image import models as M
        from cfm_image import trainers as G
        if name == "ddim_x1":
            net = M.Uncond_DiT_models[model_key]()
        elif name == "fm_u":
            net = M.Uncond_DiT_U_Ori_models[model_key]()
        else:
            net = M.Uncond_JiT_FM_models[model_key]()
        EMA = M.EMA

    init_path = os.path.join(work, f"{name}_init.pt")
    if side == "orig":
        perturb(net)
        torch.save(net.state_dict(), init_path)
    else:
        net.load_state_dict(torch.load(init_path))
    net = net.to(device)
    rec = Recorder(net).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=0)
    ema = EMA(net, decay=0.9999)
    vae = FakeVAE()

    kw = dict(img_size=size, T=T, device=device, flow_ratio=0.5, mean=True, decoder=vae,
              decoder_scale=1.0, channel=chan)
    if name == "ddim_x1":
        kw.update(beta_0=0.0001, beta_T=0.02, time_dist=['uniform', -0.4, 1.0])
    cls = {"ddim_x1": "DDIM_X1", "fm_u": "FM_U", "fm_x1": "FM_X1"}[name]
    if side == "orig":
        if name == "fm_x1":
            sys.path.insert(0, orig_root)
            from generative.fm_x1 import FM_X1 as Cls
        else:
            Cls = getattr(G, cls)
        wrapper = Cls(rec, ema, **kw)
    else:
        wrapper = getattr(G, cls)(accelerator, rec, ema, **kw)

    # ---- training: `steps` optimizer steps through the real training loop
    loader = cycle(make_batches(BATCH, chan, size, steps))
    torch.manual_seed(0)
    np.random.seed(0)
    if side == "orig":
        wrapper.train(loader, optimizer, epochs=steps, save_int=10**9, sample_int=10**9, save_path=work)
    else:
        wrapper.train(loader, optimizer, max_steps=steps, save_int=10**9, sample_int=10**9, save_path=work)
    out["losses"] = rec.losses

    # ---- samplers from the trained weights and fixed noise
    wrapper.model = net
    g = torch.Generator().manual_seed(99)
    x0 = torch.randn(4, chan, size, size, generator=g).to(device)
    if name == "ddim_x1":
        out["one_step"] = wrapper.sample_ddim_mean(T, net, 4, x0)[1][-1]
        out["multi_step"] = wrapper.sample_ddim(range(0, T, 125), net, 4, x0)[1][-1]
        for n_step, fn, tp in ((1, "generate_ddim_images", [999, 0]), (2, "generate_ddim_images2", [999, 500, 0]),
                               (4, "generate_ddim_images4", [999, 800, 650, 500, 0])):
            torch.manual_seed(7)
            if side == "orig":
                import generative.ddim_x1 as mod
                captured.clear()
                mod.save_image = lambda img, path: captured.append(img.clone())
                getattr(wrapper, fn)(save_dir=os.path.join(work, "gen"), total_images=4, batch_size=4,
                                     image_size=size, T=T, channel=chan)
                out[f"few_step_{n_step}"] = torch.stack(captured)
            else:
                xt = torch.randn((4, chan, size, size), device=device)
                x = wrapper.sample_few_step(net, xt, tp)
                out[f"few_step_{n_step}"] = ((x[:, :3] + 1.0) / 2.0).clamp(0, 1).cpu()
    else:
        out["one_step"] = wrapper.sample_fm_mean(net, 4, x0)
        out["multi_step"] = wrapper.sample_fm(net, 4, x0)
        if name == "fm_u":
            torch.manual_seed(7)
            if side == "orig":
                import generative.fm_u as mod
                mod.save_image = lambda img, path: captured.append(img.clone())
                wrapper.generate_ddim_images(save_dir=os.path.join(work, "gen"), total_images=4, batch_size=4,
                                             image_size=size, T=T, channel=chan)
                out["few_step_1"] = torch.stack(captured)
            else:
                xt = torch.randn((4, chan, size, size), device=device)
                x = wrapper.sample_few_step(net, xt, [0.0, 1.0])
                out["few_step_1"] = ((x[:, :3] + 1.0) / 2.0).clamp(0, 1).cpu()
    torch.save(out, os.path.join(work, f"{name}_{side}.pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig-dit")
    parser.add_argument("--orig-jit")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--side", default=None)
    parser.add_argument("--case", default=None)
    parser.add_argument("--work", default=None)
    args = parser.parse_args()

    if args.side:
        root = args.orig_jit if args.case == "fm_x1" else args.orig_dit
        run(args.side, args.case, root, args.work, args.steps)
        return

    work = tempfile.mkdtemp(prefix="cfm_equiv_image_")
    ok = True
    for name in CASES:
        for side in ("orig", "clean"):
            cmd = [sys.executable, os.path.abspath(__file__), "--side", side, "--case", name, "--work", work,
                   "--steps", str(args.steps), "--orig-dit", os.path.abspath(args.orig_dit),
                   "--orig-jit", os.path.abspath(args.orig_jit)]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if res.returncode != 0:
                print(res.stdout[-4000:])
                raise SystemExit(f"{name}/{side} failed")
        a = torch.load(os.path.join(work, f"{name}_orig.pt"))
        b = torch.load(os.path.join(work, f"{name}_clean.pt"))
        print(f"== {name}")
        print("   losses original :", " ".join(f"{v:.8f}" for v in a["losses"]))
        print("   losses clean    :", " ".join(f"{v:.8f}" for v in b["losses"]))
        d = max(abs(x - y) for x, y in zip(a["losses"], b["losses"]))
        print(f"   max |loss difference| = {d:.3e}")
        ok &= d < 1e-5 and len(a["losses"]) == args.steps == len(b["losses"])
        for k in sorted(a):
            if k == "losses":
                continue
            d = (a[k].float().cpu() - b[k].float().cpu()).abs().max().item()
            print(f"   sampler {k:12s} max |difference| = {d:.3e}   (output std {a[k].float().std().item():.3f})")
            ok &= d < 1e-4
    print("EQUIVALENCE", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
