"""Equivalence check of sdf/ against the original research code (UnifiedMeanFlow, branch `3D_real`, folder 3D).

For the same seed, initial weights and synthetic batches, the original training loop
(`MeanflowFunctionalCondition.train`) and the one in this repository are run for a few
iterations and the losses compared; then the 1-step and multi-step samplers and the
boundary / Eikonal evaluation are compared for fixed weights and seed.

    python tests/equivalence_sdf.py --orig <checkout of 3D_real>/3D [--steps 3]

The original modules import visualisation packages (vtk, taichi, pyvista) and a
`hyperparameters` module that opens the dataset; these are replaced by stubs, the model,
loss, training loop and samplers are the original files.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DIM, DEPTH, B = 128, 4, 2


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def synthetic_batch(gen, n_surface):
    """Spheres of random radius: (query pts, query sdf, context pts, context sdf, surface pts, category)."""
    radius = 0.3 + 0.4 * torch.rand(B, 1, generator=gen)
    query = torch.rand(B, 2048, 3, generator=gen) * 2 - 1
    context = torch.rand(B, 1024 * 48, 3, generator=gen) * 2 - 1
    surface = torch.nn.functional.normalize(torch.randn(B, n_surface, 3, generator=gen), dim=-1) * radius[:, :, None]
    categories = torch.randint(0, 55, (B,), generator=gen)
    return (query, query.norm(dim=-1) - radius, context, context.norm(dim=-1) - radius, surface, categories)


def run(side, orig_root, work, steps):
    from accelerate import Accelerator
    accelerator = Accelerator(mixed_precision="fp16")
    if side == "orig":
        loss_mod = load("orig_loss", os.path.join(orig_root, "utils", "loss.py"))
        noop = lambda *a, **k: None
        sys.modules["utils"] = types.SimpleNamespace(
            stopgrad=loss_mod.stopgrad, adaptive_l2_loss=loss_mod.adaptive_l2_loss, plot_loss_curve=noop,
            remove_everything_in=noop, write_to_vtk=noop, write_vtks_w_only=noop, convert_grid2mesh=noop,
            write_vtk=noop)
        sys.modules["hyperparameters"] = types.SimpleNamespace(
            accelerator=accelerator, loss_acc_step=1, all_category=[0, 1])
        for name in ("torchdiffeq", "torchgeometry"):
            sys.modules.setdefault(name, types.SimpleNamespace(odeint=None))
        NetworkCondition = load("orig_model", os.path.join(orig_root, "models", "models_ae_cond.py")).NetworkCondition
        EMA = load("orig_ema", os.path.join(orig_root, "models", "ema.py")).EMA
        Wrapper = load("orig_trainer", os.path.join(orig_root, "generative_model", "meanflow_cond.py")).MeanflowFunctionalCondition
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "sdf"))
        from cfm_sdf import EMA, CFMFunctional, NetworkCondition
    os.chdir(work)

    torch.manual_seed(0)
    model = NetworkCondition(depth=DEPTH, dim=DIM, all_catogary_num=55)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():       # zero-initialised modulation layers would hide the time dependence
        for p in model.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=gen))
    optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": 1e-3, "initial_lr": 1e-3}],
                                  betas=(0.9, 0.999), weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: 1.0)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    ema = EMA(model, decay=0.9999)

    losses = []
    model.register_forward_hook(lambda m, i, o: losses.append((o[0].item(), o[1].item())))
    data_gen = torch.Generator().manual_seed(2)
    batches = iter([synthetic_batch(data_gen, 8192) for _ in range(steps)])

    torch.manual_seed(3)
    np.random.seed(3)
    save_path = os.path.join(work, side)
    os.makedirs(save_path, exist_ok=True)
    if side == "orig":
        wrapper = Wrapper(model, ema, device=accelerator.device, flow_ratio=0.25)
        wrapper.train(batches, optimizer, epochs=steps, scheduler=scheduler, test_loader=None,
                      save_int=1000, output_obj_int=5000, save_path=save_path, fix_val=None)
    else:
        wrapper = CFMFunctional(accelerator, model, ema, device=accelerator.device, flow_ratio=0.25)
        wrapper.train(batches, optimizer, max_steps=steps, scheduler=scheduler, save_int=1000, save_path=save_path)
    out = {"losses": losses}

    net = accelerator.unwrap_model(model)
    val = tuple(v.to(accelerator.device) for v in synthetic_batch(torch.Generator().manual_seed(4), 3000))
    query = (torch.rand(B, 4096, 3, generator=torch.Generator().manual_seed(5)) * 2 - 1).to(accelerator.device)
    for n in (1, 4):
        torch.manual_seed(10 + n)
        res = wrapper.sample(val, net, query, n_steps=n)
        out[f"sample_{n}"] = (res[0] if isinstance(res, tuple) else res).float().cpu()
        torch.manual_seed(20 + n)
        out[f"eval_{n}"] = torch.tensor(wrapper.eval(val, net, n_steps=n), dtype=torch.float64)
    torch.save(out, os.path.join(work, f"{side}.pt"))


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

    work = tempfile.mkdtemp(prefix="cfm_equiv_sdf_")
    for side in ("orig", "clean"):
        cmd = [sys.executable, os.path.abspath(__file__), "--side", side, "--work", work,
               "--steps", str(args.steps), "--orig", os.path.abspath(args.orig)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0:
            print(res.stdout[-4000:])
            raise SystemExit(f"{side} failed")
    a, b = torch.load(os.path.join(work, "orig.pt")), torch.load(os.path.join(work, "clean.pt"))
    print("== sdf x1-FM cumulative flow map")
    print("   losses original (adaptive, mse):", " ".join(f"{v[0]:.8f}/{v[1]:.8f}" for v in a["losses"]))
    print("   losses clean    (adaptive, mse):", " ".join(f"{v[0]:.8f}/{v[1]:.8f}" for v in b["losses"]))
    d = max(abs(x - y) for u, v in zip(a["losses"], b["losses"]) for x, y in zip(u, v))
    print(f"   max |loss difference| = {d:.3e}")
    ok = d < 1e-5 and len(a["losses"]) == args.steps == len(b["losses"])
    for n in (1, 4):
        d = (a[f"sample_{n}"] - b[f"sample_{n}"]).abs().max().item()
        print(f"   sampler {n}-step max |difference| = {d:.3e}   (output std {a[f'sample_{n}'].std().item():.3f})")
        ok &= d < 1e-4
        e = (a[f"eval_{n}"] - b[f"eval_{n}"]).abs().max().item()
        print(f"   eval {n}-step (boundary sum, count, eikonal sum): original {a[f'eval_{n}'].tolist()} "
              f"clean {b[f'eval_{n}'].tolist()}")
        ok &= e < 1e-3 * max(1.0, a[f"eval_{n}"].abs().max().item())
    print("EQUIVALENCE", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
