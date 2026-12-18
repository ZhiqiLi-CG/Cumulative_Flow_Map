"""Train an image model of the paper (Sec. 5.1, Sec. 6 parameter study, Supplement B.1).

    python train.py --config configs/celebahq_latent_dit_cfm_ddim.yaml --data <latents.pt> --out <run_dir>

`--data` is the latent tensor made by prepare_latents.py (latent configs) or an image
folder readable by torchvision ImageFolder (pixel-space configs). A run
resumes from <run_dir>/latest.pt.
"""
import argparse
import os

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from cfm_image.models import (EMA, Uncond_DiT_models, Uncond_DiT_U_Ori_models, Uncond_JiT_FM_models,
                              Uncond_JiT_DFM_models)
from cfm_image.trainers import DDIM_X1, DFM_X1, FM_U, FM_X1
from cfm_image.utils import load_state_dict_compatible


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        value = yaml.safe_load(value)
        if isinstance(value, str):
            try:
                value = float(value)        # YAML reads `1e-5` as a string
            except ValueError:
                pass
        node[parts[-1]] = value
    return cfg


def build_model(cfg):
    method, name = cfg["method"], cfg["model"]
    if method == "ddim_x1":
        return Uncond_DiT_models[name]()
    if method == "fm_u":
        return Uncond_DiT_U_Ori_models[name]()
    if method == "fm_x1":
        return Uncond_JiT_FM_models[name]()
    if method == "fm_x1_discrete":
        return Uncond_JiT_DFM_models[name]()
    raise ValueError(method)


def build_dataloader(cfg, data_path):
    d = cfg["data"]
    if d["type"] == "latent":
        latents = torch.load(data_path)
        dataset = TensorDataset(latents)
        return DataLoader(dataset, batch_size=d["batch_size"], shuffle=True, drop_last=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: 2 * x - 1),
    ])
    dataset = datasets.ImageFolder(root=data_path, transform=transform)
    return DataLoader(dataset, batch_size=d["batch_size"], num_workers=4, shuffle=True, drop_last=True)


def build_trainer(cfg, accelerator, model, ema, vae):
    d, g, t = cfg["data"], cfg["generative"], cfg["train"]
    common = dict(img_size=d["n_x"], T=g["T"], device=accelerator.device, flow_ratio=t["flow_ratio"],
                  mean=t["mean"], decoder=vae, decoder_scale=d.get("vae_latent_scale"), channel=d["channel"])
    if cfg["method"] == "ddim_x1":
        return DDIM_X1(accelerator, model, ema, beta_0=g["beta_0"], beta_T=g["beta_T"],
                       time_dist=t["time_dist"], adaptive_s=t.get("adaptive_s", 0.01), **common)
    if cfg["method"] == "fm_u":
        return FM_U(accelerator, model, ema, **common)
    if cfg["method"] == "fm_x1_discrete":
        return DFM_X1(accelerator, model, ema, **common)
    return FM_X1(accelerator, model, ema, **common)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="latents .pt file or image folder")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--vae", default=None, help="VAE name or local dir (default: the config's)")
    parser.add_argument("--init-from", default=None,
                        help="checkpoint to initialise the weights from (self-distillation)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. train.learning_rate=3e-5")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    d, g, t = cfg["data"], cfg["generative"], cfg["train"]

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    if t.get("mixed_precision", False):
        accelerator = Accelerator(gradient_accumulation_steps=1, mixed_precision='fp16', kwargs_handlers=[ddp_kwargs])
    else:
        accelerator = Accelerator(gradient_accumulation_steps=1, kwargs_handlers=[ddp_kwargs])

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    torch.manual_seed(42)
    fix_x0 = torch.randn((g["validation_batch_size"], d["channel"], d["n_x"], d["n_x"]))
    set_seed(t.get("seed", 42), device_specific=True)
    model = build_model(cfg)

    optimizer = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": t["learning_rate"], "initial_lr": t["learning_rate"]}],
        betas=(t["adam_beta1"], t["adam_beta2"]),
        weight_decay=t["weight_decay"],
    )

    latest = os.path.join(args.out, "latest.pt")
    resume = os.path.exists(latest)
    checkpoint = None
    if resume:
        checkpoint = torch.load(latest, weights_only=False, map_location='cpu')
        load_state_dict_compatible(model, checkpoint['model_state_dict'])
    elif args.init_from:
        init = torch.load(args.init_from, weights_only=False, map_location='cpu')
        load_state_dict_compatible(model, init['model_state_dict'])

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)

    dataloader = build_dataloader(cfg, args.data)
    vae = None
    if d["type"] == "latent":
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(args.vae or d["vae"])
        vae, model, optimizer, scheduler, dataloader = accelerator.prepare(vae, model, optimizer, scheduler, dataloader)
    else:
        model, optimizer, scheduler, dataloader = accelerator.prepare(model, optimizer, scheduler, dataloader)

    start_step = 0
    if resume:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        for param_group in optimizer.param_groups:
            param_group['lr'] = t["learning_rate"]
            param_group['initial_lr'] = t["learning_rate"]
            param_group['weight_decay'] = t["weight_decay"]
            param_group['betas'] = (t["adam_beta1"], t["adam_beta2"])
        start_step = checkpoint['epoch']

    ema = EMA(model, decay=0.9999)
    if resume:
        ema.load_state_dict(checkpoint['ema_state_dict'])

    def cycle(iterable):
        while True:
            for i in iterable:
                yield i
    dataloader = cycle(dataloader)

    trainer = build_trainer(cfg, accelerator, model, ema, vae)
    trainer.fix_x0 = fix_x0.to(accelerator.device)
    trainer.train(dataloader, optimizer, max_steps=t["max_steps"], scheduler=scheduler,
                  save_int=t["save_int"], sample_int=t["sample_int"], save_path=args.out,
                  validation_batch_size=g["validation_batch_size"], start_step=start_step,
                  multi_step_validation=t.get("multi_step_validation", True),
                  latest_int=t.get("latest_int", 5000))
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
