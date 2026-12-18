import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

from cfm_sdf import EMA, NetworkCondition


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


def build_accelerator(cfg):
    kwargs = dict(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    if cfg.get("mixed_precision", "no") != "no":
        kwargs["mixed_precision"] = cfg["mixed_precision"]
    return Accelerator(**kwargs)


def build_model(cfg):
    m = cfg["model"]
    return NetworkCondition(depth=m["depth"], dim=m["dim"], all_catogary_num=m["num_categories"])


def load_ema_state(ema, checkpoint):
    """Load EMA weights; strips the 'module.' prefix left by multi-GPU training."""
    state = {k.replace("model.module.", "model."): v for k, v in checkpoint["ema_state_dict"].items()}
    ema.load_state_dict(state, strict=False)


def load_for_inference(cfg, ckpt_path, accelerator, use_ema):
    """Returns the network to sample with (EMA weights copied in when use_ema)."""
    model = build_model(cfg)
    checkpoint = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(accelerator.device)
    if use_ema:
        ema = EMA(model, decay=cfg["ema_decay"])
        load_ema_state(ema, checkpoint)
        ema.copy_to_model()
    return model
