import torch


def ddim_rescale(x):
    """Rescale a tensor to 0-1."""
    return (x - x.min()) / (x.max() - x.min())


def load_state_dict_compatible(model, old_state, rename_map=None):
    """Load a state dict (strict); `rename_map` {src_layer: dst_layer} initialises dst_layer
    from src_layer of the checkpoint when the checkpoint has no dst_layer (e.g. the
    r-embedder from the t-embedder of a multi-step model)."""
    new_state = model.state_dict()
    updated_state = dict(old_state)

    if rename_map is not None:
        for old_name, new_name in rename_map.items():
            new_w = new_name + ".weight"
            new_b = new_name + ".bias"
            if new_w in old_state and new_b in old_state:
                continue
            old_w = old_name + ".weight"
            old_b = old_name + ".bias"
            if old_w in old_state and new_w in new_state:
                updated_state[new_w] = old_state[old_w].clone()
            if old_b in old_state and new_b in new_state:
                updated_state[new_b] = old_state[old_b].clone()
    model.load_state_dict(updated_state, strict=True)


def decode_latents_general(vae, latents, return_type="tensor"):
    """Decode VAE latents to images in [0, 1]; works for a plain or a DDP-wrapped VAE."""
    if hasattr(vae, "module") and hasattr(vae.module, "decode"):
        decode_fn = vae.module.decode
    elif hasattr(vae, "decode"):
        decode_fn = vae.decode
    else:
        raise AttributeError("VAE has no decode() method, neither on itself nor on .module")

    latents = latents.to(vae.device)
    with torch.no_grad():
        decoded = decode_fn(latents).sample   # [-1,1]

    decoded = (decoded + 1.0) / 2.0
    decoded = decoded.clamp(0, 1)
    if return_type == "tensor":
        return decoded
    raise ValueError("return_type must be 'tensor'")
