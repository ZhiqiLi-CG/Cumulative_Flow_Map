"""Training loop and few-step sampler for SDF generation from 64 surface points."""
import os

import torch

from model import noise_function

NUM_CONTEXT = 1024 * 48   # points at which the context function is represented
NUM_COND = 64             # conditioning surface points


def learning_rate(t, step):
    """Learning rate of optimizer step `step` + 1: linear warm-up, then multiplied by lr_gamma at each milestone."""
    lr = float(t["learning_rate"]) * min(1.0, (step + 1) / max(1, t.get("warmup_steps", 0)))
    return lr * t.get("lr_gamma", 1.0) ** sum(step >= m for m in t.get("lr_milestones", []))


def save_checkpoint(path, model, optimizer, ema, step):
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "ema_state_dict": ema.state_dict(), "epoch": step}, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(cfg, accelerator, model, ema, optimizer, loader, out, start_step=0):
    """Writes <out>/latest.pt (model, optimizer and EMA) every save_int steps, a copy epoch_<step>.pt every ckpt_int
    steps and at the end, and <out>/log.txt (step, learning rate, loss, mean squared residual, averaged over
    log_int steps)."""
    t = cfg["train"]
    device = accelerator.device
    acc_loss, acc_mse, n = 0.0, 0.0, 0
    step = start_step
    model.train()
    while step < t["max_steps"]:
        for batch in loader:
            query_points, query_values, context_points, context_values, surface, categories = [
                b.to(device, non_blocking=True) for b in batch]
            for g in optimizer.param_groups:
                g["lr"] = learning_rate(t, step)
            loss, mse = model(context_points, context_values, query_points, query_values, surface, categories,
                              t["flow_ratio"], num_steps=t["time_steps"])
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update_ema()
            optimizer.zero_grad()
            step += 1
            acc_loss, acc_mse, n = acc_loss + loss.item(), acc_mse + mse.item(), n + 1
            last = step == t["max_steps"]
            if accelerator.is_main_process:
                if step % t["log_int"] == 0:
                    with open(os.path.join(out, "log.txt"), "a") as f:
                        f.write(f"{step} {learning_rate(t, step - 1):.3e} {acc_loss / n:.6f} {acc_mse / n:.6f}\n")
                    acc_loss, acc_mse, n = 0.0, 0.0, 0
                if step % t["save_int"] == 0 or step % t["ckpt_int"] == 0 or last:
                    save_checkpoint(os.path.join(out, "latest.pt"), accelerator.unwrap_model(model), optimizer, ema, step)
                if step % t["ckpt_int"] == 0 or last:
                    save_checkpoint(os.path.join(out, f"epoch_{step}.pt"), accelerator.unwrap_model(model), optimizer, ema, step)
            if step % t["save_int"] == 0:
                accelerator.wait_for_everyone()
            if last:
                break
    accelerator.wait_for_everyone()


@torch.no_grad()
def sample(model, categories, point_cond, steps, noise_res=64):
    """Generate the SDF of each shape from noise; returns the latent set and the time embeddings to decode it with.

    The context function starts from a noise function at t = 0. steps = 1: one jump with the cumulative map from
    t = 0 to r = 1. steps > 1: Euler steps on the uniform grid t_i = i / steps with the x1 prediction (r = t),
    and the x1 prediction of the last step is the result."""
    B, device = point_cond.shape[0], point_cond.device
    context_points = torch.rand(B, NUM_CONTEXT, 3, device=device) * 2 - 1
    noise_grid = torch.randn(B, 1, noise_res, noise_res, noise_res, device=device)
    context_values = noise_function(noise_grid, context_points)
    cond = model.condition(categories)[:, None]
    if steps == 1:
        t_emb = model.map_noise(torch.zeros(B, device=device))[:, None]
        r_emb = model.map_noise(torch.ones(B, device=device))[:, None]
        return model.forward_features(context_points, context_values[:, :, None], t_emb, r_emb, cond, point_cond), t_emb, r_emb
    t_grid = torch.linspace(0.0, 1.0, steps + 1, device=device)
    for i in range(steps):
        t_emb = r_emb = model.map_noise(t_grid[i].expand(B))[:, None]
        x = model.forward_features(context_points, context_values[:, :, None], t_emb, r_emb, cond, point_cond)
        x1 = model.decode(context_points, x, t_emb, r_emb).squeeze(-1)
        context_values = context_values + (x1 - context_values) * (t_grid[i + 1] - t_grid[i]) / (1 - t_grid[i])
    return x, t_emb, r_emb


@torch.no_grad()
def decode_chunked(model, queries, x, t_emb, r_emb, chunk=2 ** 18):
    """model.decode over many query points (e.g. a 129^3 grid), `chunk` points at a time."""
    return torch.cat([model.decode(queries[:, i:i + chunk], x, t_emb, r_emb)
                      for i in range(0, queries.shape[1], chunk)], dim=1).squeeze(-1)
