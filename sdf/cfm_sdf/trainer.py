"""Training loop and samplers for the x1-prediction FM cumulative flow map on SDF functions.

The training loss lives in NetworkCondition.forward (model.py). At inference the context
function (SDF values at 49152 random points) starts from noise and is transported to data;
`n_steps == 1` uses one cumulative jump (t=0, r=1), `n_steps > 1` uses n uniform steps.
"""
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

N_CONTEXT = 1024 * 48
N_COND = 64


class CFMFunctional:
    def __init__(self, accelerator, model, ema, device='cpu', flow_ratio=1.0):
        self.accelerator = accelerator
        self.model = model
        self.ema = ema
        self.device = device
        self.flow_ratio = flow_ratio
        self.M = 2048

    @torch.no_grad()
    def init(self, x_i, grid, queries, blocks=1):
        return F.grid_sample(grid, queries[:, :, None, None], align_corners=False).squeeze(-1).squeeze(-1).squeeze(1)

    def train(self, train_loader, optimizer, max_steps, scheduler=None, save_int=1000, latest_int=500,
              save_path=None, start_step=0):
        accelerator = self.accelerator
        model = self.model
        device = self.device
        log_path = os.path.join(save_path, "training_log.txt")
        with tqdm(range(start_step, max_steps), dynamic_ncols=True, disable=not accelerator.is_main_process) as pbar:
            pbar.set_description("Training")
            for step in pbar:
                ii = step + 1
                batch = next(train_loader)
                model.train()
                query_points, query_values, context_points, context_values, surface, categories = batch
                query_points = query_points.to(device, non_blocking=True)
                query_values = query_values.to(device, non_blocking=True)
                context_points = context_points.to(device, non_blocking=True)
                context_values = context_values.to(device, non_blocking=True)
                surface = surface.to(device, non_blocking=True)
                categories = categories.to(device, non_blocking=True)
                loss, mse_loss = model(
                    context_points, context_values, query_points, query_values, surface, categories, step, self.flow_ratio
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    self.ema.update_ema()
                    optimizer.zero_grad()
                    if scheduler: scheduler.step()
                if accelerator.is_main_process:
                    with open(log_path, "a") as f:
                        f.write(f"{step} {optimizer.param_groups[0]['lr']} {loss.item():.6f} {mse_loss.item():.6f}\n")
                    if ii % latest_int == 0 or ii % save_int == 0 or ii == max_steps:
                        save_dict = {
                            'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                            'epoch': ii,
                            'ema_state_dict': self.ema.state_dict(),
                        }
                        tmp = os.path.join(save_path, 'latest.pt.tmp')
                        torch.save(save_dict, tmp)
                        os.replace(tmp, os.path.join(save_path, 'latest.pt'))
                        if ii % save_int == 0 or ii == max_steps:
                            torch.save(save_dict, os.path.join(save_path, f'epoch_{ii}.pt'))
                accelerator.wait_for_everyone()

    def _transport(self, model, categories, cond_point, n_steps):
        """Run the sampler on the context function; return the latent and time embeddings to decode with."""
        device = cond_point.device
        B = cond_point.shape[0]
        if n_steps == 1:
            zeros = torch.zeros(B, device=device)
            ones = torch.ones(B, device=device)
            context_points = torch.rand(B, N_CONTEXT, 3, device=device) * 2 - 1
            x_i = torch.rand(B, self.M, 3, device=device) * 2 - 1
            s_i = torch.randn(B, 1, 64, 64, 64, device=device)
            context_sdf = self.init(x_i, s_i, context_points, blocks=2048)
            t_embeddings = model.map_noise(zeros)[:, None]
            r_embeddings = model.map_noise(ones)[:, None]
            cond = model.condition(categories)[:, None]
            x = model.forward_features(context_points, context_sdf[:, :, None],
                                       t_embeddings, r_embeddings, cond, cond_point)
        else:
            t_steps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
            context_points = torch.rand(B, N_CONTEXT, 3, device=device) * 2 - 1
            x_i = torch.rand(B, self.M, 3, device=device) * 2 - 1
            s_i = torch.randn(B, 1, 64, 64, 64, device=device)
            context_sdf = self.init(x_i, s_i, context_points, blocks=2048)
            for i in range(n_steps):
                t_embeddings = model.map_noise(t_steps[i].expand(B))[:, None]
                r_embeddings = model.map_noise(t_steps[i].expand(B))[:, None]
                cond = model.condition(categories)[:, None]
                x = model.forward_features(context_points, context_sdf[:, :, None],
                                           t_embeddings, r_embeddings, cond, cond_point)
                context_d = model.decode(context_points, x, t_embeddings, r_embeddings).squeeze(-1)
                context_sdf = context_sdf + (context_d - context_sdf) * (t_steps[i + 1] - t_steps[i]) / (1 - t_steps[i])
        return x, t_embeddings, r_embeddings

    @torch.no_grad()
    def sample(self, val_batch, model, query_points, n_steps=64):
        """SDF values at `query_points` (B, Q, 3), conditioned on 64 points drawn from the batch's surface."""
        cond_point, categories = val_batch[4], val_batch[5]
        model.eval()
        idx = torch.randint(0, cond_point.shape[1], (cond_point.shape[0], N_COND), device=cond_point.device)
        cond_point = torch.gather(cond_point, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)
        x, t_embeddings, r_embeddings = self._transport(model, categories, cond_point, n_steps)
        return model.decode(query_points, x, t_embeddings, r_embeddings).squeeze(-1), cond_point

    def eval(self, val_batch, model, n_steps=64):
        """Boundary loss (squared SDF prediction at surface points) and Eikonal residual for one batch."""
        query_points, _, _, _, cond_point, categories = val_batch[:6]
        val_sum = 0.0
        val_n = 0
        eikonal_loss_sum = 0.0
        model.eval()

        idx = torch.randint(0, cond_point.shape[1], (cond_point.shape[0], cond_point.shape[1]//30), device=cond_point.device)
        val_query_points = torch.gather(cond_point, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)

        idx = torch.randint(0, query_points.shape[1], (query_points.shape[0], cond_point.shape[1]//30), device=query_points.device)
        query_points = torch.gather(query_points, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)

        idx = torch.randint(0, cond_point.shape[1], (cond_point.shape[0], N_COND), device=cond_point.device)
        cond_point = torch.gather(cond_point, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(cond_point.device)

        with torch.no_grad():
            x, t_embeddings, r_embeddings = self._transport(model, categories, cond_point, n_steps)
            val_query_d = model.decode(val_query_points, x, t_embeddings, r_embeddings).squeeze(-1)
            diff = (val_query_d)**2
            val_sum += diff.sum().item()

        with torch.enable_grad():
            query_points.requires_grad_(True)
            query_val = model.decode(query_points, x, t_embeddings, r_embeddings).squeeze(-1)
            grads = torch.autograd.grad(
                outputs=query_val,
                inputs=query_points,
                grad_outputs=torch.ones_like(query_val),
                create_graph=False,
                retain_graph=False,
                only_inputs=True
            )[0]
            grad_norm = torch.linalg.norm(grads, dim=-1)
            eikonal_loss_sum += ((grad_norm - 1.0) ** 2).sum().item()

        val_n += diff.shape[1]*diff.shape[0]
        return val_sum, val_n, eikonal_loss_sum
