"""x1-prediction flow matching with the discrete (JVP-free) CFM loss, pixel space.

The loss lives in `models/jit_x1_discrete.py::forward_fm_mean`. Times are drawn on a grid of
`time_steps` points in [0, 1), t <= r.
"""
import numpy as np
import torch

from .fm_x1 import FM_X1


class DFM_X1(FM_X1):
    time_steps = 1000

    def sample_t_r(self, batch_size, device, num_steps):
        samples = np.random.randint(0, num_steps, size=(batch_size, 2), dtype=np.int32)
        t_np = np.minimum(samples[:, 0], samples[:, 1])
        r_np = np.maximum(samples[:, 0], samples[:, 1])
        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2
        indices_r_eq_t = indices[:half]
        r_np[indices_r_eq_t] = t_np[indices_r_eq_t]
        indices_t_eq_r = indices[half:]
        t_np[indices_t_eq_r] = r_np[indices_t_eq_r]

        t = torch.tensor(t_np / num_steps, device=device, dtype=torch.float32)
        r = torch.tensor(r_np / num_steps, device=device, dtype=torch.float32)
        return t, r

    def compute_loss(self, batch):
        batch_size = batch.shape[0]
        t, r = self.sample_t_r(batch_size, self.device, self.time_steps)
        beta_weight = self.calculate_weight(t, r, self.adaptive_s)
        noise, xt = self.simulate(t, batch, self.device)
        loss, mse_loss = self.model(xt, t.view(-1, 1), r.view(-1, 1), batch, beta_weight=beta_weight,
                                    mean=self.mean, time_steps=self.time_steps)
        return loss, mse_loss
