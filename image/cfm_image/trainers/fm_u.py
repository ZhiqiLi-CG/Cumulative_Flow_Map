"""u-prediction flow matching (the u-FM instantiation of CFM, equivalent to MeanFlow).

The loss lives in `models/dit_u.py::forward_fm_mean`. Continuous time t in [0, 1],
t=0 noise, t=1 data, t <= r.
"""
import numpy as np
import torch
from torchdiffeq import odeint

from .base import Trainer


class FM_U(Trainer):
    def __init__(self, accelerator, model, ema, img_size=256, T=1000, device='cpu', flow_ratio=0.25,
                 mean=False, decoder=None, decoder_scale=1.0, channel=3, use_continous_time=True):
        super().__init__(accelerator, model, ema, img_size, device, decoder, decoder_scale, channel)
        self.T = T
        self.flow_ratio = flow_ratio
        self.mean = mean
        self.adaptive_s = 0.0
        self.time_steps = 1000
        self.use_continous_time = use_continous_time

    def sample_t_r(self, batch_size, device, num_steps=1000):
        steps = np.random.randint(0, num_steps + 1, size=(batch_size, 2), dtype=np.int32)

        t_idx = np.minimum(steps[:, 0], steps[:, 1])
        r_idx = np.maximum(steps[:, 0], steps[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2

        indices_r_eq_t = indices[:half]
        r_idx[indices_r_eq_t] = t_idx[indices_r_eq_t]

        indices_t_eq_r = indices[half:]
        t_idx[indices_t_eq_r] = r_idx[indices_t_eq_r]

        t = torch.tensor(t_idx / num_steps, device=device, dtype=torch.float32)
        r = torch.tensor(r_idx / num_steps, device=device, dtype=torch.float32)

        return t, r

    def sample_t_r_continuous(self, batch_size, device, num_steps=1000):
        steps = np.random.rand(batch_size, 2).astype(np.float32)

        t_idx = np.minimum(steps[:, 0], steps[:, 1])
        r_idx = np.maximum(steps[:, 0], steps[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2

        indices_r_eq_t = indices[:half]
        r_idx[indices_r_eq_t] = t_idx[indices_r_eq_t]

        indices_t_eq_r = indices[half:]
        t_idx[indices_t_eq_r] = r_idx[indices_t_eq_r]

        t = torch.tensor(t_idx, device=device)
        r = torch.tensor(r_idx, device=device)
        return t, r

    def simulate(self, t, X, device):
        t = t.view(-1, 1, 1, 1)
        noise = torch.normal(0, 1, size=X.shape).to(device)
        xt = t * X + (1-t) * noise
        return noise, xt

    def calculate_weight(self, t, r, s):
        lamb = 3.0/2
        delta_t = (r-t)
        beta = 1-s + lamb*s*(1 - delta_t)
        return beta

    def compute_loss(self, batch):
        batch_size = batch.shape[0]
        if self.use_continous_time:
            t, r = self.sample_t_r_continuous(batch_size, self.device, self.time_steps)
        else:
            t, r = self.sample_t_r(batch_size, self.device, self.time_steps)
        beta_weight = self.calculate_weight(t, r, self.adaptive_s)
        noise, xt = self.simulate(t, batch, self.device)
        loss, mse_loss = self.model(xt, t.view(-1, 1), r.view(-1, 1), batch-noise, beta_weight=beta_weight,
                                    time_steps=self.time_steps, mean=self.mean)
        return loss, mse_loss

    @torch.no_grad()
    def sample_fm(self, unwrapped_model, n_samples=1, x0=None):
        """Multi-step sampling of the instantaneous velocity (RK4, self.T steps)."""
        unwrapped_model.eval()
        if x0 is None:
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)

        t = torch.linspace(0, 1, self.T + 1, device=x0.device)

        def ode_func(t_scalar, z):
            t_batch = torch.full((z.shape[0],), t_scalar, device=z.device)
            out = unwrapped_model.real_forward(z, t_batch, t_batch)
            if isinstance(out, tuple) or isinstance(out, list):
                y = out[0]
            else:
                y = out
            return y

        with torch.no_grad():
            z_traj = odeint(ode_func, x0, t, method="rk4")
            z = z_traj[-1]

        return z.to("cpu")

    @torch.no_grad()
    def sample_fm_mean(self, unwrapped_model, n_samples, x0=None):
        """One-step generation: x_1 = x_0 + u_{0 -> 1}(x_0)."""
        unwrapped_model.eval()
        if x0 is None:
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)
        x = x0
        n = x.size(0)
        with torch.no_grad():
            one = torch.ones(n, device=self.device)
            zero = torch.zeros(n, device=self.device)
            out = unwrapped_model.real_forward(x, zero, one)
            if isinstance(out, tuple) or isinstance(out, list):
                y = out[0]
            else:
                y = out
            x = y + x
        return x.to("cpu")

    @torch.no_grad()
    def sample_few_step(self, unwrapped_model, xt, time_points):
        """Few-step generation through the increasing list `time_points` [0, ..., 1]:
        x_r = x_t + (r - t) u_{t -> r}(x_t). [0, 1] is the 1-step sampler above."""
        unwrapped_model.eval()
        n = xt.shape[0]
        x = xt
        for k in range(len(time_points) - 1):
            t = torch.full((n,), float(time_points[k]), device=self.device)
            r = torch.full((n,), float(time_points[k+1]), device=self.device)
            out = unwrapped_model.real_forward(x, t, r)
            x = x + (time_points[k+1] - time_points[k]) * out
        return x

    def sample_multi_step(self, unwrapped_model, n_samples):
        return self.sample_fm(unwrapped_model, n_samples, self.fix_x0)

    def sample_one_step(self, unwrapped_model, n_samples):
        return self.sample_fm_mean(unwrapped_model, n_samples, self.fix_x0)
