"""CFM-DDIM (x-prediction): time sampler, forward process and samplers.

The loss itself (Eq. 7, DDIM instantiation) lives in `models/dit_ddim.py`: `forward_ddim_mean` (JVP form)
and `forward_ddim_mean_discrete` (finite-difference form).
Discrete time t in {0..T-1}; sampling runs from t=T-1 (noise) down to t=0 (data); r <= t.
"""
import numpy as np
import torch
from tqdm import tqdm

from .base import Trainer


class DDIM_X1(Trainer):
    def __init__(self, accelerator, model, ema, img_size=256, T=1000, beta_0=0.0002, beta_T=0.02,
                 device='cpu', time_dist=['lognorm', -0.4, 1.0], flow_ratio=0.25, mean=False,
                 decoder=None, adaptive_s=0.01, decoder_scale=1.0, channel=3, discrete=False):
        super().__init__(accelerator, model, ema, img_size, device, decoder, decoder_scale, channel)
        self.T = T
        self.time_dist = time_dist
        self.flow_ratio = flow_ratio
        self.mean = mean
        self.adaptive_s = adaptive_s
        self.discrete = discrete
        self.alpha_bar, self.beta = self.calculate_ddim_parameter(beta_0, beta_T, T, device)

    def calculate_ddim_parameter(self, beta_0, beta_T, T, device):
        beta = torch.linspace(beta_0, beta_T, T).to(device)
        alpha = 1 - beta
        alpha_bar = torch.ones(T).to(device)
        for t in range(T):
            alpha_bar[t] *= alpha[t] * alpha_bar[t-1] if t else alpha[t]
        return alpha_bar, beta

    def sample_t_r(self, batch_size, T, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.randint(0, T, size=(batch_size, 2), dtype=np.int64)

        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid
            t = samples * T
            t = np.rint(t).astype(np.int64)
            samples = np.clip(t, 0, T)

        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        # a fraction `flow_ratio` of the batch is trained with r = t (instantaneous model)
        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]

        half = num_selected // 2
        indices_r_eq_t = indices[:half]      # make r = t
        indices_t_eq_r = indices[half:]      # make t = r

        r_np[indices_r_eq_t] = t_np[indices_r_eq_t]
        t_np[indices_t_eq_r] = r_np[indices_t_eq_r]

        t = torch.tensor(t_np, device=device, dtype=torch.long)
        r = torch.tensor(r_np, device=device, dtype=torch.long)

        return t, r

    def simulate(self, t, X, alpha_bar, device):
        t = t.view(-1, 1, 1, 1)
        noise = torch.normal(0, 1, size=X.shape).to(device)
        xt = torch.sqrt(alpha_bar[t]) * X + torch.sqrt(1-alpha_bar[t]) * noise
        return noise, xt

    def calculate_weight(self, t, r, s, T):
        # beta(dt, s) = 1 - s + lambda * s * (1 - dt)
        lamb = 3.0/2
        delta_t = (t-r)/T
        beta = 1-s + lamb*s*(1 - delta_t)
        return beta

    def compute_loss(self, batch):
        batch_size = batch.shape[0]
        t, r = self.sample_t_r(batch_size, self.T, self.device)
        beta_weight = self.calculate_weight(t, r, self.adaptive_s, self.T)
        noise, xt = self.simulate(t, batch, self.alpha_bar, self.device)
        loss, mse_loss = self.model(xt, t.view(-1, 1), r.view(-1, 1), batch, self.alpha_bar, self.beta,
                                    self.T, beta_weight=beta_weight, mean=self.mean, discrete=self.discrete)
        return loss, mse_loss

    # --------------------------------------------------------------- samplers
    @torch.no_grad()
    def sample_ddim(self, seq, unwrapped_model, n_samples, x0=None, progress=True):
        """Multi-step sampler over the increasing time list `seq` (e.g. range(0, T, skip)).
        Each step jumps from seq[k] to seq[k-1] with the model evaluated at (t, r=next t);
        the last step uses r = -1 and returns the clean prediction."""
        unwrapped_model.eval()
        seq_next = [-1] + list(seq[:-1])
        if x0 is None:
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)
        x = x0
        n = x.size(0)
        with torch.no_grad():
            x0_preds = []
            xs = [x]
            pairs = list(zip(reversed(seq), reversed(seq_next)))
            for i, j in tqdm(pairs, desc="DDIM sampling", disable=not progress):
                t = (torch.ones(n, dtype=torch.long) * i).to(x.device)
                next_t = (torch.ones(n, dtype=torch.long) * j).to(x.device)
                at = self.alpha_bar[t].view(-1, 1, 1, 1)
                at_next = self.alpha_bar[next_t] if j != -1 else torch.ones(n).to(x.device)
                at_next = at_next.view(-1, 1, 1, 1)

                xt = xs[-1].to(x.device)
                x0_pred = unwrapped_model.real_forward(xt, t.view(-1, 1), next_t.view(-1, 1))
                x0_preds = [x0_pred.to("cpu")]

                eps = (xt - torch.sqrt(at) * x0_pred) / torch.sqrt(1 - at)
                xt_next = (
                    torch.sqrt(at_next) * x0_pred
                    + torch.sqrt(1 - at_next) * eps
                )
                xs = [xt_next.to('cpu')]

        return xs, x0_preds

    @torch.no_grad()
    def sample_ddim_mean(self, T, unwrapped_model, n_samples, x0=None):
        """One-step generation: x_0 = m_{T-1 -> 0}(x_{T-1})."""
        unwrapped_model.eval()
        if x0 is None:
            x0 = torch.randn((n_samples, self.channel, self.img_size, self.img_size), device=self.device)
        x = x0
        n = x.size(0)
        with torch.no_grad():
            x0_preds = []
            xs = [x]
            t = (torch.ones(n, dtype=torch.long) * (T-1)).to(x.device)
            next_t = (torch.ones(n, dtype=torch.long) * 0).to(x.device)
            xt = xs[-1].to(x.device)
            x0 = unwrapped_model.real_forward(xt, t.view(-1, 1), next_t.view(-1, 1))
            x0_preds.append(x0.to('cpu'))
            xs.append(x0.to('cpu'))
        return xs, x0_preds

    @torch.no_grad()
    def sample_few_step(self, unwrapped_model, xt, time_points):
        """Few-step generation (Algorithm 2) through the decreasing list `time_points`
        [t_0 = T-1, ..., t_n = 0]: x_{t_{k+1}} = F[m_{t_k -> t_{k+1}}(x_{t_k}), x_{t_k}, t_k, t_{k+1}];
        the last step returns the model output directly.
        [T-1, 0] is the 1-step sampler, [T-1, 500, 0] the 2-step and [T-1, 800, 650, 500, 0]
        the 4-step sampler used for the FID evaluation."""
        unwrapped_model.eval()
        current_bs = xt.shape[0]
        x = xt
        for k in range(len(time_points) - 1):
            t = torch.full((current_bs, 1), time_points[k], device=self.device, dtype=torch.long)
            next_t = time_points[k+1] * torch.ones((current_bs, 1), device=self.device, dtype=torch.long)
            x0 = unwrapped_model.real_forward(x, t, next_t)
            if k == len(time_points) - 2:
                return x0
            at = self.alpha_bar[t].view(-1, 1, 1, 1)
            at_next = self.alpha_bar[next_t].view(-1, 1, 1, 1)
            eps = (x - torch.sqrt(at) * x0) / torch.sqrt(1 - at)
            x = (
                torch.sqrt(at_next) * x0
                + torch.sqrt(1 - at_next) * eps
            )

    # ------------------------------------------------------- validation hooks
    def sample_multi_step(self, unwrapped_model, n_samples):
        xs, x0_preds = self.sample_ddim(range(0, self.T, 1), unwrapped_model, n_samples, self.fix_x0)
        return x0_preds[-1]

    def sample_one_step(self, unwrapped_model, n_samples):
        xs, x0_preds = self.sample_ddim_mean(self.T, unwrapped_model, n_samples, self.fix_x0)
        return x0_preds[-1]
