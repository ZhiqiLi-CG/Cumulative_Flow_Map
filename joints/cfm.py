"""CFM-DDIM: the noise schedule, the sampling of (t, r), the loss (Eq. 7) and the few-step sampler."""
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """Returns sg(w) * ||e||^2 with w = 1 / (||e||^2 + c)^(1 - gamma) for each sample."""
    sq = (error ** 2).flatten(1).mean(1)
    return sq / (sq.detach() + c) ** (1 - gamma)


class CFMDDIM:
    """x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps with an exponential beta schedule. The model D(x_t, t, r) predicts
    the point x_0 whose DDIM step takes x_t to time r; D(x_t, t, t) is the multi-step x_0 prediction."""

    def __init__(self, g, device):
        self.T = g["T"]
        betas = g["beta_0"] * (g["beta_T"] / g["beta_0"]) ** np.linspace(0, 1, self.T)
        betas = np.concatenate([betas, betas[-1:]])          # t ranges over 0, ..., T
        abar = torch.from_numpy(np.cumprod(1.0 - betas)).float()
        self.betas = torch.from_numpy(betas).float().to(device)
        self.abar = abar.to(device)
        self.sqrt_abar = abar.sqrt().to(device)
        self.sqrt_1m_abar = (1.0 - abar).sqrt().to(device)

    def sample_t_r(self, n, time_dist, flow_ratio, device):
        """Samples n pairs with t >= r. A fraction flow_ratio of the batch has r = t."""
        if time_dist[0] == "uniform":
            s = torch.randint(0, self.T, (n, 2), device=device)
        elif time_dist[0] == "lognorm":
            s = torch.sigmoid(torch.randn(n, 2, device=device) * time_dist[2] + time_dist[1])
            s = (s * self.T).round().long()
        else:
            raise ValueError(time_dist[0])
        t, r = s.amax(1), s.amin(1)
        same = torch.randperm(n, device=device)[:int(flow_ratio * n)]
        a, b = same[:len(same) // 2], same[len(same) // 2:]
        r[a] = t[a]
        t[b] = r[b]
        return t, r

    def loss(self, model, x0, ref, t, r):
        """Returns the adaptive L2 loss between D(x_t, t, r) and x_0 + (lambda_r / lambda_t - 1) dD/dtau, with
        lambda_t = sqrt(abar_t / (1 - abar_t)) and dD/dtau the derivative of D along the trajectory in the time tau,
        dt/dtau = -2 (1 - beta_t) (1 - abar_t) / beta_t."""
        a, s = self.sqrt_abar[t][:, None, None], self.sqrt_1m_abar[t][:, None, None]
        x_t = a * x0 + s * torch.randn_like(x0)
        cond = model.pvcnn(ref, t, r)
        t_, r_ = t.float(), r.float()
        labels = model.labels(len(x0), x0.device)
        target = x0
        if (t != r).any():
            with torch.no_grad():
                x0_t = model.dit(x_t, cond, t_, t_, model.labels(len(x0), x0.device))
                beta, abar = self.betas[t], self.abar[t]
                v_t = -2 * (1 - beta) * (1 - abar) / beta
                v_x = a * x0_t - abar[:, None, None] * x_t
                with sdpa_kernel(SDPBackend.MATH):           # attention backend that supports forward-mode derivatives
                    _, dD = torch.func.jvp(lambda x, t_in: model.dit(x, cond, t_in, r_, labels), (x_t, t_), (v_x, v_t))
                a_r, s_r = self.sqrt_abar[r][:, None, None], self.sqrt_1m_abar[r][:, None, None]
                target = x0 + (s * a_r / (a * s_r) - 1) * dD
        return adaptive_l2_loss(model.dit(x_t, cond, t_, r_, labels) - target)

    @torch.no_grad()
    def sample(self, model, ref, steps):
        """Transforms noise into the output points for the reference points `ref` [B, 3, N] in `steps` DDIM steps."""
        x = torch.randn_like(ref)
        times = list(range(0, self.T, self.T // steps))[::-1]
        for i, j in zip(times, times[1:] + [-1]):
            t, r = (torch.full((len(ref),), k, device=ref.device) for k in (i, j))
            x0 = model(x, ref, t, r)
            if j < 0:
                return x0
            eps = (x - self.abar[i].sqrt() * x0) / (1 - self.abar[i]).sqrt()
            x = self.abar[j].sqrt() * x0 + (1 - self.abar[j]).sqrt() * eps
