"""CFM-EDM on geometry distributions: (x, sigma, sigma_r) network, discrete (JVP-free) loss
and few-step sampler."""
import copy
import math

import numpy as np
import torch
import torch.nn as nn


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(sq_error, gamma=0.5, c=1e-3):
    """Adaptive L2 loss sg(w) * ||e||^2 with w = 1 / (||e||^2 + c)^(1 - gamma).
    `sq_error` is the (weighted) squared error, shape (B, C)."""
    delta_sq = torch.mean(sq_error, dim=tuple(range(1, sq_error.ndim)), keepdim=False)
    w = 1.0 / (delta_sq + c).pow(1.0 - gamma)
    return stopgrad(w) * delta_sq


class TimestepEmbedder(nn.Module):
    def __init__(self, dim, nfreq=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(nfreq, dim), nn.GELU(), nn.Linear(dim, dim))
        self.nfreq = nfreq

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32) / half_dim
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.nfreq))


class MLPLNAct(nn.Module):
    def __init__(self, in_channels, out_channels, cond_channels=64, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.act = nn.GELU()
        self.cond_layers = nn.Sequential(self.act, nn.Linear(cond_channels, out_channels))
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, cond):
        x = self.linear(x)
        x = x * (1.0 + self.cond_layers(cond))
        x = self.norm(x)
        x = self.act(x)
        return self.dropout(x)


class MLPSkipNet(nn.Module):
    """MLP with the input concatenated to every hidden layer (the latent-DPM MLP of
    Diffusion Autoencoders), conditioned on the two noise levels."""

    def __init__(self, channels, hid_channels=2048, num_layers=10, time_emb_channels=64, dropout=0.0):
        super().__init__()
        self.time_embder_t = TimestepEmbedder(channels, nfreq=time_emb_channels)
        self.time_embder_r = TimestepEmbedder(channels, nfreq=time_emb_channels)
        self.in_layer = MLPLNAct(channels, hid_channels, cond_channels=channels * 2, dropout=dropout)
        self.layers = nn.ModuleList([
            MLPLNAct(channels + hid_channels, hid_channels, cond_channels=channels * 2, dropout=dropout)
            for _ in range(num_layers - 2)])
        self.out_layer = nn.Linear(channels + hid_channels, channels)
        for embedder in (self.time_embder_t, self.time_embder_r):
            nn.init.normal_(embedder.mlp[0].weight, std=0.01)
            nn.init.normal_(embedder.mlp[2].weight, std=0.01)

    def forward(self, x, t, r):
        cond = torch.cat([self.time_embder_t(t), self.time_embder_r(r)], dim=-1)
        h = self.in_layer(x, cond=cond)
        for layer in self.layers:
            h = layer(torch.cat((h, x), dim=1), cond=cond)
        return self.out_layer(torch.cat((h, x), dim=1))


class EDMPrecond(torch.nn.Module):
    """D(x, sigma, sigma_r): the prediction of the clean point for the transport from noise
    level sigma to sigma_r."""

    def __init__(self, channels=3, sigma_min=0, sigma_max=float('inf'), sigma_data=1, depth=6):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.model = MLPSkipNet(channels=channels, hid_channels=512, num_layers=depth * 2,
                                time_emb_channels=64, dropout=0.0)

    def forward(self, x, sigma, sigma_r):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1)
        sigma_r = sigma_r.to(torch.float32).reshape(-1, 1)
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        c_noise_r = sigma_r.log() / 4
        return self.model(c_in * x, c_noise.flatten(), c_noise_r.flatten())

    @torch.no_grad()
    def sample(self, batch_seeds, num_steps=18):
        return cfm_edm_sampler(self, batch_seeds.float(), num_steps=num_steps)


class EDMLoss:
    """Discrete CFM-EDM loss. The time derivative of the network along the instantaneous flow is
    replaced by a finite difference between sigma_t and sigma_s = sigma_t * exp(-delta)."""

    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1, dist='Gaussian', delta=0.02):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.dist = dist
        self.delta = delta

    def __call__(self, net, inputs, init_noise=None, flow_ratio=0.5):
        rnd_normal_t = torch.randn([inputs.shape[0], ], device=inputs.device)
        rnd_normal_r = torch.randn([inputs.shape[0], ], device=inputs.device)
        sigma_t = (rnd_normal_t * self.P_std + self.P_mean).exp()
        sigma_r = (rnd_normal_r * self.P_std + self.P_mean).exp()
        # a fraction flow_ratio of the batch is trained on the instantaneous model (sigma_r = sigma_t)
        batch_size = inputs.shape[0]
        indices = np.random.permutation(batch_size)[:int(flow_ratio * batch_size)]
        sigma_r[indices] = sigma_t[indices]
        sigma_t, sigma_r = torch.maximum(sigma_t, sigma_r), torch.minimum(sigma_t, sigma_r)

        alpha = math.exp(-self.delta)
        sigma_s = sigma_t * alpha

        weight = (sigma_t ** 2 + self.sigma_data ** 2) / (sigma_t * self.sigma_data) ** 2
        y = inputs
        n_t = torch.randn_like(y[:, :3]) * sigma_t[:, None]

        net_ref1 = copy.deepcopy(net)
        net_ref2 = copy.deepcopy(net)

        x_t = y + n_t
        pred1 = net(x_t, sigma_t, sigma_r)
        curr_pred = net_ref1(x_t, sigma_t, sigma_t)
        x_s = (alpha - 1) * (x_t - curr_pred) + x_t      # one instantaneous step from sigma_t to sigma_s
        pred2 = net_ref2(stopgrad(x_s), sigma_s, sigma_r)
        u_tgt = y + torch.minimum(sigma_r[:, None] - sigma_s[:, None], torch.zeros_like(sigma_s[:, None])) \
            * (pred2 - pred1) / (alpha - 1) / sigma_r[:, None]
        loss = adaptive_l2_loss(weight[:, None] * (pred1 - stopgrad(u_tgt)) ** 2)
        return loss.mean()


def cfm_edm_sampler(net, latents, num_steps=18, sigma_min=0.002, sigma_max=80, rho=7):
    """Euler steps with the cumulative prediction D(x, sigma_i, sigma_{i+1}) on the Karras schedule."""
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)
    if num_steps == 1:
        # one jump from sigma_max to a tenth of the smallest level of the 64-step schedule
        step_indices = torch.arange(64, dtype=torch.float64, device=latents.device)
        t_steps = (sigma_max ** (1 / rho) + step_indices / (64 - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        t_cur, t_next = t_steps[0], t_steps[-1] * 1e-1
        x = latents.to(torch.float64) * t_cur
        denoised = net(x, t_cur, t_next).to(torch.float64)
        return denoised / (1 + t_next ** 2).sqrt()

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([torch.as_tensor(t_steps), 1e-4 * torch.ones_like(t_steps[:1])])
    x = latents.to(torch.float64) * t_steps[0]
    for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
        denoised = net(x, t_cur, t_next).to(torch.float64)
        x = x + (t_next - t_cur) * (x - denoised) / t_cur
    return x
