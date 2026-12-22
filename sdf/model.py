# --------------------------------------------------------
# Network adapted from
# Functional Diffusion: https://github.com/1zb/functional-diffusion (MIT License)
# 3DShape2VecSet:       https://github.com/1zb/3DShape2VecSet (MIT License)
# --------------------------------------------------------
import math

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import einsum, nn
from timm.layers import DropPath


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """sg(w) * ||D||^2 with w = 1 / (||D||^2 + c)^(1 - gamma), averaged over the batch."""
    delta_sq = torch.mean(error ** 2, dim=tuple(range(1, error.ndim)))
    w = 1.0 / (delta_sq + c).pow(1.0 - gamma)
    return (stopgrad(w) * delta_sq).mean()


def noise_function(noise_grid, points):
    """Noise function at `points` (B, N, 3): trilinear interpolation of a Gaussian grid (B, 1, R, R, R)."""
    return F.grid_sample(noise_grid, points[:, :, None, None], align_corners=False).squeeze(-1).squeeze(-1).squeeze(1)


class PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim=None, modulated=False):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if context_dim is not None else None
        self.modulated = modulated
        if self.modulated:
            self.gamma = nn.Linear(dim, dim, bias=False)
            self.beta = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.beta.weight)

    def forward(self, x, **kwargs):
        x = self.norm(x)
        if self.modulated:
            label = kwargs.pop('label')
            x = (1 + self.gamma(label)) * x + self.beta(label)
        if self.norm_context is not None:
            kwargs.update(context=self.norm_context(kwargs['context']))
        return self.fn(x, **kwargs)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, drop_path_rate=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * mult * 2), GEGLU(), nn.Linear(dim * mult, dim))
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x):
        return self.drop_path(self.net(x))


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, drop_path_rate=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = context_dim if context_dim is not None else query_dim
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x, context=None):
        h = self.heads
        q = self.to_q(x)
        context = context if context is not None else x
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        attn = sim.softmax(dim=-1)
        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.drop_path(self.to_out(out))


class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()
        assert hidden_dim % 6 == 0
        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        z = torch.zeros(self.embedding_dim // 6)
        e = torch.stack([torch.cat([e, z, z]), torch.cat([z, e, z]), torch.cat([z, z, e])])
        self.register_buffer('basis', e)  # 3 x 16
        self.mlp = nn.Linear(self.embedding_dim + 3, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum('bnd,de->bne', input, basis)
        return torch.cat([projections.sin(), projections.cos()], dim=2)

    def forward(self, input):
        return self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2))


class FourierEmbedding(nn.Module):
    def __init__(self, num_channels, nfreq=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(nfreq, num_channels), nn.SiLU(), nn.Linear(num_channels, num_channels))
        self.nfreq = nfreq
        nn.init.normal_(self.mlp[0].weight, std=0.001)
        nn.init.normal_(self.mlp[2].weight, std=0.001)

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half_dim = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32)
                          / half_dim).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t * 1000, self.nfreq))


class NetworkCondition(nn.Module):
    """Functional Diffusion network conditioned on 64 surface points and the shape category.

    The context function (SDF values at n points) is split into `depth` groups; block i aggregates group i
    into a set of 512 latents by cross-attention, followed by self-attention modulated by the embeddings of t and r.
    `decode` evaluates the cumulative parametrization m_{t->r} of x1-prediction flow matching at arbitrary query
    points: the flow map is psi_{t->r}(x) = x + (r - t) (m_{t->r}(x) - x) / (1 - t), and m_{t->t} is the
    x1 prediction. Time runs from t = 0 (noise) to t = 1 (data), x_t = t x_1 + (1 - t) x_0.
    """

    def __init__(self, *, dim=512, depth=4, heads=8, dim_head=64, function_dim=1, num_categories=55,
                 loss_gamma=0.5, loss_c=1e-3):
        super().__init__()
        self.loss_gamma = loss_gamma
        self.loss_c = loss_c
        heads = dim // dim_head
        self.depth = depth
        self.map_noise = FourierEmbedding(num_channels=dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, dim, heads=heads, dim_head=dim_head), context_dim=dim),
                PreNorm(dim, FeedForward(dim)),
                nn.ModuleList([
                    nn.ModuleList([
                        PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head), modulated=True),
                        PreNorm(dim, FeedForward(dim), modulated=True),
                    ])
                ])
            ]))
        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads=1, dim_head=dim), context_dim=dim),
            None
        ])
        self.to_output = PreNorm(dim, nn.Linear(dim, 1), modulated=True)
        self.latent = nn.Embedding(512, dim)
        self.point_embed = PointEmbed(dim=dim)
        self.value_embed = nn.Linear(function_dim, dim)
        self.cond_token = nn.Embedding(1, dim)
        self.condition = nn.Embedding(num_categories, dim)

    def forward_features(self, context_points, context_values, t_embeddings, r_embeddings, cond, point_cond):
        # context_points: b n 3, context_values: b n 1, point_cond: b 64 3
        context = self.point_embed(context_points) + self.value_embed(context_values)
        point_cond = self.point_embed(point_cond)
        context = torch.split(context, context.shape[1] // self.depth, dim=1)
        x = repeat(self.latent.weight, 'n c -> b n c', b=t_embeddings.shape[0])
        time_embedding = t_embeddings + r_embeddings
        for i, (cross_attn, cross_ff, layers) in enumerate(self.layers):
            c = torch.cat([context[i], point_cond + self.cond_token.weight[None, :, :]], dim=1)
            x = cross_attn(x, context=c) + x
            x = cross_ff(x) + x
            for self_attn, self_ff in layers:
                x = self_attn(x, label=time_embedding) + x
                x = self_ff(x, label=time_embedding) + x
        return x

    def decode(self, queries, x, t_embeddings, r_embeddings):
        cross_attn, _ = self.cross_attend_blocks
        o = cross_attn(self.point_embed(queries), context=x)
        return self.to_output(o, label=t_embeddings + r_embeddings)

    def real_forward(self, context_points, context_values, query_points, t, r, cond, point_cond):
        t_embeddings = self.map_noise(t)[:, None]
        r_embeddings = self.map_noise(r)[:, None]
        x = self.forward_features(context_points, context_values, t_embeddings, r_embeddings, cond, point_cond)
        return self.decode(query_points, x, t_embeddings, r_embeddings)

    @staticmethod
    def sample_t_r(batch_size, device, flow_ratio, num_steps=1000):
        """t <= r on the grid k / num_steps; a fraction flow_ratio of the batch has r = t (half) or t = r (half)."""
        samples = np.random.randint(0, num_steps, size=(batch_size, 2), dtype=np.int32)
        t_np = np.minimum(samples[:, 0], samples[:, 1])
        r_np = np.maximum(samples[:, 0], samples[:, 1])
        num_selected = int(flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        half = num_selected // 2
        r_np[indices[:half]] = t_np[indices[:half]]
        t_np[indices[half:]] = r_np[indices[half:]]
        t = torch.tensor(t_np / num_steps, device=device, dtype=torch.float32)
        r = torch.tensor(r_np / num_steps, device=device, dtype=torch.float32)
        return t, r

    def forward(self, context_points, context_values, query_points, query_values, surface, categories,
                flow_ratio, num_steps=1000):
        """Discrete (JVP-free) CFM loss for x1-prediction flow matching: the time derivative of the network along
        the instantaneous flow is replaced by a finite difference between t and s = t + 1 / num_steps.
        The query set is the surface points (SDF 0) and the query points."""
        query_points = torch.cat([surface, query_points], dim=1)
        query_values = torch.cat([torch.zeros_like(surface[:, :, 0]), query_values], dim=1)
        B, device = context_points.shape[0], context_points.device
        cond = self.condition(categories)[:, None]
        noise_grid = torch.randn(B, 1, 64, 64, 64, device=device)
        t, r = self.sample_t_r(B, device, flow_ratio, num_steps=num_steps)
        delta_t = 1.0 / num_steps
        s = t + delta_t

        idx = torch.randint(0, surface.shape[1], (B, 64), device=device)
        point_cond = torch.gather(surface, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

        context_t = t[:, None] * context_values + (1 - t[:, None]) * noise_function(noise_grid, context_points)
        # the predictions at (x_t, t, t) and (x_s, s, r) enter the loss only through the stop-gradient target
        with torch.no_grad():
            pred_tt = self.real_forward(context_points, context_t[:, :, None], context_points, t, t, cond, point_cond).squeeze(-1)
            context_s = (pred_tt - context_t) / (1 - t.view(-1, 1)) * delta_t + context_t   # Euler step t -> s
        pred_tr = self.real_forward(context_points, context_t[:, :, None], query_points, t, r, cond, point_cond).squeeze(-1)
        with torch.no_grad():
            pred_sr = self.real_forward(context_points, context_s[:, :, None], query_points, s, r, cond, point_cond).squeeze(-1)

        u_tgt = (torch.clamp(r[:, None] - s[:, None], min=0.0) * (1 - t[:, None]) / (1 - r[:, None])
                 * (pred_sr - pred_tr) / delta_t + query_values)
        loss = adaptive_l2_loss(pred_tr - stopgrad(u_tgt), gamma=self.loss_gamma, c=self.loss_c)
        mse = ((pred_tr - u_tgt) ** 2).mean().detach()
        return loss, mse


def build_model(cfg):
    m, t = cfg["model"], cfg["train"]
    return NetworkCondition(depth=m["depth"], dim=m["dim"], num_categories=m["num_categories"],
                            loss_gamma=t["loss_gamma"], loss_c=float(t["loss_c"]))
