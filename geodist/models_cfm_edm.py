import torch
import torch.nn as nn

import math

import numpy as np

import torch.nn.functional
import trimesh

def stopgrad(x):
    return x.detach()
        
def adaptive_l2_loss(error, gamma=0.5, c=1e-3, beta = None):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, C, W, H)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    #print(error.shape)
    delta_sq = torch.mean(error ** 2, dim=tuple(range(1, error.ndim)), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    if beta is not None:
        loss = beta*delta_sq
    else:
        loss = delta_sq  # ||Δ||^2
    return (stopgrad(w) * loss)

def modulate(x, shift, scale):
    return x * (1 + scale) + shift

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class MPFourier(torch.nn.Module):
    def __init__(self, num_channels, bandwidth=1):
        super().__init__()
        self.register_buffer('freqs', 2 * np.pi * torch.randn(num_channels) * bandwidth)
        self.register_buffer('phases', 2 * np.pi * torch.rand(num_channels))

    def forward(self, x):
        y = x.to(torch.float32)
        y = y.ger(self.freqs.to(torch.float32))
        y = y + self.phases.to(torch.float32)
        y = y.cos() * np.sqrt(2)
        return y.to(x.dtype)
    


def normalize(x, dim=None, eps=1e-4):
    if dim is None:
        dim = list(range(1, x.ndim))
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)

def mp_silu(x):
    return torch.nn.functional.silu(x) / 0.596

def mp_sum(a, b, t=0.5):
    # print(a.mean(), a.std(), b.mean(), b.std())
    return a.lerp(b, t) / np.sqrt((1 - t) ** 2 + t ** 2)

class MPConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel):
        super().__init__()
        self.out_channels = out_channels
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels, *kernel))

    def forward(self, x, gain=1):
        w = self.weight.to(torch.float32)
        # if self.training:
        #     with torch.no_grad():
        #         self.weight.copy_(normalize(w)) # forced weight normalization
        w = normalize(w) # traditional weight normalization
        w = w * (gain / np.sqrt(w[0].numel())) # magnitude-preserving scaling
        w = w.to(x.dtype)
        if w.ndim == 2:
            return x @ w.t()
        assert w.ndim == 4
        return torch.nn.functional.conv2d(x, w, padding=(w.shape[-1]//2,))

class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128, other_dim=0):
        super().__init__()

        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                        torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 3 x 16

        # self.mlp = nn.Linear(self.embedding_dim+3, dim)/
        self.mlp = MPConv(self.embedding_dim+3+other_dim, dim, kernel=[])

    @staticmethod
    def embed(input, basis):
        # print(input.shape, basis.shape)
        projections = torch.einsum('nd,de->ne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=1)
        return embeddings
    
    def forward(self, input):
        # input: N x 3
        if input.shape[1] != 3:
            input, others = input[:, :3], input[:, 3:]
        else:
            others = None
        
        if others is None:
            embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=1)) # N x C
        else:
            embed = self.mlp(torch.cat([self.embed(input, self.basis), input, others], dim=1))
        return embed


class Network(nn.Module):
    def __init__(
        self,
        channels = 3,
        hidden_size = 256,
        depth = 6,
    ):
        super().__init__()

        self.emb_fourier = MPFourier(hidden_size)
        self.emb_noise = MPConv(hidden_size, hidden_size, kernel=[])
        self.emb_noise_r = MPConv(hidden_size, hidden_size, kernel=[])

        self.x_embedder = PointEmbed(dim=hidden_size, other_dim=channels-3)

        self.gains = nn.ParameterList([
            torch.nn.Parameter(torch.zeros([])) for _ in range(depth)
        ])
        self.gains_r = nn.ParameterList([
            torch.nn.Parameter(torch.zeros([])) for _ in range(depth)
        ])
        ##
        self.layers = nn.ModuleList([
            nn.ModuleList([
                MPConv(hidden_size, hidden_size, []),
                MPConv(hidden_size, hidden_size, []),
                MPConv(hidden_size, 1 * hidden_size, []),
                MPConv(hidden_size, 1 * hidden_size, []),
            ]) for _ in range(depth)
        ])


        self.final_emb_gain = torch.nn.Parameter(torch.zeros([]))
        self.final_emb_gain_r = torch.nn.Parameter(torch.zeros([]))
        self.final_out_gain = torch.nn.Parameter(torch.zeros([]))
        self.final_layer = nn.ModuleList([
            MPConv(hidden_size, hidden_size, []),
            MPConv(hidden_size, channels, []),
            MPConv(hidden_size, hidden_size, []),
            MPConv(hidden_size, hidden_size, []),
        ])

        self.res_balance = 0.3


    def forward(self, x, t, r):
        x = self.x_embedder(x)

        if t.shape[0] == 1:
            t = t.repeat(x.shape[0])
            r = r.repeat(x.shape[0])

        t = mp_silu(self.emb_noise(self.emb_fourier(t)))
        r = mp_silu(self.emb_noise_r(self.emb_fourier(r)))

        for (x_proj_pre, x_proj_post, emb_linear, emb_linear_r), emb_gain, emb_gain_r in zip(self.layers, self.gains, self.gains_r):

            c = emb_linear(t, gain=emb_gain) + 1
            c_r = emb_linear_r(r, gain=emb_gain_r) + 1
            c = (c + c_r) / 2

            x = normalize(x)
            y = x_proj_pre(mp_silu(x))
            y = mp_silu(y * c.to(y.dtype))
            y = x_proj_post(y)
            x = mp_sum(x, y, t=self.res_balance)

        x_proj_pre, x_proj_post, emb_linear, emb_linear_r = self.final_layer
        c = emb_linear(t, gain=self.final_emb_gain) + 1
        c2 = emb_linear_r(r, gain=self.final_emb_gain_r) + 1
        c = (c + c2) / 2
        y = x_proj_pre(mp_silu(normalize(x)))
        y = mp_silu(y * c.to(y.dtype))
        out = x_proj_post(y, gain=self.final_out_gain)
    
        return out

class EDMPrecond(torch.nn.Module):
    def __init__(self,
        channels = 3, 
        use_fp16 = False,
        sigma_min = 0,
        sigma_max = float('inf'),
        sigma_data  = 1,
        depth = 6,
    ):
        super().__init__()

        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        self.sigma_data = sigma_data
        self.model = Network(channels=channels, hidden_size=512, depth=depth)

    def forward(self, x, sigma, sigma_r, force_fp32=False, **model_kwargs):

        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1)
        sigma_r = sigma_r.to(torch.float32).reshape(-1, 1)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        # c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        # c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        # c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        c_noise_r = sigma_r.log() / 4
    
        F_x = self.model((x).to(dtype), c_noise.flatten(), c_noise_r.flatten(), **model_kwargs)
        # assert F_x.dtype == dtype
        # D_x = c_skip * x + c_out * F_x.to(torch.float32)

        return F_x


class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1, dist='Gaussian'):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

        self.dist = dist
        self.flow_ratio = 0.5
        self.T = 1000

    def sample_t_r(self, batch_size, T, device):
        # samples = np.random.randint(0, T, size=(batch_size, 2), dtype=np.int64)
        rng = np.random.default_rng()
        samples = rng.standard_normal((batch_size, 2), dtype=np.float32)
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]

        half = num_selected // 2
        indices_r_eq_t = indices[:half]      # make r = t
        indices_t_eq_r = indices[half:]      # make t = r

        r_np[indices_r_eq_t] = t_np[indices_r_eq_t]
        t_np[indices_t_eq_r] = r_np[indices_t_eq_r]

        t = torch.tensor(t_np, device=device, dtype=torch.float32)
        r = torch.tensor(r_np, device=device, dtype=torch.float32)

        return t, r

    def __call__(self, net, inputs, labels=None, augment_pipe=None, init_noise=None):

        batch_size = inputs.shape[0]
        device = inputs.device
        rnd_normal, rnd_normal_r = self.sample_t_r(batch_size, self.T, device)
        rnd_normal_s = rnd_normal + 1.0 / self.T

        # rnd_normal = torch.randn([inputs.shape[0],], device=inputs.device)

        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        sigma_r = (rnd_normal_r * self.P_std + self.P_mean).exp()
        sigma_s = (rnd_normal_s * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(inputs) if augment_pipe is not None else (inputs, None)

        if self.dist == 'Gaussian':
            n = torch.randn_like(y[:, :3]) * sigma[:, None]
            # if y.shape[1] != 3:
            #     c = (torch.rand_like(y[:, 3:]) - 0.5) / np.sqrt(1/12) * sigma[:, None]
            #     n = torch.cat([n, c], dim=1)
        elif self.dist == 'Uniform':
            n = (torch.rand_like(y) - 0.5) / np.sqrt(1/12) * sigma[:, None]
        elif self.dist == 'Sphere':
            n = torch.randn_like(y[:, :3])
            n = torch.nn.functional.normalize(n, dim=1)
            n /= np.sqrt(1/3)
            n = n * sigma[:, None]

        elif self.dist == "Mesh":
            assert init_noise is not None
            n = init_noise * sigma[:, None]
        else:
            raise NotImplementedError

        x_t = y + n
        D_yn = net(x_t, sigma, sigma_r)
        pred1 = net(x_t, sigma, sigma)

        x_s = (sigma_s[:, None] - sigma[:, None]) * (pred1 - D_yn) / sigma[:, None] + x_t
        pred2 = net(x_s, sigma_s, sigma_r)

        tmp = (sigma_s[:, None] * (pred1 - D_yn) - sigma[:, None] * (pred1 - pred2)) / (sigma_s[:, None] * (sigma_s[:, None] - sigma[:, None]))
        u_tgt = y + tmp * torch.maximum(sigma_r[:, None] - sigma_s[:, None], torch.zeros_like(sigma_s[:, None]))

        loss = adaptive_l2_loss((D_yn - stopgrad(u_tgt)))
        # loss = weight[:, None] * ((D_yn - u_tgt) ** 2)
        # loss = ((D_yn - y) ** 2)
        # print("testtest")
        return loss.mean()