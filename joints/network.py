"""The network D(x_t, t, r). A PVCNN encodes the reference points, and a point-wise DiT conditioned on the PVCNN
features, t and r predicts the transformed points."""
import math

import torch
import torch.nn as nn
from timm.models.vision_transformer import Attention as SelfAttention
from timm.models.vision_transformer import Mlp

from point_ops import (ball_query, devoxelize, farthest_point_sample, gather_points, interpolate_nearest3,
                       voxel_coordinates, voxelize)


def init_normal(linear, std=0.01):
    nn.init.normal_(linear.weight, std=std)
    nn.init.zeros_(linear.bias)


class SharedMLP(nn.Module):
    def __init__(self, in_channels, out_channels, conv=nn.Conv1d):
        super().__init__()
        layers = []
        for c in out_channels:
            layers += [conv(in_channels, c, 1), nn.GroupNorm(8, c), nn.SiLU()]
            in_channels = c
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class GlobalAttention(nn.Module):
    def __init__(self, channels, conv):
        super().__init__()
        self.q, self.k, self.v, self.out = (conv(channels, channels, 1) for _ in range(4))
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x):
        q, k, v = self.q(x).flatten(2), self.k(x).flatten(2), self.v(x).flatten(2)
        w = torch.softmax(q.transpose(1, 2) @ k, dim=-1)
        h = self.out((v @ w.transpose(1, 2)).view_as(x))
        return nn.functional.silu(self.norm(h + x))


class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(channels, channels // reduction, bias=False), nn.ReLU(),
                                nn.Linear(channels // reduction, channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3, 4)))[:, :, None, None, None]


class PVConv(nn.Module):
    """Point-voxel convolution, the sum of a voxel part with two 3D convolutions and a point-wise part."""

    def __init__(self, in_channels, out_channels, resolution, attention=False, dropout=0.1):
        super().__init__()
        self.r = resolution
        self.voxel_layers = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv3d(out_channels, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels),
            GlobalAttention(out_channels, nn.Conv3d) if attention else nn.SiLU(),
            SqueezeExcite(out_channels))
        self.point_features = SharedMLP(in_channels, [out_channels])

    def forward(self, features, coords):
        vox = voxel_coordinates(coords, self.r)
        grid = self.voxel_layers(voxelize(features, vox, self.r))
        return devoxelize(grid, vox, self.r) + self.point_features(features)


class SetAbstraction(nn.Module):
    def __init__(self, num_centers, radius, num_neighbors, in_channels, out_channels):
        super().__init__()
        self.num_centers, self.radius, self.num_neighbors = num_centers, radius, num_neighbors
        self.mlps = nn.ModuleList([SharedMLP(in_channels + 3, out_channels, nn.Conv2d)])

    def forward(self, features, coords):
        centers = farthest_point_sample(coords, self.num_centers)
        idx = ball_query(centers, coords, self.radius, self.num_neighbors)
        local = gather_points(coords, idx) - centers[..., None]
        return self.mlps[0](torch.cat([local, gather_points(features, idx)], dim=1)).amax(-1), centers


class FeaturePropagation(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.mlp = SharedMLP(in_channels, out_channels)

    def forward(self, coords, centers, center_features, skip):
        return self.mlp(torch.cat([interpolate_nearest3(coords, centers, center_features), skip], dim=1))


class PVCNN(nn.Module):
    """Computes a feature for each reference point, conditioned on t and r."""

    def __init__(self, out_channels, embed_dim=64, dropout=0.1):
        super().__init__()
        self.embed_dim = e = embed_dim
        self.sa_layers = nn.ModuleList([
            nn.ModuleList([PVConv(3, 32, 32, dropout=dropout), PVConv(32, 32, 32, dropout=dropout),
                           SetAbstraction(1024, 0.1, 32, 32, [32, 64])]),
            nn.ModuleList([PVConv(64 + e, 64, 16, attention=True, dropout=dropout),
                           SetAbstraction(256, 0.2, 32, 64, [64, 128])])])
        self.global_att = GlobalAttention(128, nn.Conv1d)
        self.fp_layers = nn.ModuleList([
            nn.ModuleList([FeaturePropagation(128 + e + 64, [256, 128]),
                           PVConv(128, 128, 16, dropout=dropout), PVConv(128, 128, 16, dropout=dropout)]),
            nn.ModuleList([FeaturePropagation(128 + e, [128, 128, 64]),
                           PVConv(64, 64, 32, dropout=dropout), PVConv(64, 64, 32, dropout=dropout)])])
        self.classifier = nn.Sequential(SharedMLP(64, [128]), nn.Dropout(dropout), nn.Conv1d(128, out_channels, 1))
        self.fc_t1, self.fc_t2 = nn.Linear(e, e), nn.Linear(e, e)
        self.fc_t1_r, self.fc_t2_r = nn.Linear(e, e), nn.Linear(e, e)
        for linear in (self.fc_t1, self.fc_t2, self.fc_t1_r, self.fc_t2_r):
            init_normal(linear)

    def time_features(self, t):
        half = self.embed_dim // 2
        freqs = torch.exp(-math.log(10000) / (half - 1) * torch.arange(half, dtype=torch.float64, device=t.device)).float()
        args = t[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=1)

    def forward(self, ref, t, r):
        act = nn.functional.leaky_relu
        emb = (self.fc_t2(act(self.fc_t1(self.time_features(t)), 0.1))
               + self.fc_t2_r(act(self.fc_t1_r(self.time_features(r)), 0.1))) / 2

        def with_time(x):
            return torch.cat([x, emb[:, :, None].expand(-1, -1, x.shape[2])], dim=1)

        (conv1, conv2, sa1), (conv3, sa2) = self.sa_layers
        x1, c1 = sa1(conv2(conv1(ref, ref), ref), ref)
        x2, c2 = sa2(conv3(with_time(x1), c1), c1)
        x = self.global_att(x2)
        (fp1, conv4, conv5), (fp2, conv6, conv7) = self.fp_layers
        x = conv5(conv4(fp1(c1, c2, with_time(x), x1), c1), c1)
        x = conv7(conv6(fp2(ref, c1, with_time(x), ref[:, :0]), ref), ref)
        return self.classifier(x)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class TimestepEmbedder(nn.Module):
    def __init__(self, dim, num_freqs=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(num_freqs, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.num_freqs = num_freqs

    def forward(self, t):
        half = self.num_freqs // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([args.cos(), args.sin()], dim=-1))


class LabelEmbedder(nn.Module):
    """Embeds the category. The last entry of the table represents a dropped label."""

    def __init__(self, num_classes, dim):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, dim)

    def forward(self, labels):
        return self.embedding_table(labels)


class PointEmbed(nn.Module):
    def __init__(self, dim, num_freqs=8):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_freqs) * math.pi
        self.register_buffer("basis", torch.block_diag(freqs, freqs, freqs))
        self.mlp = nn.Linear(6 * num_freqs + 3, dim)

    def forward(self, x):
        proj = x @ self.basis
        return self.mlp(torch.cat([proj.sin(), proj.cos(), x], dim=-1))


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(dim, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=dim * mlp_ratio, act_layer=nn.GELU)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate1[:, None] * self.attn(modulate(self.norm1(x), shift1, scale1))
        return x + gate2[:, None] * self.mlp(modulate(self.norm2(x), shift2, scale2))


class FinalLayer(nn.Module):
    def __init__(self, dim, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class PointDiT(nn.Module):
    def __init__(self, dim, depth, num_heads, num_classes):
        super().__init__()
        self.pos_embd = PointEmbed(dim)
        self.t_embedder = TimestepEmbedder(dim)
        self.r_embedder = TimestepEmbedder(dim)
        self.y_embedder = LabelEmbedder(num_classes, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, num_heads) for _ in range(depth)])
        self.final_layer = FinalLayer(dim, 3)
        self.initialize_weights()

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.01)
        for embedder in (self.t_embedder, self.r_embedder):
            init_normal(embedder.mlp[0])
            init_normal(embedder.mlp[2])
        for linear in [b.adaLN_modulation[-1] for b in self.blocks] + [self.final_layer.adaLN_modulation[-1],
                                                                       self.final_layer.linear]:
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, x, cond, t, r, labels):
        """Maps the points x [B, 3, N] and the condition cond [B, dim, N] to points [B, 3, N]."""
        h = self.pos_embd(x.transpose(1, 2)) + cond.transpose(1, 2)
        c = (self.t_embedder(t) + self.r_embedder(r)) / 2 + self.y_embedder(labels)
        for block in self.blocks:
            h = block(h, c)
        return self.final_layer(h, c).transpose(1, 2)


class JointNet(nn.Module):
    def __init__(self, dim=512, depth=8, num_heads=8, num_classes=55, label_dropout=0.1, embed_dim=64, dropout=0.1):
        super().__init__()
        self.num_classes, self.label_dropout = num_classes, label_dropout
        self.pvcnn = PVCNN(dim, embed_dim, dropout)
        self.dit = PointDiT(dim, depth, num_heads, num_classes)

    def labels(self, batch_size, device):
        """Returns category 0 for every shape. In training mode a label is dropped with probability label_dropout."""
        labels = torch.zeros(batch_size, dtype=torch.long, device=device)
        if self.training:
            labels[torch.rand(batch_size, device=device) < self.label_dropout] = self.num_classes
        return labels

    def forward(self, x, ref, t, r):
        return self.dit(x, self.pvcnn(ref, t, r), t, r, self.labels(len(x), x.device))
