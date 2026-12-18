from functools import wraps

import numpy as np

import math

import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, repeat
from timm.models.layers import DropPath
from .loss import stopgrad, adaptive_l2_loss
from functools import partial

def cdist2(x, y):
    # |x_i - y_j|_2^2 = <x_i - y_j, x_i - y_j> = <x_i, x_i> + <y_j, y_j> - 2*<x_i, y_j>
    x_sq_norm = x.pow(2).sum(dim=-1, keepdim=True)
    y_sq_norm = y.pow(2).sum(dim=-1)
    x_dot_y = x @ y.transpose(-1,-2)
    sq_dist = x_sq_norm + y_sq_norm.unsqueeze(dim=-2) - 2*x_dot_y
    # For numerical issues
    sq_dist.clamp_(min=0.0)
    return torch.sqrt(sq_dist)

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def cache_fn(f):
    cache = None
    @wraps(f)
    def cached_fn(*args, _cache = True, **kwargs):
        if not _cache:
            return f(*args, **kwargs)
        nonlocal cache
        if cache is not None:
            return cache
        cache = f(*args, **kwargs)
        return cache
    return cached_fn

class PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim = None, modulated=False):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if exists(context_dim) else None

        self.modulated = modulated
        if self.modulated:
            self.gamma = nn.Linear(dim, dim, bias=False)
            self.beta = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.beta.weight)
            # nn.init.normal_(self.gamma.weight, mean=0.0, std=0.01)
            # nn.init.normal_(self.beta.weight, mean=0.0, std=0.01)

    def forward(self, x, **kwargs):
        x = self.norm(x)

        if self.modulated:
            label = kwargs.pop('label')
            gamma = self.gamma(label) # b 1 c
            beta = self.beta(label) # b 1 c
            x = (1 + gamma) * x + beta

        if exists(self.norm_context):
            context = kwargs['context']
            normed_context = self.norm_context(context)
            kwargs.update(context = normed_context)

        return self.fn(x, **kwargs)

class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return x * F.gelu(gates)

class FeedForward(nn.Module):
    def __init__(self, dim, mult = 4, drop_path_rate = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Linear(dim * mult, dim)
        )

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x):
        return self.drop_path(self.net(x))

class Attention(nn.Module):
    def __init__(self, query_dim, context_dim = None, heads = 8, dim_head = 64, drop_path_rate = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)
        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias = False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias = False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x, context = None, mask = None, attn_mask=None, print = False):
        
        h = self.heads

        q = self.to_q(x)
        
        
        context = default(context, x)
        k, v = self.to_kv(context).chunk(2, dim = -1)
            
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h = h), (q, k, v))
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h = h)
            sim.masked_fill_(~mask, max_neg_value)

        if exists(attn_mask):
            # attn_mask = rearrange(attn_mask, 'b i j -> b 1 i j')
            attn_mask = repeat(attn_mask, 'i j -> (b h) i j', b=x.shape[0], h = h)
            sim.masked_fill_(~attn_mask, -torch.finfo(sim.dtype).max)
            

        # attention, what we cannot get enough of
        attn = sim.softmax(dim = -1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h = h)
            
        return self.drop_path(self.to_out(out))


class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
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

        self.mlp = nn.Linear(self.embedding_dim+3, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings
    
    def forward(self, input):
        # input: B x N x 3
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2)) # B x N x C
        return embed


class FourierEmbedding(nn.Module):
    def __init__(self, num_channels, nfreq=256):
        super().__init__()
        dim = num_channels
        self.mlp = nn.Sequential(nn.Linear(nfreq, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.nfreq = nfreq

        nn.init.normal_(self.mlp[0].weight, std=0.001)
        nn.init.normal_(self.mlp[2].weight, std=0.001)

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half_dim, dtype=torch.float32)
            / half_dim
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t = t*1000
        t_freq = self.timestep_embedding(t, self.nfreq)
        t_emb = self.mlp(t_freq)
        return t_emb
    

class NetworkCondition(nn.Module):
    def __init__(
        self,
        *,
        dim=512,
        depth=4,
        heads=8, 
        dim_head=64,
        function_dim=1,
        all_catogary_num = 10
    ):
        super().__init__()

        heads = dim // dim_head
            
        self.map_noise = FourierEmbedding(num_channels=dim)

        self.layers = nn.ModuleList([])
        
        get_latent_attn = lambda: PreNorm(dim, Attention(dim, dim, heads = heads, dim_head = dim_head), context_dim = dim)
        get_latent_ff = lambda: PreNorm(dim, FeedForward(dim))
        get_latent_attn, get_latent_ff = map(cache_fn, (get_latent_attn, get_latent_ff))

        self.depth = depth

        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, dim, heads = heads, dim_head = dim_head), context_dim = dim),
                PreNorm(dim, FeedForward(dim)),
                nn.ModuleList([
                    nn.ModuleList([
                        PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head), modulated=True),
                        PreNorm(dim, FeedForward(dim), modulated=True),
                    ]) for _ in range(1)
                ])
            ]))


        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads = 1, dim_head = dim), context_dim = dim),
            None
        ])        
        
        self.to_output = PreNorm(dim, nn.Linear(dim, 1), modulated=True)


        self.latent = nn.Embedding(512, dim)

        self.point_embed = PointEmbed(dim=dim)

        self.value_embed = nn.Linear(function_dim, dim)

        self.cond_token = nn.Embedding(1, dim)

        self.condition = nn.Embedding(all_catogary_num, dim)
    
    def forward_features(self, context_points, context_values, t_embeddings, r_embeddings, cond, point_cond):
        # context_points: b n 3
        # context_values: b n 1
        # alpha: b

        context = self.point_embed(context_points) + self.value_embed(context_values)#.squeeze(-1))
        point_cond = self.point_embed(point_cond)

        context = torch.split(context, context.shape[1]//self.depth, dim=1)
                
        x = repeat(self.latent.weight, 'n c -> b n c', b=t_embeddings.shape[0])
        time_embedding = t_embeddings + r_embeddings
        for i, (cross_attn, cross_ff, layers) in enumerate(self.layers):
            
            # if cond is None:
            #     c = context[i]
            # else:
            #     c = torch.cat([context[i], cond + self.cond_token.weight[None]], dim=1)
            c = context[i]
            c = torch.cat([c, point_cond + self.cond_token.weight[None, :, :]], dim=1)
            #c = torch.cat([c, point_cond], dim=1)
            x = cross_attn(x, context=c) + x
            x = cross_ff(x) + x


            for self_attn, self_ff in layers:
                x = self_attn(x, label=time_embedding) + x
                x = self_ff(x, label=time_embedding) + x
        return x
    
    def decode(self, queries, x, t_embeddings,r_embeddings):
        queries = self.point_embed(queries)

        ####
        cross_attn, cross_ff = self.cross_attend_blocks
        time_embedding = t_embeddings + r_embeddings
        o = cross_attn(queries, context = x, mask = None, print = True)# + queries_embeddings
        o = self.to_output(o, label=time_embedding)#.squeeze(-1)
        return o
                
    def real_forward(self, context_points, context_values, query_points, t ,r, cond, point_cond):
        t_embeddings = self.map_noise(t)[:, None]
        r_embeddings = self.map_noise(r)[:, None]
        x = self.forward_features(context_points, context_values, t_embeddings,r_embeddings, cond, point_cond)
        pred = self.decode(query_points, x,t_embeddings,r_embeddings)
        return pred
    
    # def forward(
    #         self, context_points, context_xt_value, query_points, 
    #         context_target_u, query_target_u , t, r, categories, use_meanflow = False
    #     ):
    @torch.no_grad()
    def init(self, x_i, grid, queries, blocks=1):
        return F.grid_sample(grid, queries[:, :, None, None], align_corners=False).squeeze(-1).squeeze(-1).squeeze(1)

    def sample_t_r(self, batch_size, device,flow_ratio):
        """mu, sigma = -0.4, 1.0
        normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
        samples =  1 - 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid
        t_np = np.minimum(samples[:, 0], samples[:, 1])
        r_np = np.maximum(samples[:, 0], samples[:, 1])
        num_selected = int(flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]
        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)"""

        samples = np.random.rand(batch_size, 2).astype(np.float32)
        t_np = np.minimum(samples[:, 0], samples[:, 1])*0.98
        r_np = np.maximum(samples[:, 0], samples[:, 1])*0.98
        #t_np = r_np
        num_selected = int(flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        #r_np[indices] = t_np[indices]
        half = num_selected // 2
        indices_r_eq_t = indices[:half]
        r_np[indices_r_eq_t] = t_np[indices_r_eq_t]
        indices_t_eq_r = indices[half:]
        t_np[indices_t_eq_r] = r_np[indices_t_eq_r]
        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r

    def forward(
            self,context_points, context_values, query_points, query_values,pc,  categories , k, flow_ratio
        ):  
        query_points = torch.cat([pc, query_points], dim=1)
        query_values = torch.cat([torch.zeros_like(pc[:, :, 0]), query_values], dim=1)
        B, _, _, device = *context_points.shape, context_points.device
        cond = self.condition(categories)[:, None]
        #write_to_vtk(pos=query_points[0].detach().cpu().numpy(),scalar_data={"sdf": query_values[0].detach().cpu().numpy()},vector_data={},file_path=f"./test_query{k}.vtu",dim=3)
        #write_to_vtk(pos=context_points[0].detach().cpu().numpy(),scalar_data={"sdf": context_values[0].detach().cpu().numpy()},vector_data={},file_path=f"./test_context{k}.vtu",dim=3)
        M = 2048
        x_i = torch.rand(B, M, 3).to(device) * 2 - 1
        s_i = torch.randn(B, 1, 64, 64, 64).to(device)    
        t,r = self.sample_t_r(B, query_points.device, flow_ratio)
        context_t = t[:, None] * context_values + (1-t[:, None]) * self.init(x_i, s_i, context_points, blocks=4096)

        idx = torch.randint(0, pc.shape[1], (pc.shape[0], 64), device=pc.device)
        pc_sampled = torch.gather(pc, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).to(pc.device)
        model_partial = partial(
            self.real_forward, 
            context_points = context_points, 
            query_points = query_points,
            cond = cond,
            point_cond = pc_sampled
        )
        jvp_args = (
            lambda x, t, r: model_partial(context_values = x, t=t, r=r),
            (context_t[:, :, None], t, r),
            (context_values[:, :, None] - context_t[:, :, None],  1- t, torch.zeros_like(r)),
        )  
        model_out, dudt = torch.func.jvp(*jvp_args)
        model_out, dudt = model_out.squeeze(-1), dudt.squeeze(-1)
        u_tgt = query_values + (r[:,None]-t[:,None])/(1-r[:,None]) * dudt
        # model_out = model_partial(context_values = context_t[:, :, None], t=t, r=r).squeeze(-1)
        # u_tgt = query_values
        loss = adaptive_l2_loss(model_out - stopgrad(u_tgt))#((model_out - stopgrad(u_tgt)) ** 2).mean() #
        mse_loss = (stopgrad(model_out - stopgrad(u_tgt)) ** 2).mean() 
        return loss,mse_loss



    