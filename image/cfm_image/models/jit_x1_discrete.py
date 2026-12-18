"""JiT with the x1-prediction CFM loss in its discrete (JVP-free) form.

Same network as `jit_x1.py`; the derivative along the flow is replaced by a difference
between two network evaluations at t and s = t + 1 / time_steps.
"""
import torch

from ..utils import adaptive_l2_loss, stopgrad
from .jit_x1 import Uncond_JiT_FM


class Uncond_JiT_DFM(Uncond_JiT_FM):
    def forward_fm_mean(self, x, t, r, target, beta_weight, time_steps):
        _t = t.view(-1,1,1,1)
        _r = r.view(-1,1,1,1)
        delta_t = 1.0/time_steps
        s = t+delta_t
        _s = s.view(-1,1,1,1)
        x_s = (self.real_forward(x, t, t) - x)/(1-_t) * delta_t + x
        pred1 = self.real_forward(x, t, r)
        pred2 = self.real_forward(x_s, s, r)
        u_tgt = (pred2 - pred1)/delta_t * (1-_t)/(1-_r) * torch.clamp(_r - _s, min=0.0)+ target

        loss = adaptive_l2_loss((pred1 - stopgrad(u_tgt)),beta = beta_weight)
        mse_loss = (stopgrad((stopgrad(pred1) - stopgrad(u_tgt))) ** 2).mean()
        return loss,mse_loss

    def forward(self, x, ts, tr, target, beta_weight, mean=False, time_steps=1000):
        ts = ts.squeeze(1)
        tr = tr.squeeze(1)
        if mean == True:
            return self.forward_fm_mean(x, ts, tr, target, beta_weight, time_steps)
        else:
            return self.forward_fm(x, ts, tr, target, beta_weight)


def Uncond_JiT_DFM_B_16(**kwargs):
    return Uncond_JiT_DFM(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, patch_size=16, **kwargs)


Uncond_JiT_DFM_models = {
    'JiT-B/16': Uncond_JiT_DFM_B_16,
}
