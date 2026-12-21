"""CFM with flow matching on geometry distributions (x1-prediction and u-prediction):
(x, t, r) network, discrete (JVP-free) loss and few-step sampler. Time runs from t = 1 (noise) to
t = 0 (data) with x_t = (1 - t) x_data + t noise."""
import numpy as np
import torch

from models_cfm_edm import MLPSkipNet, adaptive_l2_loss, stopgrad


class FMNet(torch.nn.Module):
    """m(x, t, r): the cumulative prediction for the transport from time t to time r."""

    prediction = None       # 'x1' (clean point) or 'u' (velocity), set by the subclasses

    def __init__(self, channels=3, depth=6):
        super().__init__()
        self.model = MLPSkipNet(channels=channels, hid_channels=512, num_layers=depth * 2,
                                time_emb_channels=64, dropout=0.0)

    def forward(self, x, t, r):
        x = x.to(torch.float32)
        t = t.to(torch.float32).reshape(-1, 1)
        r = r.to(torch.float32).reshape(-1, 1)
        return self.model(x, t.flatten(), r.flatten())

    @torch.no_grad()
    def sample(self, batch_seeds, num_steps=18):
        t_steps = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64, device=batch_seeds.device)
        x = batch_seeds.float().to(torch.float64)
        for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
            out = self(x, t_cur, t_next).to(torch.float64)
            if self.prediction == 'x1':
                x = x + (t_next - t_cur) * (x - out) / t_cur
            else:
                x = x + (t_next - t_cur) * out
        return x


class X1FMNet(FMNet):
    prediction = 'x1'


class UFMNet(FMNet):
    prediction = 'u'


class FMLoss:
    """Discrete CFM loss: the time derivative of the network along the instantaneous flow is
    replaced by a finite difference between t and s = t + delta."""

    prediction = None

    def __init__(self, dist='Gaussian', delta=-1e-3):
        self.dist = dist
        self.delta = delta

    def __call__(self, net, inputs, init_noise=None, flow_ratio=0.5):
        t = torch.rand([inputs.shape[0], ], device=inputs.device)
        r = torch.rand([inputs.shape[0], ], device=inputs.device)
        # a fraction flow_ratio of the batch is trained on the instantaneous model (r = t)
        batch_size = inputs.shape[0]
        indices = np.random.permutation(batch_size)[:int(flow_ratio * batch_size)]
        r[indices] = t[indices]
        t, r = torch.maximum(t, r), torch.minimum(t, r)
        delta = self.delta
        s = t + delta

        y = inputs
        x_t = y * (1 - t[:, None]) + torch.randn_like(y[:, :3]) * t[:, None]

        pred1 = net(x_t, t, r)
        curr_pred = net(x_t, t, t)
        gap = torch.minimum(r[:, None] - s[:, None], torch.zeros_like(s[:, None]))
        if self.prediction == 'x1':
            t_c = torch.clamp(t[:, None], min=0.02)
            x_s = delta * (x_t - curr_pred) / torch.clamp(t[:, None], min=0.01) + x_t
            pred2 = net(stopgrad(x_s), s, r)
            u_tgt = y / t_c + gap * (pred2 - pred1) / delta / t_c
            loss = adaptive_l2_loss((pred1 / t_c - stopgrad(u_tgt)) ** 2)
        else:
            x_s = delta * curr_pred + x_t
            pred2 = net(stopgrad(x_s), s, r)
            u_tgt = y + gap * (pred2 - pred1) / delta
            loss = adaptive_l2_loss((pred1 - stopgrad(u_tgt)) ** 2)
        return loss.mean()


class X1FMLoss(FMLoss):
    prediction = 'x1'


class UFMLoss(FMLoss):
    prediction = 'u'
