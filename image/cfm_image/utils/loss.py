import torch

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
    return (stopgrad(w) * loss).mean()
