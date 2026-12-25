"""Point-cloud operations of the PVCNN encoder. Coordinates and features have shape [B, C, N]."""
import torch


def gather_points(x, idx):
    """Returns the entries of x [B, C, N] at the point indices idx [B, ...] as a tensor [B, C, ...]."""
    B, C = x.shape[:2]
    out = torch.gather(x, 2, idx.reshape(B, 1, -1).expand(-1, C, -1))
    return out.view(B, C, *idx.shape[1:])


@torch.no_grad()
def farthest_point_sample(coords, num):
    """Returns the coordinates [B, 3, num] of `num` points chosen by farthest-point sampling, starting at the first
    point."""
    B, _, N = coords.shape
    batch = torch.arange(B, device=coords.device)
    idx = torch.zeros(B, num, dtype=torch.long, device=coords.device)
    dist = torch.full((B, N), 1e38, device=coords.device)
    for j in range(1, num):
        last = coords[batch, :, idx[:, j - 1]]
        dist = torch.minimum(dist, ((coords - last[:, :, None]) ** 2).sum(1))
        idx[:, j] = dist.argmax(1)
    return gather_points(coords, idx)


def squared_distance(a, b):
    """Returns the squared distances [B, M, N] between the points a [B, 3, M] and b [B, 3, N]."""
    return ((a[:, :, :, None] - b[:, :, None, :]) ** 2).sum(1)


@torch.no_grad()
def ball_query(centers, coords, radius, num):
    """Returns the indices [B, M, num] of the first `num` points within `radius` of each center. If a center has fewer
    neighbours, the index of its first neighbour fills the remaining entries."""
    N = coords.shape[2]
    order = torch.arange(N, device=coords.device)
    inside = squared_distance(centers, coords) < radius ** 2
    idx = torch.where(inside, order, N).topk(num, dim=-1, largest=False, sorted=True).values
    return torch.where(idx < N, idx, idx[..., :1])


def interpolate_nearest3(coords, centers, features):
    """Interpolates the features [B, C, M] of the centers at `coords` [B, 3, N] from the three nearest centers, weighted
    by the inverse squared distance."""
    with torch.no_grad():
        dist, idx = squared_distance(coords, centers).topk(3, dim=-1, largest=False, sorted=True)
        w = 1.0 / dist.clamp(min=1e-10)
        w = w / w.sum(-1, keepdim=True)
    return (gather_points(features, idx) * w[:, None]).sum(-1)


def voxel_coordinates(coords, r):
    """Centers the points, scales them into a sphere and returns their continuous coordinates in a voxel grid of
    resolution r."""
    coords = coords.detach()
    coords = coords - coords.mean(2, keepdim=True)
    scale = coords.norm(dim=1, keepdim=True).amax(2, keepdim=True) * 2.0
    return ((coords / scale + 0.5) * r).clamp(0, r - 1)


def voxelize(features, vox, r):
    """Returns the mean feature [B, C, r, r, r] of the points in each voxel."""
    B, C, N = features.shape
    v = vox.round().long()
    idx = (v[:, 0] * r + v[:, 1]) * r + v[:, 2]
    count = torch.zeros(B, r ** 3, device=features.device).scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))
    total = features.new_zeros(B, C, r ** 3).scatter_add(2, idx[:, None].expand(-1, C, -1), features)
    return (total / count.clamp(min=1)[:, None]).view(B, C, r, r, r)


def devoxelize(grid, vox, r):
    """Interpolates a voxel grid [B, C, r, r, r] trilinearly at the points and returns [B, C, N]."""
    flat = grid.flatten(2)
    lo = vox.floor()
    frac = vox - lo
    lo = lo.long()
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w, corner = 1.0, []
                for axis, d in enumerate((dx, dy, dz)):
                    w = w * (frac[:, axis] if d else 1.0 - frac[:, axis])
                    corner.append((lo[:, axis] + d).clamp(max=r - 1))
                idx = (corner[0] * r + corner[1]) * r + corner[2]
                out = out + gather_points(flat, idx) * w[:, None]
    return out
