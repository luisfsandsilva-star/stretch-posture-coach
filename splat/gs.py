"""A compact CPU 3-D Gaussian Splatting implementation in PyTorch (Kerbl et al., 2023).

Gaussians: mean, log-scale (3), rotation quaternion, opacity logit, RGB logit (view-independent colour, the
degree-0 term of the usual spherical harmonics). Rendering: EWA projection of each 3-D covariance to the image,
binning into tiles, the K front-most Gaussians per tile by depth, and front-to-back alpha compositing - the same
image formation as the CUDA rasterizer, written with batched tensor ops so autograd provides the gradients.
"""

import math

import torch

C0 = 0.28209479177387814


def quat_to_rot(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(-1, 3, 3)


class Gaussians(torch.nn.Module):
    def __init__(self, P, C, scale):
        super().__init__()
        n = len(P)
        self.means = torch.nn.Parameter(torch.as_tensor(P, dtype=torch.float32))
        self.log_scales = torch.nn.Parameter(
            torch.log(torch.as_tensor(scale, dtype=torch.float32))[:, None].repeat(1, 3)
        )
        q = torch.zeros(n, 4)
        q[:, 0] = 1
        self.quats = torch.nn.Parameter(q)
        self.opacity = torch.nn.Parameter(torch.full((n,), math.log(0.5 / 0.5)))
        c = torch.as_tensor(C, dtype=torch.float32).clamp(0.02, 0.98)
        self.colors = torch.nn.Parameter(torch.log(c / (1 - c)))

    def keep(self, m):
        for name in ("means", "log_scales", "quats", "opacity", "colors"):
            setattr(self, name, torch.nn.Parameter(getattr(self, name).data[m].clone()))


def project(g, K, Tcw, H, W):
    R, t = Tcw[:3, :3], Tcw[:3, 3]
    pc = g.means @ R.T + t
    z = pc[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    with torch.no_grad():
        u0 = fx * pc[:, 0] / z.clamp(min=1e-3) + cx
        v0 = fy * pc[:, 1] / z.clamp(min=1e-3) + cy
        vis = (z > 0.2) & (u0 > -0.5 * W) & (u0 < 1.5 * W) & (v0 > -0.5 * H) & (v0 < 1.5 * H)
        idx = vis.nonzero().squeeze(1)
    pc = pc[idx]
    z = pc[:, 2]
    x, y = pc[:, 0], pc[:, 1]
    S = torch.exp(g.log_scales[idx]).clamp(max=1.5)
    Rq = quat_to_rot(g.quats[idx])
    M = Rq * S[:, None, :]
    Sig = M @ M.transpose(1, 2)
    J = torch.zeros(len(idx), 2, 3)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * x / z**2
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * y / z**2
    T = J @ R
    cov = T @ Sig @ T.transpose(1, 2)
    a = cov[:, 0, 0] + 0.3
    b = cov[:, 0, 1]
    c = cov[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp(min=1e-8)
    conic = torch.stack([c / det, -b / det, a / det], -1)
    u = fx * x / z + cx
    v = fy * y / z + cy
    with torch.no_grad():
        lam = 0.5 * (a + c) + torch.sqrt((0.25 * (a - c) ** 2 + b * b).clamp(min=0))
        r = (3.0 * torch.sqrt(lam)).clamp(max=0.75 * max(H, W))
    return idx, u, v, z, conic, r


def render(g, K, Tcw, H, W, bg=None, tile=16, kmax=128, return_stats=False):
    idx, u, v, z, conic, r = project(g, K, Tcw, H, W)
    op = torch.sigmoid(g.opacity[idx])
    col = torch.sigmoid(g.colors[idx])
    TX, TY = math.ceil(W / tile), math.ceil(H / tile)
    with torch.no_grad():
        on = (u + r > 0) & (u - r < W) & (v + r > 0) & (v - r < H) & (r > 0.3)
        tx0 = ((u - r) / tile).floor().clamp(0, TX - 1).long()
        tx1 = ((u + r) / tile).floor().clamp(0, TX - 1).long()
        ty0 = ((v - r) / tile).floor().clamp(0, TY - 1).long()
        ty1 = ((v + r) / tile).floor().clamp(0, TY - 1).long()
        gw = (tx1 - tx0 + 1) * on
        gh = (ty1 - ty0 + 1) * on
        cnt = gw * gh
        gid = torch.repeat_interleave(torch.arange(len(idx)), cnt)
        start = torch.cumsum(cnt, 0) - cnt
        k = torch.arange(len(gid)) - torch.repeat_interleave(start, cnt)
        wg = gw[gid].clamp(min=1)
        tid = (ty0[gid] + k // wg) * TX + (tx0[gid] + k % wg)
        key = tid.double() * 1e4 + z.detach()[gid].double().clamp(max=9e3)
        order = torch.argsort(key)
        tid, gid = tid[order], gid[order]
        first = torch.searchsorted(tid, torch.arange(TX * TY))
        rank = torch.arange(len(tid)) - first[tid]
        keep = rank < kmax
        table = torch.full((TX * TY, kmax), len(idx), dtype=torch.long)
        table[tid[keep], rank[keep]] = gid[keep]
        per_tile = torch.bincount(tid, minlength=TX * TY)
    pad = lambda x, val: torch.cat([x, torch.full((1, *x.shape[1:]), val, dtype=x.dtype)])  # noqa: E731
    U = pad(u, -1e4)[table]
    V = pad(v, -1e4)[table]
    Cn = pad(conic, 0.0)[table]
    O = pad(op, 0.0)[table]
    Cl = pad(col, 0.0)[table]
    Z = pad(z, 0.0)[table]
    ys, xs = torch.meshgrid(
        torch.arange(tile, dtype=torch.float32), torch.arange(tile, dtype=torch.float32), indexing="ij"
    )
    ty = (torch.arange(TX * TY) // TX).float()[:, None] * tile + ys.reshape(1, -1) + 0.5
    tx = (torch.arange(TX * TY) % TX).float()[:, None] * tile + xs.reshape(1, -1) + 0.5
    dx = tx[:, None, :] - U[:, :, None]
    dy = ty[:, None, :] - V[:, :, None]
    power = -0.5 * (Cn[..., 0:1] * dx * dx + Cn[..., 2:3] * dy * dy) - Cn[..., 1:2] * dx * dy
    alpha = (O[..., None] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
    alpha = alpha * (alpha > 1 / 255)
    Tm = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], 1), 1)
    w = alpha * Tm
    rgb = torch.einsum("tkp,tkc->tpc", w, Cl)
    acc = w.sum(1)
    dep = torch.einsum("tkp,tk->tp", w, Z)
    if bg is not None:
        rgb = rgb + (1 - acc)[..., None] * bg

    def unt(x, c=None):
        x = x.reshape(TY, TX, tile, tile, *([c] if c else [])).permute(0, 2, 1, 3, *([4] if c else []))
        return x.reshape(TY * tile, TX * tile, *([c] if c else []))[:H, :W]

    out = (unt(rgb, 3), unt(dep), unt(acc))
    if return_stats:
        return out, per_tile
    return out


def ssim(a, b, m=None):
    """a, b: (H, W, 3) in [0, 1]. Gaussian-window SSIM, optional pixel mask."""
    import torch.nn.functional as F

    x = a.permute(2, 0, 1)[None]
    y = b.permute(2, 0, 1)[None]
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5**2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda t: F.conv2d(t, k, padding=5, groups=3)  # noqa: E731
    mx, my = f(x), f(y)
    sx, sy, sxy = f(x * x) - mx**2, f(y * y) - my**2, f(x * y) - mx * my
    C1, C2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx**2 + my**2 + C1) * (sx + sy + C2))
    s = s[0].mean(0)
    return s[m].mean() if m is not None else s.mean()


def save_ply(g, path):
    """Standard 3DGS .ply (viewable in SuperSplat, antimatter15/splat, etc.)."""
    import numpy as np
    from plyfile import PlyData, PlyElement

    xyz = g.means.detach().numpy()
    rgb = torch.sigmoid(g.colors).detach().numpy()
    f_dc = (rgb - 0.5) / C0
    opa = g.opacity.detach().numpy()
    sc = g.log_scales.detach().numpy()
    q = (g.quats / g.quats.norm(dim=-1, keepdim=True)).detach().numpy()
    names = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    arr = np.concatenate([xyz, np.zeros_like(xyz), f_dc, opa[:, None], sc, q], 1).astype(np.float32)
    el = np.empty(len(arr), dtype=[(n, "f4") for n in names])
    for i, n in enumerate(names):
        el[n] = arr[:, i]
    PlyData([PlyElement.describe(el, "vertex")]).write(path)
