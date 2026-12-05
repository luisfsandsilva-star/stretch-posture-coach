"""Train the merged scene in resumable chunks:  python train.py --minutes 9 [--eval]

Every 12th view is held out for testing. Loss on unmasked pixels: 0.8 L1 + 0.2 (1 - SSIM) + 0.2 L1 on sensor depth
(< 5 m). Adam with the learning rates of the original 3DGS; Gaussians with opacity < 0.02 are pruned every 500
iterations. Adaptive densification (clone/split) is left out: the dense RGB-D initialization replaces it."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gs import Gaussians, render, save_ply, ssim

torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 2)))
ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, required=True)
ap.add_argument("--minutes", type=float, default=9.0)
ap.add_argument("--eval", action="store_true")
ap.add_argument("--max-iters", type=int, default=6000)
a = ap.parse_args()
os.chdir(a.work)  # data.npz in, ckpt.pt / scene.ply / test_psnr.json out

d = np.load("data.npz")
I = torch.tensor(d["imgs"]).float() / 255.0
M = torch.tensor(d["masks"])
D = torch.tensor(d["depths"]).float()
Ks = torch.tensor(d["Ks"]).float()
Ps = torch.tensor(d["poses"]).float()
N = len(I)
test = list(range(0, N, 12))
train = [i for i in range(N) if i not in test]
H, W = I.shape[1:3]

ck = "ckpt.pt"
if os.path.exists(ck):
    st = torch.load(ck, weights_only=False)
    g = Gaussians(np.zeros((st["n"], 3)), np.full((st["n"], 3), 0.5), np.full(st["n"], 0.05))
    g.load_state_dict(st["g"])
    it0, hist = st["it"], st["hist"]
else:
    P, C = d["init_P"], d["init_C"]
    dist, _ = cKDTree(P).query(P, k=4)
    g = Gaussians(P, C, np.clip(0.6 * dist[:, 1:].mean(1), 0.004, 0.08))
    it0, hist = 0, {"loss": [], "test": []}
extent = float(np.linalg.norm(d["init_P"].max(0) - d["init_P"].min(0)))


def make_opt(g):
    return torch.optim.Adam(
        [
            {"params": [g.means], "lr": 1.6e-4 * extent * 0.1},
            {"params": [g.log_scales], "lr": 5e-3},
            {"params": [g.quats], "lr": 1e-3},
            {"params": [g.opacity], "lr": 2.5e-2},
            {"params": [g.colors], "lr": 1e-2},
        ],
        eps=1e-15,
    )


with torch.no_grad():  # no oversized splats (they blur and pull depth forward; no densification resets them)
    big = torch.exp(g.log_scales).max(1).values > 0.25
if big.any():
    g.keep(~big)
    print(f"pruned {big.sum().item()} oversized gaussians", flush=True)
opt = make_opt(g)
# (optimizer state is not restored: the learning rates were lowered for the final iterations)
# per-image exposure (auto-exposure differs between frames and sessions): gain and bias per channel, training only
expo = torch.nn.Parameter(st["expo"] if os.path.exists(ck) and "expo" in st else torch.zeros(N, 6))
opt_e = torch.optim.Adam([expo], lr=2e-3)
bg = torch.tensor([0.5, 0.5, 0.5])


def evaluate():
    ps = []
    with torch.no_grad():
        for i in test:
            rgb, _, _ = render(g, Ks[i], Ps[i], H, W, bg=bg, tile=8)
            m = ~M[i]
            mse = ((rgb - I[i]) ** 2)[m].mean().item()
            ps.append(10 * math.log10(1.0 / max(mse, 1e-10)))
    return float(np.mean(ps)), float(np.median(ps))


if a.eval or it0 == 0:
    p = evaluate()
    print(
        f"iter {it0}: test PSNR mean {p[0]:.2f} dB, median {p[1]:.2f} dB ({len(test)} views, {len(g.means)} gaussians)",
        flush=True,
    )
    hist["test"].append([it0, *p])
    if a.eval:
        raise SystemExit

t0 = time.time()
rng = np.random.default_rng(it0)
it = it0
while time.time() - t0 < a.minutes * 60 and it < a.max_iters:
    i = int(rng.choice(train))
    rgb, dep, acc = render(g, Ks[i], Ps[i], H, W, bg=bg, tile=8)
    rgb = rgb * (1 + expo[i, :3]) + expo[i, 3:]
    m = ~M[i]
    l1 = (rgb - I[i]).abs()[m].mean()
    ls = 1 - ssim(rgb, I[i], m)
    dv = m & (D[i] > 0.2) & (D[i] < 5.0)
    ld = (dep - D[i]).abs()[dv].mean() if dv.any() else torch.zeros(())
    loss = 0.8 * l1 + 0.2 * ls + 0.2 * ld
    opt.zero_grad(set_to_none=True)
    opt_e.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    opt_e.step()
    with torch.no_grad():
        g.log_scales.clamp_(max=math.log(0.12))
    it += 1
    hist["loss"].append([it, l1.item(), ls.item(), ld.item()])
    if it % 100 == 0:
        L = np.array(hist["loss"][-100:])
        print(
            f"iter {it}: L1 {L[:, 1].mean():.4f}  1-SSIM {L[:, 2].mean():.4f}  depth {L[:, 3].mean():.3f} m  "
            f"({(time.time() - t0) / (it - it0):.2f} s/it, {len(g.means)} gaussians)",
            flush=True,
        )
    if it % 500 == 0:
        with torch.no_grad():
            keep = torch.sigmoid(g.opacity) > 0.02
        if (~keep).sum() > 0:
            g.keep(keep)
            opt = make_opt(g)
            print(f"  pruned {(~keep).sum().item()} -> {len(g.means)}", flush=True)

p = evaluate()
hist["test"].append([it, *p])
print(f"iter {it}: test PSNR mean {p[0]:.2f} dB, median {p[1]:.2f} dB", flush=True)
torch.save(
    {
        "g": g.state_dict(),
        "opt": opt.state_dict(),
        "n": len(g.means),
        "it": it,
        "hist": hist,
        "expo": expo.detach(),
    },
    ck,
)
save_ply(g, "scene.ply")
json.dump(hist["test"], open("test_psnr.json", "w"))
