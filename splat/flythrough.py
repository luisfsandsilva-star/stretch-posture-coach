"""Fly-through video of a trained splat: the camera circles a point of the map at head height, looking outward.

    python splat/flythrough.py --work WORK [--center 0.3,0 --radius 0.45 --height 1.35 --seconds 8 --size 640x360]

Writes WORK/flythrough/NNNN.png and WORK/flythrough.mp4 (needs ffmpeg). Coordinates: the map frame of the first
(reference) session, metres, z up; --center defaults to the mean robot position, which is where the views are best.
"""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gs import Gaussians, render  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, required=True)
ap.add_argument(
    "--center", default="", help="x,y of the orbit centre (default: mean training camera position)"
)
ap.add_argument("--radius", type=float, default=0.45)
ap.add_argument("--height", type=float, default=1.35)
ap.add_argument("--tilt", type=float, default=16.0, help="degrees below the horizon")
ap.add_argument("--seconds", type=float, default=8.0)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--size", default="640x360")
ap.add_argument("--fov", type=float, default=80.0, help="horizontal field of view, degrees")
ap.add_argument("--kmax", type=int, default=256, help="max Gaussians per tile (quality vs time)")
ap.add_argument("--bg", default="0.82,0.84,0.86")
a = ap.parse_args()

torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 2)))
st = torch.load(a.work / "ckpt.pt", weights_only=False)
g = Gaussians(np.zeros((st["n"], 3)), np.full((st["n"], 3), 0.5), np.full(st["n"], 0.05))
g.load_state_dict(st["g"])
W, H = (int(x) for x in a.size.lower().split("x"))
f = W / 2 / math.tan(math.radians(a.fov) / 2)
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
if a.center:
    cx, cy = (float(x) for x in a.center.split(","))
else:
    poses = np.load(a.work / "data.npz")["poses"]
    cam = np.array([-(T[:3, :3].T @ T[:3, 3]) for T in poses])
    cx, cy = cam[:, 0].mean(), cam[:, 1].mean()
bg = torch.tensor([float(x) for x in a.bg.split(",")])
out = a.work / "flythrough"
out.mkdir(exist_ok=True)
n = int(a.seconds * a.fps)
for k in range(n):
    s = k / n
    psi = 2 * math.pi * s
    th = math.radians(a.tilt + 6 * math.sin(2 * math.pi * s))
    c = np.array([cx - a.radius * math.cos(psi), cy - a.radius * math.sin(psi), a.height])
    fw = np.array([math.cos(th) * math.cos(psi), math.cos(th) * math.sin(psi), -math.sin(th)])
    r = np.cross(fw, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    dn = np.cross(fw, r)
    Rwc = np.stack([r, dn, fw], 1)
    Tcw = np.eye(4)
    Tcw[:3, :3] = Rwc.T
    Tcw[:3, 3] = -Rwc.T @ c
    with torch.no_grad():
        rgb, _, _ = render(g, K, torch.tensor(Tcw).float(), H, W, bg=bg, tile=8, kmax=a.kmax)
    cv2.imwrite(str(out / f"{k:04d}.png"), (rgb.numpy().clip(0, 1) * 255).astype(np.uint8)[:, :, ::-1])
    print(f"\r{k + 1}/{n}", end="", flush=True)
print()
mp4 = a.work / "flythrough.mp4"
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-framerate",
        str(a.fps),
        "-i",
        str(out / "%04d.png"),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(mp4),
    ],
    check=True,
)
print("wrote", mp4)
