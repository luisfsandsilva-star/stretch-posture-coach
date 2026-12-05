"""Build one Gaussian-splatting dataset from several aligned sessions.

For every kept keyframe: RGB at the depth resolution (240x320, upright), sensor depth, intrinsics, the camera pose
in the common frame, and a mask of pixels NOT to learn from: the session's person mask plus anything in front of
the static (person-free, carved) voxel map - other people, the operator, moving objects. Frames where the camera
turned fast (motion blur) are skipped. Initial Gaussians: the sessions' static maps, aligned and voxel-downsampled.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scipy.spatial import cKDTree

from stretch_posture_coach.scenegraph import read_points_bin

ap = argparse.ArgumentParser(description="sessions (aligned by align.py, or one session) -> WORK/data.npz")
ap.add_argument("--work", type=Path, required=True)
ap.add_argument("sessions", nargs="*", help="default: the sessions in WORK/align.json")
ap.add_argument("--size", default="", help="training image size WxH (default: the depth images' size)")
ap.add_argument("--frames", type=int, default=360, help="about this many keyframes in all")
a = ap.parse_args()
a.work.mkdir(parents=True, exist_ok=True)
A = json.load(open(a.work / "align.json")) if (a.work / "align.json").exists() else {}
SESS = [str(Path(x).resolve()) for x in a.sessions] or [k for k in A if "#" not in k]
if not SESS:
    sys.exit("no sessions: pass them, or run align.py first")
A = {s: A.get(s, np.eye(4).tolist()) for s in SESS}  # one session alone: its own map frame
MAX_DPS = 20.0
TARGET_FRAMES = a.frames
if a.size:
    W, H = (int(x) for x in a.size.lower().split("x"))
else:
    f0 = next(
        json.loads(l)
        for l in open(f"{SESS[0]}/scene/frames.jsonl")
        if l.strip() and json.loads(l).get("has_depth")
    )
    H, W = cv2.imread(f"{SESS[0]}/scene/depth/{f0['i']:08d}.png", cv2.IMREAD_UNCHANGED).shape[:2]
print(f"training size {W}x{H}")


def rot_deg(A_, B_):
    R = A_[:3, :3].T @ B_[:3, :3]
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def zbuffer(Pc, K):
    """Min depth per pixel of static-map points (camera frame), splatted 3x3 to close gaps."""
    z = Pc[:, 2]
    ok = z > 0.15
    u = np.round(Pc[ok, 0] / z[ok] * K[0, 0] + K[0, 2]).astype(int)
    v = np.round(Pc[ok, 1] / z[ok] * K[1, 1] + K[1, 2]).astype(int)
    zz = z[ok]
    zb = np.full((H, W), np.inf, np.float32)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            uu, vv = u + du, v + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            np.minimum.at(zb, (vv[m], uu[m]), zz[m])
    return zb


imgs, masks, depths, Ks, poses, names = [], [], [], [], [], []
init_P, init_C = [], []
stats = {}
for sd in SESS:
    T_s = np.array(A[sd])
    P, C, _, _ = read_points_bin(f"{sd}/scene/points.bin")
    Pw = P @ T_s[:3, :3].T + T_s[:3, 3]
    init_P.append(Pw)
    init_C.append(C)
    fr = [json.loads(l) for l in open(f"{sd}/scene/frames.jsonl") if l.strip()]
    fr = [f for f in fr if f.get("T_map_cam") and f.get("has_depth")]
    keep, prev = [], None
    for f in fr:
        T = np.array(f["T_map_cam"]).reshape(4, 4)
        if prev is not None and f["wall"] > prev[0]:
            if rot_deg(prev[1], T) / (f["wall"] - prev[0]) > MAX_DPS:
                prev = (f["wall"], T)
                continue
        prev = (f["wall"], T)
        keep.append(f)
    stats[sd] = [len(fr), len(keep)]
    imgs_s = keep
    names.append((sd, imgs_s))

total = sum(len(k) for _, k in names)
stride = max(1, total // TARGET_FRAMES)
dyn_frac = []
bad_pose = 0
dense_P, dense_C = [], []
for sd, keep in names:
    T_s = np.array(A[sd])
    P, C, _, _ = read_points_bin(f"{sd}/scene/points.bin")
    tree = cKDTree(P)
    for f in keep[::stride]:
        i = f["i"]
        rgb = cv2.imread(f"{sd}/scene/rgb/{i:08d}.jpg")
        dep = cv2.imread(f"{sd}/scene/depth/{i:08d}.png", cv2.IMREAD_UNCHANGED)
        if rgb is None or dep is None:
            continue
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        dep = cv2.resize(dep.astype(np.float32) / 1000.0, (W, H), interpolation=cv2.INTER_NEAREST)
        fx, fy, cx, cy, w0, h0 = f["intr"]
        s = W / w0
        K = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1.0]])
        Tmc = np.array(f["T_map_cam"]).reshape(4, 4)
        Twc = T_s @ Tmc
        Tcw = np.linalg.inv(Twc)
        # dynamic mask: observed depth clearly in front of the static map, or near with no map behind it
        Pc = P @ Tmc[:3, :3] - Tmc[:3, :3].T @ Tmc[:3, 3]  # map -> camera (session frame)
        zb = zbuffer(Pc, K)
        valid = dep > 0.2
        # world height of every depth pixel: floor and low arena walls are never "people"
        vv, uu = np.mgrid[0:H, 0:W]
        Xc = np.stack([(uu - K[0, 2]) / K[0, 0] * dep, (vv - K[1, 2]) / K[1, 1] * dep, dep], -1)
        zw = (Xc @ Twc[:3, :3].T + Twc[:3, 3])[..., 2]
        cand = (
            valid
            & (zw > 0.15)
            & (((np.isfinite(zb)) & (dep < zb - 0.30)) | ((~np.isfinite(zb)) & (dep < 3.0)))
        )
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        dyn = np.zeros((H, W), bool)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < 0.01 * H * W:
                continue
            comp = lab == k
            if np.percentile(zw[comp], 95) > 0.75:  # reaches body height: a person (or something carried)
                dyn |= comp
        m = np.zeros((H, W), np.uint8)
        mp = Path(f"{sd}/scene/mask/{i:08d}.png")
        if mp.exists():
            m |= (
                cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_NEAREST)
                > 0
            ).astype(np.uint8)
        m |= dyn.astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        # registration check: the frame's own depth must land on the session map (median within 8 cm)
        okd = valid & (m == 0) & (dep < 5.0)
        rr, cc = np.nonzero(okd)
        if len(rr) < 500:
            bad_pose += 1
            continue
        sel = np.random.default_rng(i).choice(len(rr), min(3000, len(rr)), replace=False)
        Xs = Xc[rr[sel], cc[sel]] @ Tmc[:3, :3].T + Tmc[:3, 3]
        if np.median(tree.query(Xs)[0]) > 0.08:
            bad_pose += 1
            continue
        dyn_frac.append(m.mean())
        imgs.append(rgb)
        masks.append(m.astype(bool))
        depths.append(dep)
        Ks.append(K)
        poses.append(Tcw)
        sub = (rr % 3 == 0) & (cc % 3 == 0)
        dense_P.append(Xc[rr[sub], cc[sub]] @ Twc[:3, :3].T + Twc[:3, 3])
        dense_C.append(rgb[rr[sub], cc[sub]].astype(np.float32))

P = np.concatenate(init_P + dense_P)
C = np.concatenate(init_C + dense_C)
m = (P[:, 2] > -0.05) & (P[:, 2] < 3.2)
P, C = P[m], C[m]
vox = 0.04
key = np.floor(P / vox).astype(np.int64)
_, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
inv = inv.ravel()
cnt = np.bincount(inv)
Pm = np.zeros((len(first), 3))
Cm = np.zeros((len(first), 3))
np.add.at(Pm, inv, P)
np.add.at(Cm, inv, C.astype(float))
Pm /= cnt[:, None]
Cm /= cnt[:, None]
if len(Pm) > 260000:  # CPU budget: keep the best-supported voxels
    top = np.argsort(-cnt)[:260000]
    Pm, Cm = Pm[top], Cm[top]
print("frames per session (all, kept after blur filter):", {k.split("/")[-1]: v for k, v in stats.items()})
print("dropped for bad registration:", bad_pose)
print("training+test frames:", len(imgs), "stride", stride, "mean masked fraction %.2f" % np.mean(dyn_frac))
print("init gaussians:", len(Pm))
np.savez_compressed(
    a.work / "data.npz",
    imgs=np.array(imgs),
    masks=np.array(masks),
    depths=np.array(depths),
    Ks=np.array(Ks),
    poses=np.array(poses),
    init_P=Pm.astype(np.float32),
    init_C=(Cm / 255.0).astype(np.float32),
)
print("wrote", a.work / "data.npz")
