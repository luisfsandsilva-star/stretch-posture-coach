"""Align session maps into one frame: 2-D search over yaw and translation on top-down density images of the
registered voxel maps (floor-aligned, so z is shared), then 3-D point-to-point ICP."""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stretch_posture_coach.scenegraph import read_points_bin

CELL = 0.05


def load(sd):
    P, C, cam, trk = read_points_bin(f"{sd}/scene/points.bin")
    return P, C


def dens(P, origin, shape):
    m = (P[:, 2] > 0.1) & (P[:, 2] < 2.0)
    ij = np.floor((P[m, :2] - origin) / CELL).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
    im = np.zeros(shape, np.float32)
    np.add.at(im, (ij[ok, 1], ij[ok, 0]), 1.0)
    im = np.log1p(im)
    return cv2.GaussianBlur(im, (0, 0), 1.5)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def align2d(Pr, Ps):
    lo = Pr[:, :2].min(0) - 4.0
    hi = Pr[:, :2].max(0) + 4.0
    shape = (int((hi[1] - lo[1]) / CELL) + 1, int((hi[0] - lo[0]) / CELL) + 1)
    R = dens(Pr, lo, shape)
    best = (-1, None)
    cs = Ps[:, :2].mean(0)
    for deg in list(np.arange(0, 360, 2.0)):
        Q = (Ps - [*cs, 0]) @ rotz(math.radians(deg)).T
        qlo = Q[:, :2].min(0)
        qhi = Q[:, :2].max(0)
        tshape = (int((qhi[1] - qlo[1]) / CELL) + 1, int((qhi[0] - qlo[0]) / CELL) + 1)
        if tshape[0] >= shape[0] or tshape[1] >= shape[1]:
            continue
        T = dens(Q, qlo, tshape)
        res = cv2.matchTemplate(R, T, cv2.TM_CCORR_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            tx = lo[0] + loc[0] * CELL - qlo[0]
            ty = lo[1] + loc[1] * CELL - qlo[1]
            best = (mx, (deg, tx, ty, cs))
    return best


def to_T(deg, tx, ty, cs):
    T = np.eye(4)
    R = rotz(math.radians(deg))
    T[:3, :3] = R
    T[:3, 3] = np.array([tx, ty, 0]) - R @ np.array([*cs, 0])
    return T


def icp(Pr, Ps, T, iters=30, max_d=0.25):
    tree = cKDTree(Pr)
    sub = Ps[np.random.default_rng(0).choice(len(Ps), min(30000, len(Ps)), replace=False)]
    for it in range(iters):
        Q = sub @ T[:3, :3].T + T[:3, 3]
        d, idx = tree.query(Q, distance_upper_bound=max_d)
        ok = np.isfinite(d)
        if ok.sum() < 100:
            break
        A, B = Q[ok], Pr[idx[ok]]
        ca, cb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        Rk = Vt.T @ U.T
        if np.linalg.det(Rk) < 0:
            Vt[-1] *= -1
            Rk = Vt.T @ U.T
        # keep z-up: project to yaw-only
        yaw = math.atan2(Rk[1, 0], Rk[0, 0])
        Rk = rotz(yaw)
        tk = cb - Rk @ ca
        tk[2] = 0.0
        Tk = np.eye(4)
        Tk[:3, :3] = Rk
        Tk[:3, 3] = tk
        T = Tk @ T
    Q = Ps @ T[:3, :3].T + T[:3, 3]
    d, _ = tree.query(Q, distance_upper_bound=0.10)
    inlier = float(np.isfinite(d).mean())
    return T, inlier


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="align session maps into the frame of REF -> WORK/align.json")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("ref")
    ap.add_argument("sessions", nargs="*")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    ref = str(Path(a.ref).resolve())
    srcs = [str(Path(x).resolve()) for x in a.sessions]
    Pr, _ = load(ref)
    out = {ref: np.eye(4).tolist()}
    for s in srcs:
        Ps, _ = load(s)
        sc, prm = align2d(Pr, Ps)
        T0 = to_T(*prm)
        T, inl = icp(Pr, Ps, T0)
        # self-overlap baseline: fraction of the source within 10 cm of the reference without alignment
        print(
            f"{s.split('/')[-1]}: 2D score {sc:.3f} yaw {prm[0]:.0f}  ICP inliers(10cm) {inl:.3f}", flush=True
        )
        out[s] = T.tolist()
        out[s + "#score"] = [sc, inl]
    json.dump(out, open(a.work / "align.json", "w"), indent=1)
    print("wrote", a.work / "align.json")
