"""Free-space carving of the initial points: a point that the sensor saw through (observed depth well behind it)
in more views than it was confirmed (observed depth within 8 cm) is a floater and is removed."""

import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, required=True)
work = ap.parse_args().work

d = dict(np.load(work / "data.npz"))
P = d["init_P"].astype(np.float64)
seen = np.zeros(len(P), np.int32)
conf = np.zeros(len(P), np.int32)
H, W = d["depths"].shape[1:]
for i in range(len(d["imgs"])):
    K, T, D, M = d["Ks"][i], d["poses"][i], d["depths"][i], d["masks"][i]
    pc = P @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    ok = z > 0.2
    u = np.full(len(P), -1)
    v = np.full(len(P), -1)
    u[ok] = np.round(pc[ok, 0] / z[ok] * K[0, 0] + K[0, 2]).astype(int)
    v[ok] = np.round(pc[ok, 1] / z[ok] * K[1, 1] + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx = np.nonzero(ok)[0]
    dd = D[v[idx], u[idx]]
    msk = M[v[idx], u[idx]]
    good = (dd > 0.2) & (dd < 6.0) & ~msk
    idx, dd, zz = idx[good], dd[good], z[idx][good]
    seen[idx[zz < dd - 0.15]] += 1
    conf[idx[np.abs(zz - dd) < 0.08]] += 1
drop = (seen >= 2) & (seen > conf)
print(f"carved {drop.sum()} of {len(P)} initial points as floaters; never confirmed: {(conf == 0).sum()}")
keep = ~drop
d["init_P"] = d["init_P"][keep]
d["init_C"] = d["init_C"][keep]
np.savez_compressed(work / "data.npz", **d)
print("kept", keep.sum())
