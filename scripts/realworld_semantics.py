"""Real-world validation of the semantic map (paper, "Semantic map in the real room").

    python scripts/realworld_semantics.py --ref SESSION --sessions S ... --align align.json --yolo yolov8s.pt --out sem.json

1. Cross-modal agreement: geometric labels (no learning) against an independent learned detector (YOLOv8, COCO) run
   on the real keyframes and back-projected through the registered camera poses. Agreement, Cohen's kappa with a
   bootstrap CI over objects, confusion matrix, coverage.
2. Repeatability: graphs built independently from sessions recorded in the same room, aligned to a reference map;
   re-detection rate of reference furniture inside the other map's observed area and label agreement (kappa).
3. Benefit to the user: (a) how many fall checks the graph places at a named object or explains by occlusion / a seat;
   (b) posture by workstation: REBA at furniture vs open floor, and per-object hotspots (moving-block bootstrap).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stretch_posture_coach.scenegraph import SceneGraph, backproject_box, read_points_bin  # noqa: E402

FURN = {"chair": "chair", "couch": "sofa", "bed": "sofa", "bench": "sofa", "dining table": "table"}
GEOM = {"chair": "chair", "sofa": "sofa", "bed": "sofa", "bench": "sofa", "table": "table"}
CLASSES = ["chair", "sofa", "table"]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def kappa(a, b, labels):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a == b).mean())
    pe = sum(float((a == lab).mean()) * float((b == lab).mean()) for lab in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def kappa_ci(a, b, labels, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ks = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        ks.append(kappa(a[i], b[i], labels))
    ks = np.array(ks)
    ks = ks[np.isfinite(ks)]
    return [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))]


def block_ci(x, block=10, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2 * block:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(len(x) / block))
    starts = np.arange(len(x) - block + 1)
    b = [
        np.concatenate([x[s : s + block] for s in rng.choice(starts, nb)])[: len(x)].mean() for _ in range(n)
    ]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def load_graph(sd: Path) -> tuple[SceneGraph, np.ndarray, list]:
    sc = sd / "scene"
    P, _, _, _ = read_points_bin(sc / "points.bin")
    ceiling = None
    try:
        ceiling = json.loads((sc / "overlay.json").read_text()).get("ceiling_m")
    except Exception:
        pass
    g = SceneGraph({})
    g.rebuild_static(P, ceiling_z=(ceiling + 0.15) if ceiling else None)
    frames = [json.loads(ln) for ln in (sc / "frames.jsonl").read_text().splitlines() if ln.strip()]
    return g, P, frames


# ------------------------------------------------------------------------------------------ 1. detector
def detector_votes(sd: Path, g: SceneGraph, frames: list, model, stride: int, conf: float) -> dict:
    sc = sd / "scene"
    votes = {id(o): Counter() for o in g.objects}
    n_img = n_det = n_assigned = 0
    for fr in frames[::stride]:
        rgbp, dp = sc / "rgb" / f"{fr['i']:08d}.jpg", sc / "depth" / f"{fr['i']:08d}.png"
        if not (fr.get("T_map_cam") and rgbp.exists() and dp.exists()):
            continue
        img = cv2.imread(str(rgbp))
        depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
        n_img += 1
        res = model.predict(img, conf=conf, verbose=False)[0]
        for cls, _conf, xyxy in zip(
            res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist(), strict=True
        ):
            name = model.names[int(cls)]
            if name not in FURN:
                continue
            n_det += 1
            x0, y0, x1, y1 = xyxy
            xyz = backproject_box(
                (x0, y0, x1 - x0, y1 - y0), depth, fr["intr"], np.array(fr["T_map_cam"]), img.shape
            )
            if xyz is None:
                continue
            o, _ = g.nearest_object(xyz, max_d=0.35)
            if o is not None:
                votes[id(o)][FURN[name]] += 1
                n_assigned += 1
    geo, det, rows = [], [], []
    for o in g.objects:
        gl = GEOM.get(o.attrs.get("geometric", o.label))
        v = votes[id(o)]
        if not v or sum(v.values()) < 2:
            continue
        top, k = v.most_common(1)[0]
        if k < 0.6 * sum(v.values()):
            continue
        rows.append(
            {"geometric": o.attrs.get("geometric", o.label), "detector": top, "votes": int(sum(v.values()))}
        )
        if gl is not None:
            geo.append(gl)
            det.append(top)
    furn = [o for o in g.objects if GEOM.get(o.attrs.get("geometric", o.label))]
    covered = sum(1 for o in furn if sum(votes[id(o)].values()) >= 2)
    other = [
        r for r in rows if GEOM.get(r["geometric"]) is None
    ]  # detector furniture on an object we left generic
    return {
        "images": n_img,
        "detections": n_det,
        "assigned": n_assigned,
        "geo": geo,
        "det": det,
        "furniture_objects": len(furn),
        "covered": covered,
        "detector_furniture_on_generic": Counter(r["geometric"] for r in other),
    }


# ------------------------------------------------------------------------------------------ 2. repeatability
def furniture_boxes(g: SceneGraph, T: np.ndarray) -> list[dict]:
    out = []
    for b in g.boxes():
        lab = GEOM.get(b["label"]) or ("cabinet" if b["label"] == "cabinet" else None)
        if lab is None:
            continue
        c = T @ np.array([*b["c"], 1.0])
        out.append({"label": lab, "xy": c[:2], "area": float(b["s"][0] * b["s"][1])})
    return out


def repeatability(ref: list[dict], other: list[dict], other_pts: np.ndarray, d_max=0.4) -> dict:
    from scipy.spatial import cKDTree

    tree = cKDTree(other_pts[:, :2][::4])
    oxy = np.array([o["xy"] for o in other]) if other else np.zeros((0, 2))
    seen = found = 0
    la, lb = [], []
    for r in ref:
        d, _ = tree.query(r["xy"])
        if d > 0.15:  # the other session never observed this spot
            continue
        seen += 1
        if not len(oxy):
            continue
        dd = np.hypot(*(oxy - r["xy"]).T)
        j = int(np.argmin(dd))
        if dd[j] < d_max:
            found += 1
            la.append(r["label"])
            lb.append(other[j]["label"])
    return {"seen": seen, "found": found, "a": la, "b": lb}


# ------------------------------------------------------------------------------------------ 3. benefit
def benefit(sd: Path, g: SceneGraph, frames: list) -> dict:
    import csv

    sc = sd / "scene"
    # fall checks placed in the graph (captions carry the map position)
    caps = json.loads((sc / "overlay.json").read_text()).get("captions", [])
    walls = np.array([f.get("wall", 0.0) for f in frames])
    checks = []
    for c in caps:
        if c.get("kind") != "fall_check" or not c.get("pos"):
            continue
        j = int(np.argmin(np.abs(walls - c.get("t", 0.0))))
        T = frames[j].get("T_map_cam")
        cam = np.array(T, float).reshape(4, 4)[:3, 3] if T else None
        ctx = g.context(np.array(c["pos"]), 0.4, cam, lying=True)
        near = ctx["near"][0] if ctx["near"] else None
        at = ctx.get("at")
        lab_near = near["id"].rsplit("_", 1)[0] if near else None
        checks.append(
            {
                "occluded": bool(ctx.get("occluder_id")),
                "at_seat_or_table": (lab_near in ("chair", "sofa", "bench", "table") and near["d"] <= 0.6)
                or bool(at),
                "named": near is not None,
            }
        )
    # posture per keyframe and where the person was
    rr = list(csv.DictReader(open(sd / "metrics.csv", newline="")))
    num = lambda v: float(v) if v not in ("", None) else np.nan  # noqa: E731
    mw = np.array([num(r.get("wall_time")) for r in rr])
    mp_ = np.array([num(r.get("present")) for r in rr])
    mr = np.array([num(r.get("reba")) for r in rr])
    samples = []
    for fr in frames:
        pc, T = fr.get("person_cam"), fr.get("T_map_cam")
        if pc is None or T is None or "wall" not in fr:
            continue
        j = int(np.nanargmin(np.abs(mw - fr["wall"])))
        if abs(mw[j] - fr["wall"]) > 0.5 or mp_[j] != 1 or np.isnan(mr[j]):
            continue
        M = np.array(T, float).reshape(4, 4)
        xyz = (M @ np.array([*pc, 1.0]))[:3]
        ctx = g.context(xyz, None, M[:3, 3], posture=fr.get("posture"))
        key = ctx.get("support_id") or ctx.get("at")
        if not key and ctx["near"] and ctx["near"][0]["d"] <= 0.6:
            key = ctx["near"][0]["id"]
        lab = key.rsplit("_", 1)[0] if key else "open_floor"
        samples.append({"t": fr["wall"], "key": key or "open_floor", "lab": lab, "reba": float(mr[j])})
    return {"checks": checks, "samples": samples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--align", required=True)
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="semantics_real.json")
    a = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(a.yolo)
    align = json.load(open(a.align))
    names = a.names or [Path(s).name for s in a.sessions]
    res = {"sessions": {}}
    G = {}
    all_geo, all_det = [], []
    for s, nm in zip(a.sessions, names, strict=True):
        sd = Path(s)
        g, P, frames = load_graph(sd)
        G[s] = (g, P)
        dv = detector_votes(sd, g, frames, model, a.stride, a.conf)
        bn = benefit(sd, g, frames)
        all_geo += dv["geo"]
        all_det += dv["det"]
        res["sessions"][nm] = {
            "objects": len(g.objects),
            "summary": g.summary(),
            "detector": {k: v for k, v in dv.items() if k not in ("geo", "det")},
            "agree": int(sum(x == y for x, y in zip(dv["geo"], dv["det"], strict=True))),
            "n_compared": len(dv["geo"]),
            "checks": bn["checks"],
            "samples": bn["samples"],
        }
        print(
            nm,
            len(g.objects),
            dv["images"],
            dv["detections"],
            len(dv["geo"]),
            res["sessions"][nm]["agree"],
            flush=True,
        )
    # 1. pooled agreement
    agree = int(sum(x == y for x, y in zip(all_geo, all_det, strict=True)))
    conf = {
        f"{x}->{y}": int(sum(1 for p, q in zip(all_geo, all_det, strict=True) if p == x and q == y))
        for x in CLASSES
        for y in CLASSES
    }
    per_class = {
        c: {
            "n": sum(1 for x in all_geo if x == c),
            "agree": sum(1 for x, y in zip(all_geo, all_det, strict=True) if x == c and y == c),
        }
        for c in CLASSES
    }
    for c in CLASSES:
        per_class[c]["ci95"] = wilson(per_class[c]["agree"], per_class[c]["n"])
    res["agreement"] = {
        "n": len(all_geo),
        "agree": agree,
        "rate": agree / max(1, len(all_geo)),
        "ci95": wilson(agree, len(all_geo)),
        "kappa": kappa(all_geo, all_det, CLASSES),
        "kappa_ci95": kappa_ci(all_geo, all_det, CLASSES),
        "confusion": conf,
        "per_class": per_class,
    }
    # 2. repeatability against the reference session (all transforms map into the reference frame)
    gref, Pref = G[a.ref]
    Tref = np.array(align.get(a.ref, np.eye(4).tolist()))
    ref_boxes = furniture_boxes(gref, Tref)
    rep_rows = {}
    A, B = [], []
    seen = found = 0
    for s, nm in zip(a.sessions, names, strict=True):
        if s == a.ref or s not in align:
            continue
        T = np.array(align[s])
        g, P = G[s]
        Pw = (T[:3, :3] @ P.T).T + T[:3, 3]
        r = repeatability(ref_boxes, furniture_boxes(g, T), Pw)
        rep_rows[nm] = {
            "seen": r["seen"],
            "found": r["found"],
            "label_agree": int(sum(x == y for x, y in zip(r["a"], r["b"], strict=True))),
            "inliers": align.get(s + "#score"),
        }
        A += r["a"]
        B += r["b"]
        seen += r["seen"]
        found += r["found"]
    la = int(sum(x == y for x, y in zip(A, B, strict=True)))
    labs = CLASSES + ["cabinet"]
    res["repeatability"] = {
        "pairs": rep_rows,
        "seen": seen,
        "found": found,
        "found_rate": found / max(1, seen),
        "found_ci95": wilson(found, seen),
        "matched": len(A),
        "label_agree": la,
        "label_rate": la / max(1, len(A)),
        "label_ci95": wilson(la, len(A)),
        "kappa": kappa(A, B, labs),
        "kappa_ci95": kappa_ci(A, B, labs),
    }
    # 3. benefit
    ch = [c for s in res["sessions"].values() for c in s["checks"]]
    n = len(ch)
    named = sum(c["named"] for c in ch)
    occl = sum(c["occluded"] for c in ch)
    seat = sum(c["at_seat_or_table"] for c in ch)
    expl = sum(c["occluded"] or c["at_seat_or_table"] for c in ch)
    res["checks"] = {
        "n": n,
        "named": named,
        "named_ci95": wilson(named, n),
        "occluded": occl,
        "at_seat_or_table": seat,
        "explained": expl,
        "explained_ci95": wilson(expl, n),
    }
    post = {}
    for nm, s in res["sessions"].items():
        sm = sorted(s["samples"], key=lambda x: x["t"])
        fur = [x["reba"] for x in sm if x["lab"] in ("chair", "sofa", "table", "bench")]
        flo = [x["reba"] for x in sm if x["lab"] == "open_floor"]
        objs = Counter(x["key"] for x in sm if x["key"] != "open_floor")
        hot = []
        for k, c in objs.items():
            v = [x["reba"] for x in sm if x["key"] == k]
            if c >= 15:
                hot.append({"object": k, "n": c, "mean": float(np.mean(v)), "ci95": block_ci(v, 5)})
        post[nm] = {
            "n": len(sm),
            "furniture_n": len(fur),
            "floor_n": len(flo),
            "furniture_mean": float(np.mean(fur)) if fur else None,
            "furniture_ci95": block_ci(fur) if fur else None,
            "floor_mean": float(np.mean(flo)) if flo else None,
            "floor_ci95": block_ci(flo) if flo else None,
            "hotspots": sorted(hot, key=lambda h: -h["mean"]),
        }
    res["posture"] = post
    for s in res["sessions"].values():
        s.pop("samples")
    json.dump(
        res, open(a.out, "w"), indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else float(o)
    )
    print(json.dumps({k: res[k] for k in ("agreement", "repeatability", "checks")}, indent=1, default=str))
    print(json.dumps(post, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
