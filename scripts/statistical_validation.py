"""Statistical validation of the whole system (paper, Sec. "Statistical validation").

    uv run python scripts/statistical_validation.py --sessions S1 S2 ... --out stats.json [--fig stats.pdf] [--quick]

Monte Carlo over randomized simulations (seeded, so every number is reproducible):
  slam    lidar scan matching under random odometry bias and paths, vs. odometry alone (Wilcoxon signed-rank)
  floor   camera tilt/roll/height recovery from random calibration errors
  cbf     closed-loop barrier: random walls, angles, speeds, clutter and lidar noise (violations, Clopper-Pearson)
  steps   discrete-time barrier on follow steps
  fall    fall detector on randomized falls, daily activities and camera-motion artefacts, gate on vs. off
          (Wilson intervals, exact McNemar on paired scenarios)
  graph   scene graph on random rooms, nominal and hard (room-level bootstrap intervals)
Field sessions: impact rate with the camera turning vs. still (exact Poisson rate ratio), speech relay before/after
(Fisher exact), per-session posture with moving-block bootstrap intervals.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts"), str(ROOT / "src")]


# ----------------------------------------------------------------------------------------------- helpers
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def clopper_upper(k: int, n: int, a: float = 0.05) -> float:
    return 1.0 if k == n else float(stats.beta.ppf(1 - a / 2 if k else 1 - a, k + 1, n - k))


def boot_ci(x, f=np.mean, n=4000, seed=0) -> tuple[float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def block_boot_ci(x, block: int, n=2000, seed=0) -> tuple[float, float]:
    """Moving-block bootstrap of the mean (posture samples are autocorrelated)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(len(x) / block))
    starts = np.arange(len(x) - block + 1)
    b = [
        np.concatenate([x[s : s + block] for s in rng.choice(starts, nb)])[: len(x)].mean() for _ in range(n)
    ]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def summ(x) -> dict:
    x = np.asarray(x, float)
    lo, hi = boot_ci(x, np.median)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "median": float(np.median(x)),
        "ci95_median": [lo, hi],
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }


# ----------------------------------------------------------------------------------------------- SLAM
def _slam_trial(seed: int) -> dict:
    from vr_sim import room_segments

    from stretch_posture_coach.lidar import SimLidar
    from stretch_posture_coach.slam2d import Localizer, between, compose

    rng = np.random.default_rng(seed)
    while True:  # a random path that stays 0.4 m inside the room and off the table
        steps = int(rng.integers(100, 121))
        v = rng.uniform(0.03, 0.05)
        sgn = rng.choice([-1, 1])
        w1, w2 = sgn * rng.uniform(1.0, 2.5), -sgn * rng.uniform(1.0, 2.5)
        p, inside = (0.0, 0.0, 0.0), True
        for k in range(steps):
            p = compose(p, (v, 0, math.radians(w1 if k < steps // 2 else w2)))
            inside &= (
                -1.6 < p[0] < 3.6 and -2.1 < p[1] < 2.1 and not (1.1 < p[0] < 2.7 and -2.0 < p[1] < -0.4)
            )
        if inside:
            break
    ks, kr, slip = rng.uniform(1.03, 1.12), rng.uniform(1.05, 1.15), rng.uniform(0.0, 0.004)
    true, odom = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    sim = SimLidar(room_segments(), lambda: true)
    loc = Localizer({})
    true0 = None
    for k in range(steps):
        w = math.radians(w1 if k < steps // 2 else w2)
        true = compose(true, (v, 0, w))
        odom = compose(odom, (v * ks, slip, w * kr))
        s = sim.scan_once()
        s.range_m = s.range_m + rng.normal(0, 0.01, s.range_m.shape) * (s.range_m > 0)
        loc.on_scan(s, odom)
        true0 = true0 or true
    est, ref = loc.pose(odom), between(true0, true)
    odo = between((0, 0, 0), odom)
    wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi  # noqa: E731
    return {
        "e_t": math.hypot(est[0] - ref[0], est[1] - ref[1]),
        "e_r": abs(math.degrees(wrap(est[2] - ref[2]))),
        "o_t": math.hypot(odo[0] - ref[0], odo[1] - ref[1]),
        "o_r": abs(math.degrees(wrap(odo[2] - ref[2]))),
        "matched": loc.status()["matched"] / steps,
        "path_m": v * steps,
    }


def exp_slam(n: int, pool) -> dict:
    r = list(pool.map(_slam_trial, range(1000, 1000 + n)))
    et, ot = np.array([x["e_t"] for x in r]), np.array([x["o_t"] for x in r])
    w = stats.wilcoxon(et, ot, alternative="less")
    return {
        "trans_m": summ(et),
        "rot_deg": summ([x["e_r"] for x in r]),
        "odom_trans_m": summ(ot),
        "odom_rot_deg": summ([x["o_r"] for x in r]),
        "matched_frac_min": float(min(x["matched"] for x in r)),
        "wilcoxon_p": float(w.pvalue),
        "reduction_median": float(np.median(1 - et / ot)),
        "raw": r,
    }


# ----------------------------------------------------------------------------------------------- floor
def _floor_trial(seed: int) -> dict:
    import scene_synth

    from stretch_posture_coach.camera import Intrinsics
    from stretch_posture_coach.registration import FloorAligner, rot_z4
    from stretch_posture_coach.scene import HeadKinematics, backproject

    rng = np.random.default_rng(seed)
    tilt_err, roll, dh = rng.uniform(-5, 5), rng.uniform(-3, 3), rng.uniform(-0.08, 0.08)
    intr = Intrinsics.from_fov(120, 160, 42)
    kin, true_kin = HeadKinematics(1.3), HeadKinematics(1.3 + dh)
    al = FloorAligner(kin, {})
    for pan in np.linspace(-1.2, 1.2, 9):
        tilt = -0.45
        T_true = true_kin.base_T_cam(pan, tilt + math.radians(tilt_err)) @ rot_z4(math.radians(roll))
        z, _, _ = scene_synth.render(T_true, intr, with_person=False)
        z = z + rng.normal(0, 0.005, z.shape) * (z > 0)
        pts, _ = backproject(z.astype(np.float32), (intr.fx, intr.fy, intr.cx, intr.cy), 2, None, 0.3, 4.5)
        al.observe(pts, pan, tilt)
    st = al.status()
    return {
        "tilt": abs(st["tilt_offset_deg"] - tilt_err),
        "roll": abs(st["roll_deg"] - roll),
        "height": abs(st["height_offset_m"] - dh),
    }


def exp_floor(n: int, pool) -> dict:
    r = list(pool.map(_floor_trial, range(2000, 2000 + n)))
    return {k: summ([x[k] for x in r]) for k in ("tilt", "roll", "height")} | {"raw": r}


# ----------------------------------------------------------------------------------------------- CBF
def _cbf_trial(seed: int) -> dict:
    from stretch_posture_coach.cbf import CBFSafety

    rng = np.random.default_rng(seed)
    c = CBFSafety({"footprint": "legacy"})  # the paper's numbers: original two-circle footprint
    d0, phi = rng.uniform(0.8, 3.0), math.radians(rng.uniform(-60, 60))
    v_ref, w_ref = rng.uniform(0.1, 0.5), math.radians(rng.uniform(-10, 10))
    # world: a wall at distance d0 along direction phi, plus 0-4 random clutter posts
    n_hat = np.array([math.cos(phi), math.sin(phi)])
    t_hat = np.array([-n_hat[1], n_hat[0]])
    wall = d0 * n_hat + np.outer(np.linspace(-2.5, 2.5, 120), t_hat)
    posts = [rng.uniform([0.6, -1.5], [3.0, 1.5]) for _ in range(int(rng.integers(0, 5)))]
    pts_w = np.vstack(
        [wall] + [p + 0.05 * np.c_[np.cos(a), np.sin(a)] for p in posts for a in [np.linspace(0, 6.28, 12)]]
    )
    x = np.zeros(3)
    min_clear = np.inf
    for _ in range(600):  # 30 s at 20 Hz
        R = np.array([[math.cos(x[2]), math.sin(x[2])], [-math.sin(x[2]), math.cos(x[2])]])
        pb = (pts_w - x[:2]) @ R.T
        pb = pb + rng.normal(0, 0.01, pb.shape)
        r = c.filter(v_ref, w_ref, pb)
        x[0] += r.v * math.cos(x[2]) * 0.05
        x[1] += r.v * math.sin(x[2]) * 0.05
        x[2] += r.w * 0.05
        front = x[:2] + c.l * np.array([math.cos(x[2]), math.sin(x[2])])
        rear = x[:2] - c.l * np.array([math.cos(x[2]), math.sin(x[2])])
        clear = min(np.hypot(*(pts_w - front).T).min(), np.hypot(*(pts_w - rear).T).min()) - c.r
        min_clear = min(min_clear, clear)
    travelled = float(np.hypot(*x[:2]))
    return {
        "min_clear": float(min_clear),
        "margin": c.margin,
        "travel": travelled,
        "collide": bool(min_clear < 0),
    }


def _steps_trial(seed: int) -> dict:
    from vr_sim import SimRobot

    from stretch_posture_coach.cbf import CBFSafety, SafeBase

    rng = np.random.default_rng(seed)
    c = CBFSafety({"footprint": "legacy"})  # the paper's numbers: original two-circle footprint
    d_wall, step = rng.uniform(0.6, 2.0), rng.uniform(0.1, 0.4)
    robot = SimRobot()

    class W:
        cbf = c

        @staticmethod
        def obstacle_points():
            y = np.linspace(-1.0, 1.0, 41)
            return np.c_[np.full_like(y, d_wall) - robot.true[0], y] + rng.normal(0, 0.01, (41, 2))

    safe = SafeBase(robot, W())
    worst = np.inf
    for _ in range(30):
        safe.base_translate(step)
        worst = min(worst, d_wall - robot.true[0] - c.l - c.d)
    return {"worst_slack": float(worst), "final_slack": float(d_wall - robot.true[0] - c.l - c.d)}


def exp_cbf(n: int, n_steps: int, pool) -> dict:
    r = list(pool.map(_cbf_trial, range(3000, 3000 + n)))
    s = list(pool.map(_steps_trial, range(4000, 4000 + n_steps)))
    viol = sum(x["min_clear"] < x["margin"] - 0.02 for x in r)
    coll = sum(x["collide"] for x in r)
    sv = sum(x["worst_slack"] < -0.02 for x in s)
    return {
        "velocity": {
            "n": n,
            "margin_violations_gt2cm": viol,
            "collisions": coll,
            "upper95_collision": clopper_upper(coll, n),
            "upper95_violation": clopper_upper(viol, n),
            "slack_cm": summ([100 * (x["min_clear"] - x["margin"]) for x in r]),
        },
        "steps": {
            "n": n_steps,
            "violations_gt2cm": sv,
            "upper95": clopper_upper(sv, n_steps),
            "worst_slack_cm": summ([100 * x["worst_slack"] for x in s]),
            "final_slack_cm": summ([100 * x["final_slack"] for x in s]),
        },
        "raw_velocity": r,
        "raw_steps": s,
    }


# ----------------------------------------------------------------------------------------------- falls
DT = 1 / 15  # pipeline frame rate
FALL_KINDS = ("fall", "fall_vanish", "fall_moving")
ADL_KINDS = ("sit_fast", "bend", "crouch", "leave_view", "lie_sofa")
EGO_KINDS = ("tilt_sweep", "pan_sweep", "pan_leave")


def _scenario(kind: str, rng) -> list[dict]:
    """A randomized feature trajectory, one dict per frame (FallFeatures fields + 'phase')."""
    fr = []
    depth = rng.random() < 0.6
    torso = rng.uniform(0.15, 0.25)
    st = {"inclination": 5.0, "hip_height": 0.95, "hip_y": 0.55, "torso_len": torso, "present": True}

    def hold(s, secs, **kw):
        for _ in range(int(secs / DT)):
            fr.append({**s, **kw})

    def ramp(a, b, secs, **kw):
        n = max(1, int(secs / DT))
        for i in range(1, n + 1):
            u = i / n
            fr.append({k: (a[k] + u * (b[k] - a[k]) if isinstance(a[k], float) else b[k]) for k in a} | kw)

    if kind not in EGO_KINDS:
        hold(st, rng.uniform(2, 4))
    if kind in FALL_KINDS:
        end = {
            "inclination": rng.uniform(60, 90),
            "hip_height": rng.uniform(0.1, 0.35),
            "hip_y": rng.uniform(0.75, 0.9),
            "torso_len": torso * rng.uniform(0.6, 1.0),
            "present": True,
        }
        dur = rng.uniform(0.4, 1.2)
        if kind == "fall_moving":
            hold(st, rng.uniform(0.2, 0.6), cam=rng.uniform(15, 60), phase="pre")
        ramp(st, end, dur, phase="fall", **({"cam": rng.uniform(15, 60)} if kind == "fall_moving" else {}))
        if kind == "fall_vanish":
            # the fall is visible for part of the way, then the person leaves the image and stays out of it
            k = int(0.4 * len([f for f in fr if f.get("phase") == "fall"]))
            for f in fr[-k:]:
                f["present"] = False
            hold({"present": False}, 15, phase="down")
        else:
            if kind == "fall_moving":
                hold(end, rng.uniform(0.3, 2.0), cam=rng.uniform(15, 60), phase="down")
            hold(end, 15, phase="down")
    elif kind == "sit_fast":
        end = {**st, "inclination": rng.uniform(5, 25), "hip_height": rng.uniform(0.45, 0.55), "hip_y": 0.7}
        ramp(st, end, rng.uniform(0.3, 0.7))
        hold(end, 8)
    elif kind == "bend":
        end = {
            **st,
            "inclination": rng.uniform(55, 85),
            "hip_height": rng.uniform(0.75, 0.9),
            "torso_len": torso * 0.6,
        }
        ramp(st, end, rng.uniform(0.5, 1.2))
        hold(end, rng.uniform(1, 4))
        ramp(end, st, 1.0)
        hold(st, 4)
    elif kind == "crouch":
        end = {**st, "inclination": rng.uniform(20, 45), "hip_height": rng.uniform(0.35, 0.5), "hip_y": 0.75}
        ramp(st, end, rng.uniform(0.6, 1.2))
        hold(end, rng.uniform(1, 4))
        ramp(end, st, 1.0)
        hold(st, 4)
    elif kind == "leave_view":
        hold({**st, "present": False}, 15)
    elif kind == "lie_sofa":
        end = {**st, "inclination": rng.uniform(65, 90), "hip_height": rng.uniform(0.42, 0.6), "hip_y": 0.72}
        ramp(st, end, rng.uniform(1.5, 3.0), support="sofa")
        hold(end, 40, support="sofa")
    else:  # camera-motion artefacts with a still person (standing or seated)
        base = st if rng.random() < 0.5 else {**st, "hip_height": 0.5, "inclination": 10.0, "hip_y": 0.65}
        hold(base, rng.uniform(2, 4))
        w = rng.uniform(10, 80)  # deg/s
        T = rng.uniform(0.5, 3.0)
        sgn = rng.choice([-1, 1])
        vfov = 58.0
        y = base["hip_y"]
        for i in range(int(T / DT)):
            if kind == "tilt_sweep":
                y += sgn * w * DT / vfov  # the image moves under the person
            jitter = 2.0 * math.sin(math.radians(w * 0.1)) * rng.normal()  # depth with a stale pose
            f = {
                **base,
                "hip_y": y + rng.normal(0, 0.02),
                "hip_height": base["hip_height"] - abs(jitter),
                "torso_len": base["torso_len"] * rng.uniform(0.8, 1.0),
                "present": 0.0 < y < 1.0,
                "cam": w,
            }
            if kind == "pan_leave" and i > 0.5 * T / DT:
                f["present"] = False
            fr.append(f)
        if kind == "pan_leave":
            hold({"present": False}, rng.uniform(2, 6))
            hold(base, 6)
        else:
            hold(base, 8)
    # sensor noise and dropped frames
    out = []
    for f in fr:
        g = dict(f)
        if g.get("present", True) and rng.random() < 0.05:
            g["present"] = False
        if g.get("present", True):
            g["inclination"] = float(g.get("inclination", 5) + rng.normal(0, 3))
            g["hip_y"] = float(g.get("hip_y", 0.55) + rng.normal(0, 0.008))
            hh = g.get("hip_height")
            g["hip_height"] = None if (not depth or hh is None) else float(hh + rng.normal(0, 0.03))
        out.append(g)
    return out


def _run_fall(frames: list[dict], gate: bool, cfg: dict) -> dict:
    from stretch_posture_coach.fall import ALARM, CHECK, FallDetector, FallFeatures

    det = FallDetector(cfg)
    t, first_check, alarm, onset = 0.0, None, False, None
    for f in frames:
        t += DT
        if onset is None and f.get("phase") == "fall":
            onset = t
        cam = f.get("cam", 0.0) * (1 + np.random.default_rng(int(t * 1000)).normal(0, 0.1))
        ff = FallFeatures(
            t=t,
            present=bool(f.get("present", True)),
            inclination=f.get("inclination") if f.get("present", True) else None,
            hip_height=f.get("hip_height") if f.get("present", True) else None,
            hip_y=f.get("hip_y") if f.get("present", True) else None,
            torso_len=f.get("torso_len") if f.get("present", True) else None,
            support=f.get("support"),
            cam_dps=float(cam) if gate else None,
        )
        ch = det.update(ff)
        if ch and ch[0] == CHECK and first_check is None:
            first_check = t
        if ch and ch[0] == ALARM:
            alarm = True
    return {
        "check": first_check is not None,
        "alarm": alarm,
        "latency": None if first_check is None or onset is None else first_check - onset,
    }


def _fall_trial(args) -> dict:
    from stretch_posture_coach.config import load_config

    kind, seed = args
    cfg = load_config()["fall"]
    fr = _scenario(kind, np.random.default_rng(seed))
    legacy = {**cfg, "absent_s": 0.0}  # before the absence debounce this validation led to
    return {
        "kind": kind,
        "on": _run_fall(fr, True, cfg),
        "off": _run_fall(fr, False, cfg),
        "legacy": _run_fall(fr, True, legacy),
        "none": _run_fall(fr, False, legacy),  # the detector as deployed in the field sessions
    }


def exp_fall(n: int, pool) -> dict:
    jobs = [
        (k, 5000 + 97 * i + j) for j, k in enumerate(FALL_KINDS + ADL_KINDS + EGO_KINDS) for i in range(n)
    ]
    r = list(pool.map(_fall_trial, jobs, chunksize=20))
    out = {}
    for k in FALL_KINDS + ADL_KINDS + EGO_KINDS:
        rk = [x for x in r if x["kind"] == k]
        d = {}
        for g in ("on", "off", "legacy", "none"):
            c = sum(x[g]["check"] for x in rk)
            d[g] = {"checks": c, "n": len(rk), "rate": c / len(rk), "ci95": wilson(c, len(rk))}
            if k in FALL_KINDS:
                lat = [x[g]["latency"] for x in rk if x[g]["latency"] is not None]
                d[g]["alarms"] = sum(x[g]["alarm"] for x in rk)
                d[g]["latency_s"] = summ(lat) if len(lat) > 2 else None
        b = sum(x["on"]["check"] and not x["off"]["check"] for x in rk)
        cc = sum(x["off"]["check"] and not x["on"]["check"] for x in rk)
        d["mcnemar_p"] = float(stats.binomtest(b, b + cc).pvalue) if b + cc else 1.0
        d["discordant"] = [b, cc]
        out[k] = d

    def pool_kinds(kinds, g):
        c = sum(out[k][g]["checks"] for k in kinds)
        m = sum(out[k][g]["n"] for k in kinds)
        return {"checks": c, "n": m, "rate": c / m, "ci95": wilson(c, m)}

    G = ("on", "off", "legacy", "none")
    out["all_falls"] = {g: pool_kinds(FALL_KINDS, g) for g in G}
    out["all_adl"] = {g: pool_kinds(ADL_KINDS, g) for g in G}
    out["all_ego"] = {g: pool_kinds(EGO_KINDS, g) for g in G}
    out["all_nonfall"] = {g: pool_kinds(ADL_KINDS + EGO_KINDS, g) for g in G}
    rk = [x for x in r if x["kind"] not in FALL_KINDS]
    b = sum(x["on"]["check"] and not x["none"]["check"] for x in rk)
    cc = sum(x["none"]["check"] and not x["on"]["check"] for x in rk)
    out["all_nonfall"]["mcnemar_vs_deployed_p"] = float(stats.binomtest(b, b + cc).pvalue) if b + cc else 1.0
    out["all_nonfall"]["discordant"] = [b, cc]
    for grp, kinds in (("all_falls", FALL_KINDS), ("all_ego", EGO_KINDS)):
        rk = [x for x in r if x["kind"] in kinds]
        b = sum(x["on"]["check"] and not x["off"]["check"] for x in rk)
        cc = sum(x["off"]["check"] and not x["on"]["check"] for x in rk)
        out[grp]["mcnemar_p"] = float(stats.binomtest(b, b + cc).pvalue) if b + cc else 1.0
        out[grp]["discordant"] = [b, cc]
    lat = [x["on"]["latency"] for x in r if x["kind"] in FALL_KINDS and x["on"]["latency"] is not None]
    out["all_falls"]["latency_on_s"] = summ(lat)
    return out


# ----------------------------------------------------------------------------------------------- scene graph
def _graph_room(args) -> dict:
    import eval_scenegraph as E
    from room_synth import HARD, random_room

    from stretch_posture_coach.scenegraph import SceneGraph

    seed, hard = args
    P, gts = random_room(seed, **(HARD if hard else {}))
    g = SceneGraph()
    g.rebuild_static(P)
    preds = [o for o in g.objects if o.label not in ("wall",)]
    pc = [E.cells_of(o) for o in preds]
    used, found, correct = set(), 0, 0
    for gt in gts:
        G = E.gt_cells(gt)
        best, bi = 0.0, None
        for i, C in enumerate(pc):
            iou = len(G & C) / max(1, len(G | C))
            if iou > best:
                best, bi = iou, i
        if best >= 0.3:
            found += 1
            used.add(bi)
            correct += preds[bi].label == gt["label"]
    big = [i for i, o in enumerate(preds) if o.label not in ("object", "tall_object")]
    rng = np.random.default_rng(1000 + seed)
    sok = sn = 0
    for gt in gts:
        if gt["label"] in ("chair", "sofa", "bed"):
            hip = gt["top"] + rng.uniform(0.0, 0.2)
            ctx = g.context(
                np.array([gt["cx"], gt["cy"], hip + 0.3]), hip, None, lying=gt["label"] != "chair"
            )
            sn += 1
            sok += ctx["support"] == gt["label"]
    for _ in range(3):
        for _ in range(100):
            x, y = rng.uniform(0.5, 5.5), rng.uniform(0.5, 4.5)
            if g.object_at(x, y, margin=True) is None:
                break
        ctx = g.context(np.array([x, y, 0.3]), 0.15, None, lying=True)
        sn += 1
        sok += ctx["support"] == "floor"
    return {
        "gt": len(gts),
        "found": found,
        "correct": correct,
        "pred": len(big),
        "pred_ok": sum(1 for i in big if i in used),
        "sup_n": sn,
        "sup_ok": sok,
    }


def _ratio_ci(rooms, num, den, seed=0):
    a = np.array([r[num] for r in rooms], float)
    b = np.array([r[den] for r in rooms], float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(4000):
        i = rng.integers(0, len(a), len(a))
        bs.append(a[i].sum() / max(1, b[i].sum()))
    return {
        "value": a.sum() / b.sum(),
        "k": int(a.sum()),
        "n": int(b.sum()),
        "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
    }


def exp_graph(n: int, pool) -> dict:
    out = {}
    for hard in (False, True):
        rooms = list(pool.map(_graph_room, [(s, hard) for s in range(n)]))
        out["hard" if hard else "nominal"] = {
            "rooms": n,
            "recall": _ratio_ci(rooms, "found", "gt"),
            "label_acc": _ratio_ci(rooms, "correct", "found"),
            "precision": _ratio_ci(rooms, "pred_ok", "pred"),
            "support": _ratio_ci(rooms, "sup_ok", "sup_n"),
        }
    return out


# ----------------------------------------------------------------------------------------------- field
def _rot_deg(A, B):
    R = A[:3, :3].T @ B[:3, :3]
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))))


def field(sessions: list[Path], ego_dps: float = 8.0) -> dict:
    """Exposure-adjusted impact rate with the camera turning vs. still, and posture per session."""
    per = []
    imp_mov = imp_still = 0
    exp_mov = exp_still = 0.0
    for sd in sessions:
        fr = [json.loads(ln) for ln in open(sd / "scene" / "frames.jsonl") if ln.strip()]
        fr = [f for f in fr if f.get("T_map_cam")]
        fw = np.array([f["wall"] for f in fr])
        Ts = [np.array(f["T_map_cam"], float).reshape(4, 4) for f in fr]
        sp = np.array([_rot_deg(Ts[i], Ts[i + 1]) / max(1e-3, fw[i + 1] - fw[i]) for i in range(len(fr) - 1)])
        gap = np.diff(fw)
        ok = gap < 3.0  # intervals where the pose is known
        em = float(gap[ok & (sp > ego_dps)].sum()) / 60
        es = float(gap[ok & (sp <= ego_dps)].sum()) / 60
        ev = [json.loads(ln) for ln in open(sd / "events.jsonl") if ln.strip()]
        im_m = im_s = 0
        for e in ev:
            if e.get("kind") != "fall" or e.get("state") != "impact":
                continue
            t = e["wall_time"]
            j = np.searchsorted(fw, t) - 1
            if j < 0 or j >= len(sp) or not ok[j]:
                continue
            # classified by the keyframe interval that contains it, the same unit as the exposure
            if sp[j] > ego_dps:
                im_m += 1
            else:
                im_s += 1
        rows = list(csv.DictReader(open(sd / "metrics.csv", newline="")))
        reba = np.array(
            [float(r["reba"]) for r in rows if r["present"] == "1" and r["reba"] not in ("", None)]
        )
        rula = np.array(
            [float(r["rula"]) for r in rows if r["present"] == "1" and r["rula"] not in ("", None)]
        )
        per.append(
            {
                "session": sd.name,
                "exp_moving_min": em,
                "exp_still_min": es,
                "imp_moving": im_m,
                "imp_still": im_s,
                "reba_n": len(reba),
                "reba_mean": float(reba.mean()) if len(reba) else None,
                "reba_ci95": block_boot_ci(reba, 45) if len(reba) else None,
                "rula_mean": float(rula.mean()) if len(rula) else None,
                "rula_ci95": block_boot_ci(rula, 45) if len(rula) else None,
                "reba_high_frac": float((reba >= 8).mean()) if len(reba) else None,
            }
        )
        imp_mov += im_m
        imp_still += im_s
        exp_mov += em
        exp_still += es
    # exact conditional test: given n impacts, the moving count is Binomial(n, p0) under equal rates
    n = imp_mov + imp_still
    p0 = exp_mov / (exp_mov + exp_still)
    bt = stats.binomtest(imp_mov, n, p0, alternative="greater")
    lo, hi = stats.binomtest(imp_mov, n, p0).proportion_ci(0.95, method="exact")
    to_rr = lambda p: (p / (1 - p)) * (exp_still / exp_mov) if p < 1 else float("inf")  # noqa: E731
    rr = {
        "imp_moving": imp_mov,
        "imp_still": imp_still,
        "exp_moving_min": exp_mov,
        "exp_still_min": exp_still,
        "rate_moving_per_min": imp_mov / exp_mov,
        "rate_still_per_min": imp_still / exp_still,
        "rate_ratio": (imp_mov / exp_mov) / (imp_still / exp_still),
        "ci95": [to_rr(lo), to_rr(hi)],
        "p": float(bt.pvalue),
    }
    # speech relay: faithful relays before (plain prompt, S1) and after rules + role check (S2-S6), from the logs
    relay = {"before": [2, 9], "after": [7, 9]}
    relay["fisher_p"] = float(stats.fisher_exact([[2, 7], [7, 2]], alternative="less").pvalue)
    return {"sessions": per, "impact_rate": rr, "relay": relay}


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="*", default=[])
    ap.add_argument("--out", default="stats.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    q = a.quick
    res = json.load(open(a.out)) if a.only and Path(a.out).exists() else {}
    want = lambda k: a.only is None or k in a.only  # noqa: E731
    with ProcessPoolExecutor() as pool:
        if want("slam"):
            res["slam"] = exp_slam(6 if q else 50, pool)
            print("slam", res["slam"]["trans_m"], flush=True)
        if want("floor"):
            res["floor"] = exp_floor(4 if q else 40, pool)
            print("floor", res["floor"]["tilt"], flush=True)
        if want("cbf"):
            res["cbf"] = exp_cbf(20 if q else 300, 20 if q else 300, pool)
            print("cbf", {k: v for k, v in res["cbf"]["velocity"].items()}, flush=True)
        if want("fall"):
            res["fall"] = exp_fall(20 if q else 200, pool)
            print("fall", res["fall"]["all_falls"], res["fall"]["all_ego"], flush=True)
        if want("graph"):
            res["graph"] = exp_graph(5 if q else 100, pool)
            print("graph", res["graph"], flush=True)
    if a.sessions and want("field"):
        res["field"] = field([Path(s) for s in a.sessions])
        print("field", res["field"]["impact_rate"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
