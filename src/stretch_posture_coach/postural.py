"""Postural observation backbone (from "Postural Analysis for Cerebral Palsy with Stretch 3", Mondragón Ortiz &
Nieto Gutiérrez, 2026), integrated with the coach's registered camera and its RULA/REBA layer.

What it measures, from the 17 COCO keypoints (YOLOv8-Pose, or MediaPipe mapped to COCO):
  * joint indicators: elbow, shoulder, hip and knee per side ("flexion" = 180 deg minus the interior angle, so 0
    is fully extended; the shoulder is the interior arm-trunk angle). In 3-D when depth is available.
  * alignment: trunk tilt, shoulder and pelvis level, head tilt relative to the shoulders. With depth and the
    registered camera pose they are measured against GRAVITY in 3-D (the camera may be pitched, rolled or moving);
    without depth they fall back to the image plane, as in the original report, which is only valid for a level
    camera and the selected view.
  * symmetry: left-right difference of every paired joint, the most asymmetric pair and the mean difference.
  * an indicator of how far each value lies outside a "relaxed" range (0-100). It is NOT muscle tone, spasticity or
    a clinical threshold; the ranges are placeholders to be chosen with clinicians.

The professional selects the position (supine, prone, sitting, standing) and view (frontal, sagittal) and types the
PPAS scores (Posture and Postural Ability Scale) by hand; the program never scores PPAS. Smoothing is an
exponential moving average (weight 0.3) that forgets values unseen for 1 s and is reset when position or view
change. CSV logs (observations every 2 s, PPAS entries, a summary per position/view/indicator) go into the session
folder. Not a medical device; no diagnosis.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .i18n import t

# COCO-17 keypoint indices (YOLOv8-Pose)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
SKELETON = [
    (L_SHO, R_SHO),
    (L_SHO, L_ELB),
    (L_ELB, L_WRI),
    (R_SHO, R_ELB),
    (R_ELB, R_WRI),
    (L_SHO, L_HIP),
    (R_SHO, R_HIP),
    (L_HIP, R_HIP),
    (L_HIP, L_KNE),
    (L_KNE, L_ANK),
    (R_HIP, R_KNE),
    (R_KNE, R_ANK),
    (L_EAR, L_EYE),
    (L_EYE, NOSE),
    (NOSE, R_EYE),
    (R_EYE, R_EAR),
]
# MediaPipe-33 index of each COCO keypoint (both name the PERSON's left/right)
COCO_TO_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

POSITIONS = ("supine", "prone", "sitting", "standing")
VIEWS = ("frontal", "sagittal")

# key, (a, vertex, b), kind ("flex" = 180 - interior angle), relaxed upper limit, maximum (deg) - from the demo
JOINTS = [
    ("elbow_l", (L_SHO, L_ELB, L_WRI), "flex", 30, 150),
    ("elbow_r", (R_SHO, R_ELB, R_WRI), "flex", 30, 150),
    ("shoulder_l", (L_HIP, L_SHO, L_ELB), "angle", 30, 150),
    ("shoulder_r", (R_HIP, R_SHO, R_ELB), "angle", 30, 150),
    ("hip_l", (L_SHO, L_HIP, L_KNE), "flex", 20, 120),
    ("hip_r", (R_SHO, R_HIP, R_KNE), "flex", 20, 120),
    ("knee_l", (L_HIP, L_KNE, L_ANK), "flex", 15, 130),
    ("knee_r", (R_HIP, R_KNE, R_ANK), "flex", 15, 130),
]
ALIGN = [("trunk_tilt", 5, 30), ("shoulder_level", 3, 20), ("pelvis_level", 3, 20), ("head_tilt", 8, 35)]
PAIRS = [
    ("elbow", "asym_elbows"),
    ("shoulder", "asym_shoulders"),
    ("hip", "asym_hips"),
    ("knee", "asym_knees"),
]
LIMITS = {k: (lo, hi) for k, _, _, lo, hi in JOINTS} | {k: (lo, hi) for k, lo, hi in ALIGN}
ORDER = [k for k, *_ in JOINTS] + [k for k, *_ in ALIGN] + [p for _, p in PAIRS] + ["symmetry_index"]
VERTEX = {k: pts[1] for k, pts, *_ in JOINTS}

KEYPOINT_CONFIDENCE = 0.5
SMOOTHING = 0.3
LOG_PERIOD = 2.0


# ---------------------------------------------------------------------------------------------------- geometry
def interior_angle(a, v, b) -> float | None:
    u, w = np.asarray(a, float) - v, np.asarray(b, float) - v
    n = float(np.linalg.norm(u) * np.linalg.norm(w))
    if n < 1e-9:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(u, w) / n, -1.0, 1.0))))


def line_tilt_2d(left, right) -> float:
    """Angle (deg, >= 0) between the left-right line and the image horizontal."""
    dx, dy = right[0] - left[0], right[1] - left[1]
    return abs(math.degrees(math.atan2(dy, abs(dx) + 1e-9)))


def tilt_from_horizontal(v: np.ndarray, up: np.ndarray) -> float:
    """Angle (deg) between a 3-D vector and the horizontal plane."""
    n = float(np.linalg.norm(v))
    return 0.0 if n < 1e-9 else abs(math.degrees(math.asin(float(np.clip(np.dot(v, up) / n, -1, 1)))))


def tilt_from_vertical(v: np.ndarray, up: np.ndarray) -> float:
    n = float(np.linalg.norm(v))
    return 0.0 if n < 1e-9 else math.degrees(math.acos(float(np.clip(np.dot(v, up) / n, -1, 1))))


@dataclass
class Keypoints:
    """17 COCO keypoints of one person: pixels, confidences, and (optionally) metric 3-D in the camera frame
    (x right, y down, z forward)."""

    px: np.ndarray  # (17, 2) pixels
    conf: np.ndarray  # (17,)
    xyz: np.ndarray | None = None  # (17, 3) metres, NaN where unknown
    box: tuple | None = None

    @property
    def valid(self) -> np.ndarray:
        return self.conf >= KEYPOINT_CONFIDENCE


def from_pose_result(pose, width: int, height: int) -> Keypoints:
    """COCO keypoints from a MediaPipe-33 PoseResult (or from the YOLO estimator, which keeps its own)."""
    coco = getattr(pose, "coco", None)
    if coco is not None:
        return coco
    img = np.asarray(pose.image)[COCO_TO_MP] * [width, height]
    vis = np.asarray(pose.visibility)[COCO_TO_MP]
    return Keypoints(img, vis, None)


LR_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def fix_sides(kp: Keypoints, view: str) -> tuple[Keypoints, bool]:
    """Left/right consistency for the frontal view. Facing the camera, the person's LEFT side is on the image's
    RIGHT (larger x). A pose network can swap the sides of a symmetric, front-facing body (it happened on the
    simulated mannequin); when both the shoulders and the hips are reversed and the face is visible, swap every
    left/right pair. The sagittal view is left alone (one side is hidden anyway)."""
    if view != "frontal":
        return kp, False
    v = kp.valid
    if not (v[L_SHO] and v[R_SHO] and v[L_HIP] and v[R_HIP] and v[NOSE]):
        return kp, False
    if kp.px[L_SHO, 0] < kp.px[R_SHO, 0] and kp.px[L_HIP, 0] < kp.px[R_HIP, 0]:
        idx = np.array(LR_SWAP)
        return Keypoints(kp.px[idx], kp.conf[idx], None if kp.xyz is None else kp.xyz[idx], kp.box), True
    return kp, False


def compute(kp: Keypoints, view: str = "frontal", up_cam: np.ndarray | None = None) -> dict:
    """Indicators (deg). ``up_cam``: the up direction in the camera frame (from the registered camera pose); with
    it and 3-D keypoints, alignment is measured against gravity."""
    m: dict = {}
    ok = kp.valid
    have3d = kp.xyz is not None
    if have3d:
        ok3 = ok & np.isfinite(kp.xyz).all(axis=1)
    src3 = kp.xyz if have3d else None
    for key, (a, v, b), kind, *_ in JOINTS:
        if have3d and ok3[a] and ok3[v] and ok3[b]:
            ang = interior_angle(src3[a], src3[v], src3[b])
        elif ok[a] and ok[v] and ok[b]:
            ang = interior_angle(kp.px[a], kp.px[v], kp.px[b])
        else:
            ang = None
        if ang is not None:
            m[key] = 180.0 - ang if kind == "flex" else ang
    use3d = have3d and up_cam is not None
    up = None if up_cam is None else np.asarray(up_cam, float) / np.linalg.norm(up_cam)
    four = (L_SHO, R_SHO, L_HIP, R_HIP)
    if use3d and all(ok3[i] for i in four):
        P = kp.xyz
        sho, hip = (P[L_SHO] + P[R_SHO]) / 2, (P[L_HIP] + P[R_HIP]) / 2
        m["trunk_tilt"] = tilt_from_vertical(sho - hip, up)
        m["shoulder_level"] = tilt_from_horizontal(P[L_SHO] - P[R_SHO], up)
        m["pelvis_level"] = tilt_from_horizontal(P[L_HIP] - P[R_HIP], up)
        if ok3[L_EAR] and ok3[R_EAR]:
            m["head_tilt"] = abs(tilt_from_horizontal(P[L_EAR] - P[R_EAR], up) - m["shoulder_level"])
        m["_alignment"] = "3d"
    elif all(ok[i] for i in four):  # image plane, as in the original report (level camera assumed)
        px = kp.px
        mid_sho, mid_hip = (px[L_SHO] + px[R_SHO]) / 2, (px[L_HIP] + px[R_HIP]) / 2
        dx, dy = mid_sho - mid_hip
        m["trunk_tilt"] = abs(math.degrees(math.atan2(dx, -dy)))
        if view == "frontal":
            m["shoulder_level"] = line_tilt_2d(px[L_SHO], px[R_SHO])
            m["pelvis_level"] = line_tilt_2d(px[L_HIP], px[R_HIP])
            if ok[L_EAR] and ok[R_EAR]:
                m["head_tilt"] = abs(line_tilt_2d(px[L_EAR], px[R_EAR]) - m["shoulder_level"])
        m["_alignment"] = "image"
    diffs = []
    for joint, out in PAIRS:
        lk, rk = f"{joint}_l", f"{joint}_r"
        if lk in m and rk in m:
            m[out] = abs(m[lk] - m[rk])
            diffs.append((m[out], joint))
    if diffs:
        m["symmetry_index"] = float(np.mean([d for d, _ in diffs]))  # mean left-right difference (deg)
        v, j = max(diffs)
        m["_most_asym"] = (j, v)
    return m


def tension(key: str, value: float) -> float:
    """0 inside the relaxed range, 100 at the maximum (display only; not a clinical scale)."""
    if key.startswith("asym_") or key == "symmetry_index":
        return float(np.clip(abs(value) / 90.0 * 100.0, 0, 100))
    lo, hi = LIMITS.get(key, (0.0, 180.0))
    return 100.0 * float(np.clip((abs(value) - lo) / (hi - lo), 0.0, 1.0))


def label(key: str, lang: str) -> str:
    return t(f"m.{key}", lang)


class MetricFilter:
    """Exponential smoothing that forgets indicators not seen for ``timeout`` seconds."""

    def __init__(self, alpha: float = SMOOTHING, timeout: float = 1.0):
        self.alpha, self.timeout = alpha, timeout
        self.values: dict = {}
        self.seen: dict = {}

    def update(self, metrics: dict, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        for k, v in metrics.items():
            if k.startswith("_"):
                continue
            prev = self.values.get(k)
            self.values[k] = v if prev is None else prev + self.alpha * (v - prev)
            self.seen[k] = now
        for k in [k for k, s in self.seen.items() if now - s > self.timeout]:
            del self.values[k], self.seen[k]
        return dict(self.values)


# ---------------------------------------------------------------------------------------------------- PPAS
PPAS_STAGES = [("ability", 1, 7), ("frontal", 0, 6), ("sagittal", 0, 6), ("support", 0, 3)]
SUPPORTS = ["none", "manual", "cushions", "other"]


@dataclass
class PPASEntry:
    """The professional's manual PPAS scores, one key per answer (never computed by the program)."""

    stage: int | None = None
    values: dict = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.stage is not None

    def start(self):
        self.stage, self.values = 0, {}

    def cancel(self):
        self.stage, self.values = None, {}

    def prompt(self, lang: str) -> str | None:
        return None if self.stage is None else t(f"ppas.{PPAS_STAGES[self.stage][0]}", lang)

    def digit(self, n: int) -> dict | None:
        """Feed one digit; returns the finished entry after the last answer."""
        if self.stage is None:
            return None
        name, lo, hi = PPAS_STAGES[self.stage]
        if not lo <= n <= hi:
            return None
        self.values[name] = n
        self.stage += 1
        if self.stage < len(PPAS_STAGES):
            return None
        done = dict(self.values)
        done["support"] = SUPPORTS[done["support"]]
        self.cancel()
        return done


# ---------------------------------------------------------------------------------------------------- logs
class PosturalLogger:
    """observations.csv (every LOG_PERIOD s), ppas.csv (each entry) and postural_summary.csv (at close)."""

    def __init__(self, folder: Path | None, session_id: str | None = None):
        self.folder = Path(folder) if folder else None
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.last = -1e9
        self.samples: list[tuple[str, str, str, float]] = []
        self._obs = self._ppas = None
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self._obs_f = open(self.folder / "postural_observations.csv", "w", newline="", encoding="utf-8")
        self._obs = csv.writer(self._obs_f)
        self._obs.writerow(
            [
                "session_id",
                "time",
                "elapsed_s",
                "position",
                "view",
                "keypoints",
                "mean_conf",
                "alignment",
                *ORDER,
                "rula",
                "reba",
            ]
        )
        self._ppas_f = open(self.folder / "ppas.csv", "w", newline="", encoding="utf-8")
        self._ppas = csv.writer(self._ppas_f)
        self._ppas.writerow(
            [
                "session_id",
                "time",
                "position",
                "ability_1_7",
                "frontal_quality_0_6",
                "sagittal_quality_0_6",
                "support",
                "notes",
            ]
        )

    def log(
        self,
        now: float,
        elapsed: float,
        position: str,
        view: str,
        metrics: dict,
        quality: dict,
        alignment: str | None,
        rula=None,
        reba=None,
    ) -> None:
        if self._obs is None or now - self.last < LOG_PERIOD:
            return
        self.last = now
        self._obs.writerow(
            [
                self.session_id,
                datetime.now().isoformat(timespec="milliseconds"),
                f"{elapsed:.2f}",
                position,
                view,
                quality["keypoints"],
                f"{quality['mean_conf']:.3f}",
                alignment or "",
                *[f"{metrics[k]:.2f}" if k in metrics else "" for k in ORDER],
                "" if rula is None else rula,
                "" if reba is None else reba,
            ]
        )
        self._obs_f.flush()
        for k, v in metrics.items():
            self.samples.append((position, view, k, float(v)))

    def log_ppas(self, position: str, entry: dict, notes: str = "") -> None:
        if self._ppas is None:
            return
        self._ppas.writerow(
            [
                self.session_id,
                datetime.now().isoformat(timespec="seconds"),
                position,
                entry["ability"],
                entry["frontal"],
                entry["sagittal"],
                entry["support"],
                notes,
            ]
        )
        self._ppas_f.flush()

    def close(self) -> Path | None:
        if self.folder is None or self._obs is None:
            return None
        path = self.folder / "postural_summary.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "position",
                    "view",
                    "indicator",
                    "samples",
                    "approx_duration_s",
                    "mean_deg",
                    "min_deg",
                    "max_deg",
                    "sd_deg",
                ]
            )
            groups: dict = {}
            for pos, view, k, v in self.samples:
                groups.setdefault((pos, view, k), []).append(v)
            for (pos, view, k), vals in sorted(groups.items()):
                w.writerow(
                    [
                        pos,
                        view,
                        k,
                        len(vals),
                        f"{len(vals) * LOG_PERIOD:.1f}",
                        f"{np.mean(vals):.2f}",
                        f"{np.min(vals):.2f}",
                        f"{np.max(vals):.2f}",
                        f"{np.std(vals):.2f}",
                    ]
                )
        for fh in (self._obs_f, self._ppas_f):
            fh.close()
        self._obs = self._ppas = None
        return path


# ---------------------------------------------------------------------------------------------------- session
class PosturalSession:
    """Position / view selection, smoothing, PPAS entry and logging; one per coaching session."""

    def __init__(self, cfg: dict | None = None, folder: Path | None = None, lang: str = "en"):
        c = cfg or {}
        self.lang = lang
        self.position = str(c.get("position", "sitting"))
        self.view = str(c.get("view", "frontal"))
        self.filter = MetricFilter(float(c.get("smoothing", SMOOTHING)))
        self.ppas = PPASEntry()
        self.logger = PosturalLogger(folder) if c.get("log", True) else PosturalLogger(None)
        self.t0 = time.monotonic()
        self.metrics: dict = {}
        self.quality = {"keypoints": 0, "mean_conf": 0.0}
        self.alignment: str | None = None
        self.most_asym = None
        self.kp: Keypoints | None = None
        self.message: str | None = None

    def set_position(self, pos: str) -> None:
        if pos in POSITIONS and pos != self.position:
            self.position = pos
            self.filter = MetricFilter(self.filter.alpha)

    def set_view(self, view: str) -> None:
        if view in VIEWS and view != self.view:
            self.view = view
            self.filter = MetricFilter(self.filter.alpha)

    def update(
        self, kp: Keypoints | None, up_cam=None, now: float | None = None, rula=None, reba=None
    ) -> dict:
        now = time.monotonic() if now is None else now
        self.kp = kp
        raw = {}
        if kp is not None and int(kp.valid.sum()) >= 8:
            kp, swapped = fix_sides(kp, self.view)
            self.kp = kp
            self.sides_swapped = getattr(self, "sides_swapped", 0) + int(swapped)
            raw = compute(kp, self.view, up_cam)
            valid = kp.valid
            self.quality = {
                "keypoints": int(valid.sum()),
                "mean_conf": float(kp.conf[valid].mean()) if valid.any() else 0.0,
            }
        else:
            self.quality = {"keypoints": 0 if kp is None else int(kp.valid.sum()), "mean_conf": 0.0}
        self.alignment = raw.get("_alignment", self.alignment if raw else None)
        self.metrics = self.filter.update(raw, now)
        diffs = [(self.metrics[o], j) for j, o in PAIRS if o in self.metrics]
        self.most_asym = max(diffs) if diffs else None
        self.logger.log(
            now,
            now - self.t0,
            self.position,
            self.view,
            self.metrics,
            self.quality,
            self.alignment,
            rula,
            reba,
        )
        return self.metrics

    def key(self, k: int) -> str | None:
        """OpenCV key codes: 1-4 position, E/R view, G PPAS entry, digits during the entry, X/Backspace cancel."""
        if self.ppas.active:
            if ord("0") <= k <= ord("9"):
                done = self.ppas.digit(k - ord("0"))
                if done:
                    self.logger.log_ppas(self.position, done)
                    self.message = t("ppas.saved", self.lang)
            elif k in (8, ord("x"), ord("X")):
                self.ppas.cancel()
                self.message = t("ppas.cancelled", self.lang)
            return self.message
        if ord("1") <= k <= ord("4"):
            self.set_position(POSITIONS[k - ord("1")])
        elif k in (ord("e"), ord("E")):
            self.set_view("frontal")
        elif k in (ord("r"), ord("R")):
            self.set_view("sagittal")
        elif k in (ord("g"), ord("G")):
            self.ppas.start()
        else:
            return None
        return self.position

    def record_ppas(self, entry: dict, notes: str = "") -> None:
        """From the web/VR form (all four answers at once)."""
        e = {
            "ability": int(entry["ability"]),
            "frontal": int(entry["frontal"]),
            "sagittal": int(entry["sagittal"]),
            "support": str(entry.get("support", "none")),
        }
        if not (1 <= e["ability"] <= 7 and 0 <= e["frontal"] <= 6 and 0 <= e["sagittal"] <= 6):
            raise ValueError("PPAS score out of range")
        self.logger.log_ppas(self.position, e, notes)

    def status(self) -> dict:
        """For the web page, the VR HUD and the session log (English keys, labels in the chosen language)."""
        lg = self.lang
        return {
            "position": self.position,
            "view": self.view,
            "position_label": t(f"pos.{self.position}", lg),
            "view_label": t(f"view.{self.view}", lg),
            "alignment": self.alignment,
            "quality": self.quality,
            "metrics": {k: round(float(v), 1) for k, v in self.metrics.items()},
            "labels": {k: label(k, lg) for k in self.metrics},
            "most_asym": None
            if self.most_asym is None
            else {"joint": self.most_asym[1], "deg": round(float(self.most_asym[0]), 1)},
            "ppas_prompt": self.ppas.prompt(lg),
            "message": self.message,
            "lang": lg,
        }

    def close(self) -> Path | None:
        return self.logger.close()
