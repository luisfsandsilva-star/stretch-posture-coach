"""YOLOv8-Pose estimator: the posture backbone of the cerebral-palsy observation work, behind the same
``process(bgr, ts) -> PoseResult`` interface as the MediaPipe estimator so RULA/REBA, the fall detector and the
coach keep working unchanged.

* Detection settings from the CP report: confidence 0.10, 960 px input, at least 8 keypoints with confidence 0.5,
  the largest such person (34 of 36 mannequin views detected, against 31 with the defaults).
* With the aligned depth image (RealSense or the MuJoCo head camera) every keypoint is deprojected to metric 3-D:
  median depth in a small window, rejecting values more than 0.45 m from the torso (background hits).
* The 17 COCO keypoints fill the corresponding MediaPipe-33 slots (``postural.COCO_TO_MP``); hands, heels and toes
  stay invisible, so RULA/REBA use their defaults for the wrist and foot terms. ``PoseResult.world`` is the 3-D
  keypoints relative to the hip centre in camera axes (x right, y down, z forward), the convention MediaPipe's
  world landmarks follow. Without depth, ``world`` is a flat estimate and ``has_depth`` is False.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .pose import PoseResult
from .postural import COCO_TO_MP, KEYPOINT_CONFIDENCE, L_HIP, L_SHO, R_HIP, R_SHO, Keypoints

log = logging.getLogger(__name__)

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt"
DETECTION_CONFIDENCE = 0.10
INFERENCE_SIZE = 960
MIN_KEYPOINTS = 8
DEPTH_OUTLIER = 0.45


def available() -> bool:
    try:
        import ultralytics  # noqa: F401

        return True
    except Exception:
        return False


def _depth_at(depth_m: np.ndarray, u: float, v: float, radius: int, ref: float | None) -> float | None:
    h, w = depth_m.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return None
    win = depth_m[max(0, vi - radius) : vi + radius + 1, max(0, ui - radius) : ui + radius + 1].astype(float)
    s = win[np.isfinite(win) & (win > 0.05)]
    if ref is not None:
        s = s[np.abs(s - ref) < DEPTH_OUTLIER]
    return float(np.median(s)) if s.size else None


def deproject(px: np.ndarray, valid: np.ndarray, depth_m: np.ndarray, intr, img_shape) -> np.ndarray | None:
    """(17, 3) camera-frame points, NaN where unknown. Keypoint pixels are in the colour image; the depth image may
    be smaller (decimated): pixels are scaled to it."""
    H, W = img_shape[:2]
    dh, dw = depth_m.shape[:2]
    sx, sy = dw / W, dh / H
    torso = [
        _depth_at(depth_m, px[i, 0] * sx, px[i, 1] * sy, 3, None)
        for i in (L_SHO, R_SHO, L_HIP, R_HIP)
        if valid[i]
    ]
    torso = [d for d in torso if d is not None]
    if not torso:
        return None
    ref = float(np.median(torso))
    out = np.full((len(px), 3), np.nan)
    for i in np.flatnonzero(valid):
        d = _depth_at(depth_m, px[i, 0] * sx, px[i, 1] * sy, 6, ref)
        d = ref if d is None else d
        out[i] = ((px[i, 0] - intr.cx) / intr.fx * d, (px[i, 1] - intr.cy) / intr.fy * d, d)
    return out


class YoloPoseEstimator:
    """``process(bgr, ts)``; set ``depth`` (metres) and ``intrinsics`` before each call for 3-D keypoints."""

    wants_depth = True

    def __init__(
        self,
        weights: str | Path = "models/yolov8n-pose.pt",
        conf: float = DETECTION_CONFIDENCE,
        imgsz: int = INFERENCE_SIZE,
        min_keypoints: int = MIN_KEYPOINTS,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        w = Path(weights)
        if not w.exists():
            w.parent.mkdir(parents=True, exist_ok=True)
            log.info("Downloading YOLOv8-Pose weights to %s", w)
            _download(WEIGHTS_URL, w)
        self.model = YOLO(str(w))
        self.conf, self.imgsz, self.min_kp, self.device = conf, imgsz, min_keypoints, device
        # warm-up: torch imports some modules (triton, dynamo) lazily on the first inference; doing it now keeps
        # that import away from an OpenGL context created later (MuJoCo + OSMesa segfaults otherwise)
        self.model(np.zeros((64, 64, 3), np.uint8), verbose=False, imgsz=64)
        self.depth: np.ndarray | None = None
        self.intrinsics = None
        self.last: Keypoints | None = None

    def detect(self, bgr: np.ndarray) -> Keypoints | None:
        kw = {"verbose": False, "conf": self.conf, "imgsz": self.imgsz}
        if self.device:
            kw["device"] = self.device
        r = self.model(bgr, **kw)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return None
        boxes = r.boxes.xyxy.cpu().numpy()
        kconf = r.keypoints.conf
        if kconf is None:
            return None
        kconf = kconf.cpu().numpy()
        enough = (kconf >= KEYPOINT_CONFIDENCE).sum(axis=1) >= self.min_kp
        if not enough.any():
            return None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(np.argmax(np.where(enough, areas, -1)))
        return Keypoints(
            r.keypoints.xy[i].cpu().numpy().astype(float),
            kconf[i].astype(float),
            None,
            tuple(float(v) for v in boxes[i]),
        )

    def process(self, bgr: np.ndarray, timestamp_s: float) -> PoseResult | None:
        kp = self.detect(bgr)
        self.last = kp
        if kp is None:
            return None
        return to_pose_result(kp, bgr.shape, self.depth, self.intrinsics)

    def close(self):
        pass


def to_pose_result(kp: Keypoints, img_shape, depth_m=None, intr=None) -> PoseResult:
    H, W = img_shape[:2]
    valid = kp.valid
    if depth_m is not None and intr is not None:
        kp.xyz = deproject(kp.px, valid, depth_m, intr, img_shape)
    image = np.zeros((33, 2))
    vis = np.zeros(33)
    world = np.zeros((33, 3))
    image[COCO_TO_MP] = kp.px / [W, H]
    vis[COCO_TO_MP] = kp.conf
    if kp.xyz is not None:
        P = kp.xyz.copy()
        bad = ~np.isfinite(P).all(axis=1)
        vis[np.array(COCO_TO_MP)[bad]] = 0.0
        P[bad] = 0.0
        hips = [P[i] for i in (L_HIP, R_HIP) if not bad[i]]
        origin = np.mean(hips, axis=0) if hips else np.nanmean(kp.xyz[np.isfinite(kp.xyz).all(1)], axis=0)
        world[COCO_TO_MP] = P - origin
        has_depth = True
    else:
        # no depth: a flat body at a nominal distance (scale from a 0.33 m torso); angles in the image plane only
        sh = (kp.px[L_SHO] + kp.px[R_SHO]) / 2
        hp = (kp.px[L_HIP] + kp.px[R_HIP]) / 2
        torso_px = max(float(np.linalg.norm(sh - hp)), 1.0)
        s = 0.33 / torso_px
        world[COCO_TO_MP, :2] = (kp.px - hp) * s
        has_depth = False
    res = PoseResult(image=image, world=world, visibility=vis)
    res.coco = kp
    res.has_depth = has_depth
    return res


def _download(url: str, dest: Path) -> None:
    import requests

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
