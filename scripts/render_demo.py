"""Render the recorded sim_demo.py session into video scenes (offline, from the recorded states).

    MUJOCO_GL=osmesa STRETCH_MUJOCO_MODELS=... uv run python scripts/render_demo.py --rec /tmp/demo --out /tmp/video
    ... --stills 120,190    # a few full-size frames at these session seconds, to check the layout first

Main view: an external camera following the robot, with the 360 lidar rays and the CBF body footprint drawn in the
scene. Insets: the head camera with the skeleton overlay, the postural / symmetry card, VR operator actions,
subtitles of everything spoken (robot and operator). Slow parts (homing, survey) are time-lapsed; the audio track
(espeak-ng WAVs mixed at the mapped times) is written as audio.wav.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

W, H, FPS = 1280, 720, 30
FONT = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
FONT_B = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
SR = 22050

CHAPTERS = {
    "homing": ("Power-on", "The arm homes only after the lidar confirms its sweep volume is clear"),
    "survey": (
        "360° survey",
        "Lidar SLAM + RGB-D keyframes map the room; the scene graph names the furniture",
    ),
    "find": ("Finding the child", "Head tracking with YOLOv8-Pose"),
    "observe_sitting": ("Observation", "3-D keypoints → RULA / REBA + left–right symmetry; spoken coaching"),
    "ppas": ("PPAS from VR", "The operator enters the PPAS stages with the headset panel, no keyboard"),
    "standing": ("Standing", "The operator sets the position from VR; indicators follow"),
    "fall": ("Fall check", "Impact + lying → “are you OK?”; the operator confirms from VR"),
    "teleop": ("Operator takes over", "VR teleoperation: the coach goes quiet, the operator drives"),
    "drive": (
        "Safety barrier",
        "Stick full forward toward the child: the CBF on the robot's measured footprint stops the base",
    ),
    "teleop_end": ("Back off", "The operator reverses and releases control"),
    "stow": ("End of session", "Arm back to rest, checking clearance on the way down"),
    "close": ("End of session", "Arm back to rest, checking clearance on the way down"),
}
MODES = {
    "autonomous": "AUTONOMOUS",
    "survey": "SURVEY",
    "teleop": "OPERATOR (VR)",
    "fall_response": "FALL CHECK",
    "safe_stop": "SAFE STOP",
}


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


class Timeline:
    """Session wall time <-> video time, with time-lapsed phases."""

    def __init__(self, events: list[dict], speeds: dict | None = None):
        ph = [e for e in events if e["kind"] == "phase"]
        self.t = [e["t"] for e in ph]
        self.speed = [float((speeds or {}).get(e["name"], e.get("speed", 1.0))) for e in ph]
        self.name = [e["name"] for e in ph]
        self.v = [0.0]
        for i in range(1, len(self.t)):
            self.v.append(self.v[-1] + (self.t[i] - self.t[i - 1]) / self.speed[i - 1])
        self.t0, self.duration = self.t[0], self.v[-1]

    def video(self, t: float) -> float:
        i = max(0, min(bisect.bisect_right(self.t, t) - 1, len(self.t) - 1))
        return self.v[i] + (t - self.t[i]) / self.speed[i]

    def wall(self, v: float) -> tuple[float, int]:
        i = max(0, min(bisect.bisect_right(self.v, v) - 1, len(self.v) - 1))
        return self.t[i] + (v - self.v[i]) * self.speed[i], i


def rounded(d: ImageDraw.ImageDraw, box, fill, r=12):
    d.rounded_rectangle(box, r, fill=fill)


def wrap(d, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        nxt = (cur + " " + w).strip()
        if d.textlength(nxt, font=f) <= width:
            cur = nxt
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class Renderer:
    def __init__(self, rec: Path, speeds: dict | None = None):
        import mujoco as mj

        from stretch_posture_coach import mujoco_sim as ms

        self.mj = mj
        self.rec = rec
        self.events = [json.loads(x) for x in open(rec / "events.jsonl") if x.strip()]
        self.steps = [json.loads(x) for x in open(rec / "steps.jsonl") if x.strip()]
        self.step_t = [s["t"] for s in self.steps]
        d = np.load(rec / "states.npz")
        self.st_wall, self.qpos, self.mpos, self.mquat = d["wall"], d["qpos"], d["mocap_pos"], d["mocap_quat"]
        self.tl = Timeline(self.events, speeds)
        poses = [
            {"name": "child_sit", "position": "sitting_slouched", "xy": [1.5, 0.0], "yaw": 0.0},
            {"name": "child_stand", "position": "standing", "xy": [20.0, 0.0], "yaw": 0.0},
            {"name": "child_lie", "position": "supine", "xy": [20.0, 3.0], "yaw": 0.0},
        ]
        m = ms.load_model(ms.find_models({}), {"poses": poses})
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.rgba.rangefinder[:] = [1.0, 0.35, 0.15, 0.55]
        self.m, self.d = m, mj.MjData(m)
        self.r = mj.Renderer(m, H, W)
        self.opt = mj.MjvOption()
        self.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False  # drawn below: sparse rays + every hit point
        self.lidar = []  # (sensordata address, site id) of the 360 rangefinders
        for k in range(m.nsensor):
            if m.sensor(k).name.startswith("base_lidar"):
                self.lidar.append((m.sensor_adr[k], m.sensor_objid[k]))
        self.opt.geomgroup[3] = 0
        self.cam = mj.MjvCamera()
        self.base_id = m.body("base_link").id
        self.speech = [e for e in self.events if e["kind"] == "speech"]
        self.panel = [e for e in self.events if e["kind"] in ("panel", "relay")]
        self._look = None
        self._cache = {}
        vd = rec / "vrview"  # the operator's headset view, if the session ran the VR client (vr_operator.py)
        self.vr_files = sorted(vd.glob("*.jpg"), key=lambda f: float(f.stem)) if vd.exists() else []
        self.vr_t = [float(f.stem) for f in self.vr_files]
        self._vr_cache = (None, None)

    # ---------------------------------------------------------------- 3-D view
    def sim_frame(self, t: float, v: float, phase: str, step: dict | None) -> np.ndarray:
        mj, m, d = self.mj, self.m, self.d
        i = min(max(0, bisect.bisect_left(self.st_wall, t)), len(self.st_wall) - 1)
        d.qpos[:] = self.qpos[i]
        d.mocap_pos[:] = self.mpos[i]
        d.mocap_quat[:] = self.mquat[i]
        mj.mj_forward(m, d)
        bp = d.xpos[self.base_id].copy()
        R = d.xmat[self.base_id].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        look = bp + np.array([0.75, -0.25, 0.45])
        if phase in ("homing", "stow", "close"):
            look = bp + np.array([0.0, -0.15, 0.6])
        self._look = look if self._look is None else 0.92 * self._look + 0.08 * look
        self.cam.lookat[:] = self._look
        zoom = {"homing": 3.2, "stow": 3.2, "close": 3.2, "drive": 3.8, "teleop": 4.0, "teleop_end": 4.0}.get(
            phase, 4.6
        )
        self.cam.distance = zoom if not hasattr(self, "_dist") else 0.95 * self._dist + 0.05 * zoom
        self._dist = self.cam.distance
        self.cam.azimuth = 58 + 18 * math.sin(v / 23.0)
        self.cam.elevation = -30 + 4 * math.sin(v / 31.0)
        self.r.update_scene(d, self.cam, self.opt)
        # lidar: every 4th ray as a faint line, every return as a dot (what the CBF and SLAM see)
        sc = self.r.scene
        for j, (adr, sid) in enumerate(self.lidar):
            dist = d.sensordata[adr]
            if dist < 0 or sc.ngeom >= sc.maxgeom - 2:
                continue
            o = d.site_xpos[sid]
            hit = o + dist * d.site_xmat[sid].reshape(3, 3)[:, 2]
            if j % 4 == 0:
                mj.mjv_connector(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_LINE, 1.0, o, hit)
                sc.geoms[sc.ngeom].rgba[:] = [1.0, 0.3, 0.2, 0.35]
                sc.ngeom += 1
            mj.mjv_initGeom(
                sc.geoms[sc.ngeom],
                mj.mjtGeom.mjGEOM_SPHERE,
                np.array([0.018, 0, 0]),
                hit,
                np.eye(3).flatten(),
                np.array([1.0, 0.15, 0.1, 1.0], np.float32),
            )
            sc.ngeom += 1
        # CBF footprint (base frame circles) projected on the floor; red when a barrier is active
        active = bool(
            step and (step.get("teleop") or {}).get("barrier") and step["teleop"]["barrier"].get("active")
        )
        rgba = np.array([0.95, 0.2, 0.2, 0.45] if active else [0.1, 0.85, 0.55, 0.35], np.float32)
        for c in (step or {}).get("circles", []):
            if sc.ngeom >= sc.maxgeom:
                break
            x, y, r = c
            p = bp + np.array(
                [math.cos(yaw) * x - math.sin(yaw) * y, math.sin(yaw) * x + math.cos(yaw) * y, 0]
            )
            p[2] = 0.006
            mj.mjv_initGeom(
                sc.geoms[sc.ngeom],
                mj.mjtGeom.mjGEOM_CYLINDER,
                np.array([r, 0.004, 0]),
                p,
                np.eye(3).flatten(),
                rgba,
            )
            sc.ngeom += 1
        return self.r.render()[:, :, ::-1].copy()  # BGR

    # ---------------------------------------------------------------- data at a time
    def step_at(self, t: float) -> dict | None:
        i = bisect.bisect_right(self.step_t, t) - 1
        return self.steps[i] if i >= 0 else None

    def headcam(self, step) -> np.ndarray | None:
        if step is None:
            return None
        k = step["k"]
        if k not in self._cache:
            self._cache = {k: cv2.imread(str(self.rec / "headcam" / f"{k:06d}.jpg"))}
        return self._cache[k]

    def vrview(self, t: float):
        i = bisect.bisect_right(self.vr_t, t) - 1
        if i < 0 or t - self.vr_t[i] > 2.0:
            return None
        if self._vr_cache[0] != i:
            self._vr_cache = (i, cv2.imread(str(self.vr_files[i])))
        return self._vr_cache[1]

    # ---------------------------------------------------------------- overlays
    def compose(self, v: float) -> np.ndarray:
        t, pi = self.tl.wall(v)
        phase = self.tl.name[pi]
        speed = self.tl.speed[pi]
        step = self.step_at(t)
        img = self.sim_frame(t, v, phase, step)
        hc = self.headcam(step)
        canvas = Image.fromarray(img[:, :, ::-1])
        d = ImageDraw.Draw(canvas, "RGBA")
        # head camera inset (top right)
        if hc is not None:
            s = 0.80
            hw, hh = int(hc.shape[1] * s), int(hc.shape[0] * s)
            x0, y0 = W - hw - 18, 44
            rounded(d, (x0 - 6, y0 - 26, x0 + hw + 6, y0 + hh + 6), (12, 14, 20, 215), 10)
            d.text(
                (x0 + 2, y0 - 22),
                "Head camera (D435i, simulated) · YOLOv8-Pose",
                font=font(13, True),
                fill=(220, 225, 235),
            )
            canvas.paste(
                Image.fromarray(cv2.resize(hc, (hw, hh), interpolation=cv2.INTER_AREA)[:, :, ::-1]), (x0, y0)
            )
            ybot = y0 + hh + 14
        else:
            ybot = 18
        # chapter card (top left)
        title, sub = CHAPTERS.get(phase, ("", ""))
        mode = MODES.get((step or {}).get("mode", ""), (step or {}).get("mode", "").upper()) or "STARTUP"
        lang = (step or {}).get("lang", "en").upper()
        fw = 560
        lines = wrap(d, sub, font(17), fw - 32)
        hcard = 64 + 24 * len(lines) + 34
        rounded(d, (18, 18, 18 + fw, 18 + hcard), (12, 14, 20, 210), 12)
        d.text((34, 28), title, font=font(26, True), fill=(255, 255, 255))
        for j, ln in enumerate(lines):
            d.text((34, 64 + 24 * j), ln, font=font(17), fill=(200, 206, 218))
        cy = 64 + 24 * len(lines) + 8
        x = 34
        for label, col in ((f"MODE  {mode}", (52, 120, 246)), (f"LANG  {lang}", (110, 110, 130))) + (
            ((f"TIME-LAPSE ×{speed:g}", (200, 130, 20)),) if speed > 1 else ()
        ):
            tw = d.textlength(label, font=font(13, True))
            rounded(d, (x, cy, x + tw + 18, cy + 24), col + (235,), 7)
            d.text((x + 9, cy + 4), label, font=font(13, True), fill=(255, 255, 255))
            x += tw + 28
        # postural / symmetry card under the inset
        ps = (step or {}).get("postural") or {}
        if step and phase not in ("homing", "survey") and ps:
            x0 = W - 18 - 440
            rows = []
            rows.append(
                f"{ps.get('position_label', '')}  ·  {ps.get('view_label', '')}  ·  3-D alignment vs gravity"
            )
            ma = ps.get("most_asym")
            met = ps.get("metrics") or {}
            if ma:
                rows.append(f"Most asymmetric: {ma['joint']}  {ma['deg']:.0f}°")
            if met.get("symmetry_index") is not None:
                rows.append(
                    f"Symmetry index: {met['symmetry_index']:.1f}°   RULA {step.get('rula') or '–'} · REBA {step.get('reba') or '–'}"
                )
            pp = ps.get("ppas_prompt") or ps.get("message")
            if pp:
                rows.append(f"PPAS: {pp}")
            hh = 36 + 22 * len(rows)
            if ybot + hh < 520:
                rounded(d, (x0, ybot, W - 18, ybot + hh), (12, 14, 20, 210), 10)
                d.text(
                    (x0 + 14, ybot + 8),
                    "Postural analysis (CP layer)",
                    font=font(14, True),
                    fill=(140, 200, 255),
                )
                for j, r_ in enumerate(rows):
                    d.text((x0 + 14, ybot + 32 + 22 * j), r_, font=font(15), fill=(230, 232, 238))
                ybot += hh + 10
        # teleop / CBF readout
        tel = (step or {}).get("teleop") or {}
        if tel.get("active"):
            x0 = W - 18 - 440
            b = tel.get("barrier") or {}
            note = tel.get("note") or ""
            rounded(
                d,
                (x0, ybot, W - 18, ybot + 74),
                (40, 12, 12, 220) if b.get("active") else (12, 14, 20, 210),
                10,
            )
            d.text(
                (x0 + 14, ybot + 8),
                "VR teleop · Control Barrier Function",
                font=font(14, True),
                fill=(255, 190, 120),
            )
            d.text(
                (x0 + 14, ybot + 30),
                f"base v = {tel.get('v', 0):+.2f} m/s   barrier h_min = {b.get('h_min', float('nan')):.2f}",
                font=font(15),
                fill=(235, 235, 240),
            )
            msg = note.split(";")[0] if note else "free path"
            d.text(
                (x0 + 14, ybot + 50),
                msg[:58],
                font=font(14),
                fill=(255, 150, 150) if b.get("active") else (170, 220, 170),
            )
            ybot += 84
        # the operator's headset view (bottom left)
        ty = H - 150
        sub_x0, sub_x1 = W / 2 - 520, W / 2 + 520
        vv = self.vrview(t)
        if vv is not None:
            vw, vh = 528, 297
            x0, y0 = 18, H - 18 - vh
            rounded(d, (x0 - 6, y0 - 28, x0 + vw + 6, y0 + vh + 6), (60, 30, 110, 225), 10)
            d.text(
                (x0 + 4, y0 - 23),
                "Operator's headset view (VR web client, live)",
                font=font(14, True),
                fill=(235, 225, 255),
            )
            canvas.paste(
                Image.fromarray(cv2.resize(vv, (vw, vh), interpolation=cv2.INTER_AREA)[:, :, ::-1]), (x0, y0)
            )
            ty = y0 - 28 - 46
            sub_x0, sub_x1 = x0 + vw + 22, W - 18
        # VR operator actions (toasts, 3 s of video)
        toasts = [e for e in self.panel if 0 <= v - self.tl.video(e["t"]) < 3.0]
        for e in toasts[-2:]:
            txt = (
                f"VR panel → {e['label']}"
                if e["kind"] == "panel"
                else f"Voice relay: “{e['heard']}” → “{e['said']}”"
            )
            tw = d.textlength(txt, font=font(17, True))
            rounded(d, (18, ty, 18 + tw + 52, ty + 36), (120, 60, 200, 230), 10)
            d.ellipse((30, ty + 12, 42, ty + 24), fill=(255, 255, 255))
            d.text((52, ty + 7), txt, font=font(17, True), fill=(255, 255, 255))
            ty -= 44
        # subtitles of what is being spoken
        subs = [e for e in self.speech if 0 <= v - self.tl.video(e["t0"]) < e["dur"] + 0.4]
        if subs:
            e = subs[-1]
            who = "Stretch" if e["who"] == "robot" else "Operator (VR mic)"
            f = font(24 if sub_x1 - sub_x0 > 900 else 21, True)
            lines = wrap(d, e["text"], f, sub_x1 - sub_x0 - 40)
            lh = 32 if f.size == 24 else 28
            hh = 20 + lh * len(lines) + 26
            y0 = H - 22 - hh
            cx = (sub_x0 + sub_x1) / 2
            rounded(d, (sub_x0, y0, sub_x1, H - 22), (0, 0, 0, 190), 12)
            col = (120, 210, 255) if e["who"] == "robot" else (255, 190, 90)
            d.text((sub_x0 + 20, y0 + 8), f"{who} · {e['lang'].upper()}", font=font(14, True), fill=col)
            for j, ln in enumerate(lines):
                tw = d.textlength(ln, font=f)
                d.text((cx - tw / 2, y0 + 28 + lh * j), ln, font=f, fill=(255, 255, 255))
        return np.array(canvas)[:, :, ::-1]

    # ---------------------------------------------------------------- audio
    def audio(self, path: Path, offset_s: float, total_s: float) -> None:
        buf = np.zeros(int((total_s + 1) * SR), np.float32)
        for e in self.speech:
            with wave.open(e["wav"]) as w:
                assert w.getframerate() == SR, w.getframerate()
                a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            i = int((offset_s + self.tl.video(e["t0"])) * SR)
            n = min(len(a), len(buf) - i)
            if n > 0:
                buf[i : i + n] += a[:n] * (0.9 if e["who"] == "robot" else 0.75)
        buf = np.clip(buf, -1, 1)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((buf * 32767).astype(np.int16).tobytes())


def encode(frames, path: Path) -> None:
    tmp = path.with_name(path.stem + ".part.mp4")
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() == 0:
        tmp.rename(path)
    else:
        raise RuntimeError(f"ffmpeg failed for {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default="/tmp/demo")
    ap.add_argument("--out", default="/tmp/video")
    ap.add_argument("--stills", default="")
    ap.add_argument("--chunk-s", type=float, default=20.0)
    ap.add_argument("--speed", default="", help="time-lapse overrides per phase, e.g. find=6,drive=3")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    speeds = {k: float(v) for k, v in (x.split("=") for x in a.speed.split(",") if x)}
    R = Renderer(Path(a.rec), speeds)
    if a.stills:
        for s in a.stills.split(","):
            v = R.tl.video(R.tl.t0 + float(s))
            R._look = None
            cv2.imwrite(
                str(out / f"still_{float(s):05.0f}.jpg"), R.compose(v), [cv2.IMWRITE_JPEG_QUALITY, 92]
            )
        print(f"video length {R.tl.duration:.1f} s")
        return
    n = int(R.tl.duration * FPS)
    chunk = int(a.chunk_s * FPS)
    for c0 in range(0, n, chunk):
        path = out / f"main_{c0 // chunk:03d}.mp4"
        if path.exists():
            continue
        R._look = None if c0 == 0 else R._look
        encode((R.compose(k / FPS) for k in range(c0, min(n, c0 + chunk))), path)
        print("wrote", path, flush=True)
    R.audio(out / "main_audio.wav", 0.0, R.tl.duration)
    (out / "main.json").write_text(json.dumps({"duration": n / FPS}))


if __name__ == "__main__":
    main()
