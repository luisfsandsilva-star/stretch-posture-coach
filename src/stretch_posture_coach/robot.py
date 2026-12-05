"""Bridge to the Stretch head (pan/tilt) and, for follow mode, the mobile base, through ``robot_helper.py``
running on the robot's system python."""

from __future__ import annotations

import collections
import json
import logging
import math
import shutil
import subprocess
import threading
import time
from importlib import resources

log = logging.getLogger(__name__)


_HEAD_KEYS = {"pan", "tilt", "runstop", "base_x", "base_y", "base_theta", "homed", "homing"}


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def stretch_body_available(python: str = "/usr/bin/python3") -> bool:
    exe = shutil.which(python) or python
    try:
        r = subprocess.run([exe, "-c", "import stretch_body.head"], capture_output=True, timeout=20)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class NullHead:
    """Used when no robot is available. Reports a fixed camera pitch."""

    available = False
    has_base = False
    has_arm = False
    homed = None
    runstop = None
    joints: dict = {}

    def __init__(self, pitch_deg: float = 0.0):
        self._tilt = math.radians(pitch_deg)

    @property
    def tilt(self) -> float | None:
        return self._tilt

    @property
    def pan(self) -> float | None:
        return None

    def track(self, target_xy, now: float) -> None:
        pass

    def look(self, pan: float, tilt: float, now: float) -> None:
        pass

    def base_rotate(self, rad: float, compensate_head: bool = True) -> None:
        pass

    def base_translate(self, meters: float) -> None:
        pass

    def drive(self, v: float, w: float) -> None:
        pass

    def set_joints(self, **targets) -> None:
        pass

    def gripper(self, pct: float) -> None:
        pass

    def hold(self) -> None:
        pass

    def move_head(self, pan: float, tilt: float) -> None:
        pass

    def home(self) -> None:
        pass

    def cancel_motion(self) -> None:
        pass

    def close(self) -> None:
        pass


class StretchHead:
    available = True

    def __init__(self, cfg: dict, base: bool = False):
        self.cfg = cfg
        helper = resources.files("stretch_posture_coach").joinpath("robot_helper.py")
        python = shutil.which(cfg.get("python", "/usr/bin/python3")) or cfg.get("python", "/usr/bin/python3")
        self._proc = subprocess.Popen(
            [python, str(helper), *(["--base"] if base else [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._pan: float | None = None
        self._tilt: float | None = None
        self.runstop: bool | None = None
        self.has_base = False
        self.has_arm = False
        self.homed: bool | None = None
        self.joints: dict = {}  # lift, arm, wrist_*, gripper, *_effort (whole-robot mode)
        self._send_lock = threading.Lock()
        self.base_x: float | None = None
        self.base_y: float | None = None
        self.base_theta: float | None = None
        self._ready = threading.Event()
        self.error: str | None = None
        self._stderr: collections.deque[str] = collections.deque(maxlen=20)
        self._reader = threading.Thread(target=self._read, daemon=True, name="head-reader")
        self._reader.start()
        threading.Thread(target=self._drain_stderr, daemon=True, name="head-stderr").start()
        if not self._ready.wait(timeout=25):
            err = self.error or self._stderr_tail() or "timeout waiting for robot_helper"
            self.close()
            raise RuntimeError(f"Stretch head unavailable: {err}")
        if self.error:
            self.close()
            raise RuntimeError(f"Stretch head unavailable: {self.error}")
        self._last_cmd = 0.0
        if cfg.get("initial_pan") is not None or cfg.get("initial_tilt") is not None:
            self._send({"cmd": "move_to", "pan": cfg.get("initial_pan"), "tilt": cfg.get("initial_tilt")})

    def _drain_stderr(self):
        assert self._proc.stderr is not None
        for line in self._proc.stderr:  # keep the pipe from filling up and blocking the helper
            self._stderr.append(line.rstrip())

    def _stderr_tail(self) -> str:
        return " | ".join(list(self._stderr)[-5:])

    def _read(self):
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue  # stretch_body may print log lines
            if "error" in msg:
                self.error = msg["error"]
                self._ready.set()
            elif msg.get("ready"):
                self.has_base = bool(msg.get("base"))
                self.has_arm = bool(msg.get("arm"))
                self.homed = msg.get("homed")
                self._ready.set()
            elif "warning" in msg:
                log.warning("robot: %s", msg["warning"])
            else:
                self._pan, self._tilt = msg.get("pan"), msg.get("tilt")
                self.runstop = msg.get("runstop")
                self.base_x, self.base_y = msg.get("base_x"), msg.get("base_y")
                self.base_theta = msg.get("base_theta")
                if "homed" in msg:
                    self.homed = msg.get("homed")
                self.joints = {k: v for k, v in msg.items() if k not in _HEAD_KEYS}

    def _send(self, obj: dict):
        if self._proc.poll() is not None or self._proc.stdin is None:
            return
        try:
            with self._send_lock:  # pipeline, follow and teleop threads all talk to the helper
                self._proc.stdin.write(json.dumps(obj) + "\n")
                self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    @property
    def pan(self) -> float | None:
        return self._pan

    @property
    def tilt(self) -> float | None:
        return self._tilt

    def track(self, target_xy: tuple[float, float] | None, now: float) -> None:
        """Proportional pan/tilt step toward ``target_xy`` (normalized image coords of the upright image)."""
        c = self.cfg
        if target_xy is None or not c.get("head_tracking", True):
            return
        if not (_finite(target_xy[0]) and _finite(target_xy[1])):
            return
        if now - self._last_cmd < 1.0 / float(c.get("track_hz", 4)):
            return
        ex, ey = target_xy[0] - 0.5, target_xy[1] - 0.5
        db = float(c.get("deadband", 0.08))
        gain, max_step = float(c.get("gain", 0.5)), float(c.get("max_step_rad", 0.12))
        dpan = dtilt = 0.0
        if abs(ex) > db:
            dpan = float(c.get("pan_sign", -1)) * gain * ex * math.radians(float(c.get("hfov_deg", 42)))
        if abs(ey) > db:
            dtilt = float(c.get("tilt_sign", -1)) * gain * ey * math.radians(float(c.get("vfov_deg", 69)))
        dpan = max(-max_step, min(max_step, dpan))
        dtilt = max(-max_step, min(max_step, dtilt))
        if dpan or dtilt:
            self._send({"cmd": "move_by", "pan": dpan, "tilt": dtilt})
            self._last_cmd = now

    def look(self, pan: float, tilt: float, now: float) -> None:
        """Point the head at an absolute pan/tilt (VR telepresence). Rate-limited, with a small deadband."""
        if now - getattr(self, "_last_look", -1e9) < 0.1:
            return
        last = getattr(self, "_last_look_target", None)
        if last and abs(last[0] - pan) < 0.02 and abs(last[1] - tilt) < 0.02:
            return
        if not (_finite(pan) and _finite(tilt)):
            return
        tilt = max(-1.3, min(0.4, tilt))
        self._send({"cmd": "move_to", "pan": pan, "tilt": tilt})
        self._last_look, self._last_look_target = now, (pan, tilt)

    def move_head(self, pan: float | None, tilt: float | None) -> None:
        """Absolute head target right now (no rate limit / deadband); None leaves that joint where it is."""
        if (pan is not None and not _finite(pan)) or (tilt is not None and not _finite(tilt)):
            return
        self._send({"cmd": "move_to", "pan": pan, "tilt": tilt})

    def base_rotate(self, rad: float, compensate_head: bool = True) -> None:
        """Rotate the base (CCW positive). Optionally counter-pan the head so the camera keeps looking at the
        same spot while the body turns underneath it."""
        if not self.has_base or not rad or not _finite(rad):
            return
        self._send({"cmd": "base", "rotate": rad})
        if compensate_head:
            self._send({"cmd": "move_by", "pan": -rad, "tilt": 0.0})

    def base_translate(self, meters: float) -> None:
        if not self.has_base or not meters or not _finite(meters):
            return
        self._send({"cmd": "base", "translate": meters})

    # ---------------------------------------------------------------- expert teleop (whole-robot mode)
    def drive(self, v: float, w: float) -> None:
        """Base velocity (m/s, rad/s). Must be repeated: the helper stops the base 0.3 s after the last one.
        A non-finite value becomes a stop."""
        if self.has_base:
            if not (_finite(v) and _finite(w)):
                v = w = 0.0
            self._send({"cmd": "drive", "v": float(v), "w": float(w)})

    def set_joints(self, **targets) -> None:
        """Absolute targets for lift / arm (m) and wrist_yaw / wrist_pitch / wrist_roll (rad). A message with a
        non-finite target is dropped whole."""
        if self.has_arm:
            t = {k: float(v) for k, v in targets.items() if v is not None}
            if t and all(map(_finite, t.values())):
                self._send({"cmd": "joints", **t})

    def gripper(self, pct: float) -> None:
        if self.has_base and _finite(pct):
            self._send({"cmd": "gripper", "pos": float(pct)})

    def hold(self) -> None:
        if self.has_base:
            self._send({"cmd": "hold"})

    def home(self) -> None:
        """Start stretch_body's homing (lift, arm, wrist, gripper) in the helper; ``homed`` turns True when done.
        The caller is responsible for checking that the arm's sweep is clear (``motion.ArmMotion``)."""
        if self.has_base:
            self._send({"cmd": "home"})

    def cancel_motion(self) -> None:
        """Stop whatever the base and arm are doing now (an in-flight follow / survey step, an arm sequence)."""
        self.hold()

    def close(self) -> None:
        self._send({"cmd": "quit"})
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()


def make_head(robot_cfg: dict, camera_pitch_deg: float = 0.0, base: bool = False):
    """Return a StretchHead (with mobile base access if ``base``) or a NullHead when no robot is available."""
    enabled = robot_cfg.get("enabled", "auto")
    if enabled is False or str(enabled).lower() == "false":
        return NullHead(camera_pitch_deg)
    python = robot_cfg.get("python", "/usr/bin/python3")
    if str(enabled).lower() == "auto" and not stretch_body_available(python):
        log.info("stretch_body not found for %s; running without robot head control", python)
        return NullHead(camera_pitch_deg)
    try:
        return StretchHead(robot_cfg, base=base)
    except Exception as e:
        if enabled is True or str(enabled).lower() == "true":
            raise
        log.warning("%s; continuing without head control", e)
        return NullHead(camera_pitch_deg)


def wait_for_tilt(head, timeout_s: float = 2.0) -> float | None:
    end = time.monotonic() + timeout_s
    while head.tilt is None and time.monotonic() < end:
        time.sleep(0.05)
    return head.tilt
