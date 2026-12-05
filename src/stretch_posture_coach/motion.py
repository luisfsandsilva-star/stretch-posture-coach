"""Start and end of a session for the arm: home it, bring it to its ready pose, and put it back to rest,
checking for obstacles first and moving the joints in an order that cannot sweep the arm into anything.

Start (``startup``):
  1. head to the front;
  2. if the robot is not homed: homing moves the lift and extends the arm fully (stretch_body's ``robot.home()``),
     so first check the arm's sweep volume (to the robot's right, -y, out to the full reach) for obstacles in the
     lidar scan and the voxel map; refuse and say why if anything is there;
  3. ready pose (lift 0.6 m, arm in, wrist straight): lift first (the folded gripper rises over the base), then
     unfold the wrist (the gripper swings out 0.27 m on the arm side: checked at that height), then the pitch.

End (``shutdown``): the inverse, ending in Hello Robot's stow pose:
  1. stop the base, retract the arm (motion toward the robot, always safe),
  2. fold the wrist over the base (yaw 3.14, pitch -0.4),
  3. lower the lift to 0.23 m, checking the column under the arm and gripper and stopping above any obstacle,
  4. head to rest.
Each step waits until the joints arrive (or times out) and stops if the runstop is pressed.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from .body import HEAD_REST, POSES, StretchBody
from .i18n import t

log = logging.getLogger(__name__)


class ArmMotion:
    def __init__(self, robot, world=None, say=None, lang: str = "en", cfg: dict | None = None):
        self.robot, self.world = robot, world
        self.say = say or (lambda text: None)
        self.lang = lang
        c = cfg or {}
        self.timeout = float(c.get("step_timeout_s", 20.0))
        self.clearance = float(c.get("clearance_m", 0.10))
        self.body = getattr(getattr(world, "cbf", None), "body", None) or StretchBody()
        self.log: list[dict] = []

    # ---------------------------------------------------------------- obstacles
    def _points(self) -> np.ndarray | None:
        """Base-frame obstacle points (x, y, z) from the lidar and the voxel map; None = no obstacle data (no
        lidar, or it stopped sending scans), which every check treats as "not clear"."""
        w = self.world
        pts = w.obstacle_points() if w is not None and hasattr(w, "obstacle_points") else None
        if pts is None:
            return None
        if not len(pts):
            return np.zeros((0, 3))
        p = np.asarray(pts, float)
        if p.shape[1] == 2:
            p = np.column_stack([p, np.full(len(p), self.body.dims.lidar_z)])
        return p

    def _no_data(self) -> dict:
        msg = t("robot.no_obstacle_data", self.lang)
        log.warning(msg)
        self.say(msg)
        return {"ok": False, "reason": "no obstacle data", "detail": msg}

    def blocked(self, x: tuple, y: tuple, z: tuple, pts=None) -> np.ndarray:
        """Obstacle points inside the axis-aligned box (base frame), inflated by the clearance. Callers check
        for missing data first (``_points() is None``)."""
        p = self._points() if pts is None else pts
        if p is None:
            p = np.zeros((0, 3))
        c = self.clearance
        m = (
            (p[:, 0] > x[0] - c)
            & (p[:, 0] < x[1] + c)
            & (p[:, 1] > y[0] - c)
            & (p[:, 1] < y[1] + c)
            & (p[:, 2] > z[0] - c)
            & (p[:, 2] < z[1] + c)
        )
        return p[m]

    def homing_volume(self) -> tuple:
        """Where homing moves the arm: full extension at the lift's homing height, gripper unfolded."""
        d = self.body.dims
        reach = d.wrist_xy0[1] - 0.52 - d.gripper_len
        return ((d.arm_x[0] - 0.05, d.arm_x[1] + 0.05), (reach, d.base_y[0]), (0.25, 1.15))

    def _where(self, pts: np.ndarray) -> str:
        q = pts[np.argmin(np.hypot(pts[:, 0], pts[:, 1]))]
        return f"{len(pts)} points, nearest at x {q[0]:+.2f} y {q[1]:+.2f} z {q[2]:.2f} m"

    # ---------------------------------------------------------------- motion
    def _wait(self, targets: dict, tol: float = 0.03) -> bool:
        r = self.robot
        t0 = time.monotonic()
        time.sleep(0.1)
        while time.monotonic() - t0 < self.timeout:
            if getattr(r, "runstop", False):
                return False
            j = getattr(r, "joints", None) or {}
            if all(
                k in j and abs(float(j[k]) - v) < (tol if k in ("lift", "arm") else 0.08)
                for k, v in targets.items()
            ):
                return True
            time.sleep(0.05)
        log.warning("arm motion timed out waiting for %s", targets)
        return False

    def _move(self, **targets) -> bool:
        self.robot.set_joints(**targets)
        ok = self._wait(targets)
        self.log.append({"targets": targets, "ok": ok, "t": time.time()})
        return ok

    def _head(self, pan: float, tilt: float) -> None:
        if hasattr(self.robot, "move_head"):
            self.robot.move_head(pan, tilt)

    # ---------------------------------------------------------------- sequences
    def startup(self, home: bool = True) -> dict:
        r = self.robot
        if not getattr(r, "has_arm", False):
            return {"ok": False, "reason": "no arm"}
        self._head(HEAD_REST["pan"], HEAD_REST["tilt"])
        if home and getattr(r, "homed", None) is False:
            # decide on what the sensors see, not on "nothing seen yet": wait a little for the first scans
            t0 = time.monotonic()
            pts = self._points()
            while pts is None and time.monotonic() - t0 < float(getattr(self, "data_wait_s", 5.0)):
                time.sleep(0.1)
                pts = self._points()
            if pts is None:  # homing extends the arm fully: never do it without seeing the sweep
                return self._no_data()
            hit = self.blocked(*self.homing_volume(), pts=pts)
            if len(hit):
                msg = t("robot.home_blocked", self.lang, x=self._where(hit))
                log.warning(msg)
                self.say(msg)
                return {"ok": False, "reason": "blocked", "detail": msg}
            self.say(t("robot.homing", self.lang))
            r.home()
            t0 = time.monotonic()
            while not getattr(r, "homed", False) and time.monotonic() - t0 < 120:
                if getattr(r, "runstop", False):
                    return {"ok": False, "reason": "runstop"}
                time.sleep(0.2)
            if not getattr(r, "homed", False):
                return {"ok": False, "reason": "homing did not finish"}
        if not getattr(r, "homed", True):
            return {"ok": False, "reason": "not homed"}
        ready = POSES["ready"]
        j = getattr(r, "joints", None) or {}
        if abs(float(j.get("wrist_yaw", 0.0))) > 0.3:  # folded: raise first, then unfold where it is clear
            if not self._move(lift=ready["lift"]):
                return {"ok": False, "reason": "lift"}
            d = self.body.dims
            z = ready["lift"] + d.gripper_dz[0], ready["lift"] + d.gripper_dz[1]
            pts = self._points()
            if pts is None:  # unfolding swings the gripper out: only where it was seen to be clear
                return self._no_data()
            hit = self.blocked(
                (d.wrist_xy0[0] - 0.1, d.wrist_xy0[0] + 0.1),
                (d.wrist_xy0[1] - d.gripper_len, d.base_y[0]),
                z,
                pts=pts,
            )
            if len(hit):
                msg = t("robot.home_blocked", self.lang, x=self._where(hit))
                self.say(msg)
                return {"ok": False, "reason": "blocked", "detail": msg}
        ok = (
            self._move(lift=ready["lift"], arm=ready["arm"])
            and self._move(wrist_yaw=ready["wrist_yaw"])
            and self._move(wrist_pitch=ready["wrist_pitch"], wrist_roll=ready["wrist_roll"])
        )
        if ok:
            self.say(t("robot.ready", self.lang))
        return {"ok": ok}

    def shutdown(self) -> dict:
        r = self.robot
        if not getattr(r, "has_arm", False) or not getattr(r, "homed", True):
            self._head(HEAD_REST["pan"], HEAD_REST["tilt"])
            return {"ok": False, "reason": "no arm or not homed"}
        self.say(t("robot.stowing", self.lang))
        if hasattr(r, "drive"):
            r.drive(0.0, 0.0)
        stow = POSES["stow"]
        if not self._move(arm=0.0):
            return {"ok": False, "reason": "arm"}
        if not self._move(wrist_pitch=stow["wrist_pitch"], wrist_roll=stow["wrist_roll"]):
            return {"ok": False, "reason": "wrist"}
        if not self._move(wrist_yaw=stow["wrist_yaw"]):
            return {"ok": False, "reason": "wrist"}
        # lower the lift: the arm and folded gripper sit over the base; anything below them stops the descent
        d = self.body.dims
        lift = float((getattr(r, "joints", None) or {}).get("lift", stow["lift"]))
        target = stow["lift"]
        pts = self._points()
        if pts is None:  # can't see under the arm: leave the lift where it is
            self._no_data()
            self._head(HEAD_REST["pan"], HEAD_REST["tilt"])
            return {"ok": False, "reason": "no obstacle data", "lift": lift}
        hit = self.blocked(
            d.arm_x, (d.wrist_xy0[1] - 0.05, d.arm_y0), (d.base_h + 0.02, lift + d.arm_dz[0]), pts=pts
        )
        if len(hit):
            top = float(hit[:, 2].max())
            target = max(target, top - d.gripper_dz[0] + self.clearance)
            msg = t("robot.stow_blocked", self.lang, x=self._where(hit))
            log.warning(msg)
            self.say(msg)
        if target < lift - 0.005 and not self._move(lift=min(target, lift)):
            return {"ok": False, "reason": "lift"}
        self._head(HEAD_REST["pan"], HEAD_REST["tilt"])
        self.say(t("robot.stowed", self.lang))
        return {"ok": True, "lift": target}


def degrees(x: float) -> float:  # small helper for logs
    return math.degrees(x)
