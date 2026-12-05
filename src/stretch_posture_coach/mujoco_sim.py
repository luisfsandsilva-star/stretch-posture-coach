"""MuJoCo simulation of Stretch 3 in a furnished room with a posable child mannequin.

Physics, the 360 lidar rangefinders and the head RGB-D camera of Hello Robot's MuJoCo model (``stretch.xml``, as
in the stretch_mujoco digital twin used by the cerebral-palsy project) replace the hardware behind the SAME
interfaces as the real robot, so the whole coach runs unchanged on top:

  * ``SimStretch`` is a ``robot.StretchHead`` whose ``_send`` executes the JSON protocol of ``robot_helper.py``
    (move_to/move_by, base steps, drive, joints, gripper, hold, home, pose) on the simulated robot, and reports
    pan/tilt, odometry and joints the same way. Follow mode, VR teleop, the survey and the barrier filter (CBF)
    drive it exactly as they drive Stretch.
  * ``make_lidar()`` returns a lidar thread fed by the 360 rangefinders (one per degree at 0.166 m, like the
    RPLidar A1), producing the same ``lidar.Scan`` the SLAM front end reads.
  * ``SimCamera`` is a ``camera.FrameSource``: head D435i colour + aligned depth in metres, with intrinsics.
  * Contacts between the robot and anything but the floor are COLLISIONS: counted, kept with time and place, and
    shown in VR - the ground truth for the collision-avoidance layer.

Rendering needs OpenGL: a GPU (``MUJOCO_GL=egl``) or software (``MUJOCO_GL=osmesa``, slower). The model files come
from ``sim.model_dir``, ``$STRETCH_MUJOCO_MODELS``, or an installed ``stretch_mujoco`` package.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .camera import FrameSource, Intrinsics
from .lidar import Scan
from .robot import StretchHead

log = logging.getLogger(__name__)

WHEEL_RADIUS = 0.1016 / 2
WHEEL_SEP = 0.3153
GRIPPER_SIM = (-0.02, 0.04)  # sim finger slide range for gripper -100..100 %
SPEED = {
    "lift": 0.15,
    "arm": 0.15,
    "wrist_yaw": 1.0,
    "wrist_pitch": 1.0,
    "wrist_roll": 1.0,
    "head_pan": 1.5,
    "head_tilt": 1.5,
}  # max joint speeds (units/s), as the helper's teleop speeds
LIMITS = {
    "lift": (0.0, 1.1),
    "arm": (0.0, 0.52),
    "wrist_yaw": (-1.39, 4.42),
    "wrist_pitch": (-1.57, 0.56),
    "wrist_roll": (-3.14, 3.14),
    "head_pan": (-4.04, 1.73),
    "head_tilt": (-1.53, 0.79),
}


def find_models(cfg: dict | None = None) -> Path:
    c = cfg or {}
    cands = [c.get("model_dir"), os.environ.get("STRETCH_MUJOCO_MODELS")]
    try:
        import stretch_mujoco

        cands.append(Path(stretch_mujoco.__file__).parent / "models")
    except Exception:
        pass
    for p in cands:
        if p and (Path(p) / "stretch.xml").exists():
            return Path(p)
    raise FileNotFoundError(
        "Stretch MuJoCo model not found. Set sim.model_dir (or $STRETCH_MUJOCO_MODELS) to the folder with "
        "stretch.xml, e.g. <Postural-Analysis-for-Cerebral-Palsy-with-Stretch-3>/stretch_mujoco_digital_twin/"
        "stretch_mujoco/models, or install hello-robot's stretch_mujoco."
    )


# ---------------------------------------------------------------------------------------------- mannequin
COL = {
    "skin": "0.88 0.68 0.55 1",
    "shirt": "0.24 0.47 0.78 1",
    "pants": "0.20 0.20 0.28 1",
    "hair": "0.24 0.16 0.12 1",
    "shoes": "0.12 0.12 0.12 1",
    "eye": "0.05 0.05 0.05 1",
    "mouth": "0.67 0.31 0.31 1",
}

# keypoints (m) in the mannequin frame: the child faces -x (toward a robot on its -x side), its left is -y.
# Standing: the flexed posture of the CP report's mannequin (right elbow ~100 deg, hips and knees semi-flexed).
STANDING = {
    "head": (-0.03, 0.00, 0.99),
    "neck": (-0.02, 0.00, 0.88),
    "pelvis": (0.00, 0.00, 0.56),
    "r_shoulder": (-0.02, 0.14, 0.84),
    "l_shoulder": (-0.02, -0.14, 0.84),
    "r_elbow": (-0.02, 0.17, 0.63),
    "l_elbow": (-0.02, -0.17, 0.63),
    "r_wrist": (-0.13, 0.30, 0.68),
    "l_wrist": (-0.08, -0.20, 0.44),
    "r_hip": (0.00, 0.08, 0.55),
    "l_hip": (0.00, -0.08, 0.55),
    "r_knee": (-0.08, 0.09, 0.30),
    "l_knee": (-0.06, -0.09, 0.30),
    "r_ankle": (0.00, 0.09, 0.06),
    "l_ankle": (0.00, -0.09, 0.06),
}


def _pose_points(position: str) -> dict:
    P = {k: np.array(v, float) for k, v in STANDING.items()}
    if position == "standing":
        return P
    if position == "sitting_slouched":  # the sitting child leaning forward with the head down (coaching cue)
        P = _pose_points("sitting")
        piv = P["pelvis"].copy()

        def lean(v, deg):
            c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            d = v - piv
            return piv + np.array([c * d[0] - s_ * d[2], d[1], s_ * d[0] + c * d[2]])

        for k in ("head", "neck", "r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_wrist", "l_wrist"):
            P[k] = lean(P[k], 28)
        n = P["neck"]
        P["head"] = n + (
            lambda d: np.array(
                [np.cos(0.5) * d[0] - np.sin(0.5) * d[2], d[1], np.sin(0.5) * d[0] + np.cos(0.5) * d[2]]
            )
        )(P["head"] - n)
        return P
    if position == "sitting":  # on a child's chair: seat 0.30 m
        up = 0.38 - P["pelvis"][2]
        for k in (
            "head",
            "neck",
            "pelvis",
            "r_shoulder",
            "l_shoulder",
            "r_elbow",
            "l_elbow",
            "r_wrist",
            "l_wrist",
            "r_hip",
            "l_hip",
        ):
            P[k] = P[k] + [0.02, 0, up]
        for s, y in (("r", 0.09), ("l", -0.09)):
            P[f"{s}_knee"] = np.array([-0.28, y, 0.38])
            P[f"{s}_ankle"] = np.array([-0.30, y, 0.06])
        return P
    # lying on a floor mat along the y axis (head +y), face up (supine) or down (prone)
    out = {}
    for k, v in P.items():
        x, y, z = v
        if position == "supine":
            out[k] = np.array([y * 1.0, z - 0.56, 0.10 - x * 0.6])
        else:  # prone
            out[k] = np.array([-y * 1.0, z - 0.56, 0.10 + x * 0.6])
    return out


def _frame(position: str):
    """(face, left) unit vectors of the mannequin in its own frame for a position."""
    if position in ("standing", "sitting", "sitting_slouched"):
        return np.array([-1.0, 0, 0]), np.array([0, -1.0, 0])
    if position == "supine":
        return np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    return np.array([0, 0, -1.0]), np.array([-1.0, 0, 0])


def mannequin_xml(position: str = "standing", pos=(1.5, 0.0), yaw: float = 0.0, name: str = "child") -> str:
    """A mocap body (moved by the program, not by physics) built like the CP report's mannequin (wide flat torso,
    shoulder and hip volumes, ears, nose, mouth, hair, shoes) so YOLOv8-Pose sees a person; it collides with the
    robot."""
    prefix = name
    P = _pose_points(position)
    face, left = _frame(position)
    col = 'contype="1" conaffinity="1"'
    nocol = 'contype="0" conaffinity="0"'

    def f3(v):
        return f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}"

    def cap(a, b, r, mat, name, collide=True):
        return (
            f'<geom name="{prefix}_{name}" type="capsule" fromto="{f3(P[a])} {f3(P[b])}" size="{r}" '
            f'rgba="{COL[mat]}" {col if collide else nocol}/>'
        )

    def ell(center, z_axis, x_axis, size, mat, name=None, collide=False):
        z = np.asarray(z_axis, float)
        z = z / np.linalg.norm(z)
        x = np.asarray(x_axis, float)
        x = x - np.dot(x, z) * z
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        nm = f'name="{prefix}_{name}" ' if name else ""
        return (
            f'<geom {nm}type="ellipsoid" pos="{f3(center)}" xyaxes="{f3(x)} {f3(y)}" '
            f'size="{size[0]:.3f} {size[1]:.3f} {size[2]:.3f}" rgba="{COL[mat]}" {col if collide else nocol}/>'
        )

    mid_sh = (P["l_shoulder"] + P["r_shoulder"]) / 2
    axis = P["neck"] - P["pelvis"]
    L = float(np.linalg.norm(axis))
    g = [
        ell((P["pelvis"] + P["neck"]) / 2, axis, face, (0.075, 0.13, L / 2 + 0.03), "shirt", "torso", True),
        ell(P["pelvis"], axis, face, (0.09, 0.13, 0.08), "pants", "hips", True),
        cap("neck", "head", 0.04, "skin", "neck"),
    ]
    h = P["head"]
    up = h - P["neck"]
    up = up / np.linalg.norm(up)
    g.append(ell(h, up, face, (0.085, 0.081, 0.094), "skin", "head", True))
    g.append(ell(h - face * 0.02 + up * 0.035, up, face, (0.082, 0.082, 0.066), "hair"))
    for sgn in (1, -1):
        g.append(
            f'<geom type="sphere" pos="{f3(h + face * 0.078 + left * 0.03 * sgn + up * 0.01)}" size="0.012" '
            f'rgba="{COL["eye"]}" {nocol}/>'
        )
        g.append(
            f'<geom type="sphere" pos="{f3(h + left * 0.085 * sgn)}" size="0.02" rgba="{COL["skin"]}" {nocol}/>'
        )
    g.append(
        f'<geom type="sphere" pos="{f3(h + face * 0.085 - up * 0.02)}" size="0.014" rgba="{COL["skin"]}" {nocol}/>'
    )
    g.append(ell(h + face * 0.075 - up * 0.05, face, left, (0.008, 0.026, 0.008), "mouth"))
    for s in ("l", "r"):
        g.append(
            f'<geom type="sphere" pos="{f3(P[f"{s}_shoulder"])}" size="0.05" rgba="{COL["shirt"]}" {nocol}/>'
        )
        g += [
            cap(f"{s}_shoulder", f"{s}_elbow", 0.035, "shirt", f"{s}_upperarm"),
            cap(f"{s}_elbow", f"{s}_wrist", 0.03, "skin", f"{s}_forearm"),
            cap(f"{s}_hip", f"{s}_knee", 0.05, "pants", f"{s}_thigh"),
            cap(f"{s}_knee", f"{s}_ankle", 0.04, "pants", f"{s}_shin"),
        ]
        g.append(ell(P[f"{s}_wrist"], P[f"{s}_wrist"] - P[f"{s}_elbow"], face, (0.035, 0.025, 0.042), "skin"))
        foot_dir = face if position in ("standing", "sitting") else -up
        g.append(
            ell(
                P[f"{s}_ankle"] + foot_dir * 0.05 - up * 0.03 * (position in ("standing", "sitting")),
                foot_dir,
                left,
                (0.025, 0.04, 0.08),
                "shoes",
                f"{s}_foot",
                True,
            )
        )
    del mid_sh
    extra = ""
    if position.startswith("sitting"):  # the chair the child sits on (moves with the mannequin)
        extra = (
            f'<geom name="{prefix}_chair_seat" type="box" pos="0.02 0 0.28" size="0.17 0.18 0.02" '
            f'rgba="0.55 0.40 0.25 1"/><geom name="{prefix}_chair_back" type="box" pos="0.19 0 0.52" '
            'size="0.02 0.18 0.22" rgba="0.55 0.40 0.25 1"/>'
            + "".join(
                f'<geom type="cylinder" pos="{x} {y} 0.13" size="0.015 0.13" rgba="0.3 0.3 0.3 1"/>'
                for x in (-0.13, 0.17)
                for y in (-0.16, 0.16)
            )
        )
    elif position in ("supine", "prone"):
        extra = f'<geom name="{prefix}_mat" type="box" pos="0 0 0.01" size="0.35 0.75 0.01" rgba="0.3 0.6 0.4 1"/>'
    q = (math.cos(yaw / 2), math.sin(yaw / 2))
    return (
        f'<body name="{prefix}" mocap="true" pos="{pos[0]} {pos[1]} 0" quat="{q[0]:.5f} 0 0 {q[1]:.5f}">'
        + "".join(g)
        + extra
        + "</body>"
    )


ROOM = """
    <geom name="floor" size="0 0 0.05" type="plane" material="floor_mat" contype="1" conaffinity="1"/>
    <geom name="wall_n" type="box" pos="1.0 2.6 0.75" size="3.1 0.05 0.75" rgba="0.82 0.82 0.78 1"/>
    <geom name="wall_s" type="box" pos="1.0 -2.6 0.75" size="3.1 0.05 0.75" rgba="0.82 0.82 0.78 1"/>
    <geom name="wall_e" type="box" pos="4.1 0 0.75" size="0.05 2.6 0.75" rgba="0.80 0.80 0.76 1"/>
    <geom name="wall_w" type="box" pos="-2.1 0 0.75" size="0.05 2.6 0.75" rgba="0.80 0.80 0.76 1"/>
    <body name="table"><geom name="table_top" type="box" pos="2.6 -1.7 0.73" size="0.6 0.4 0.02" rgba="0.6 0.45 0.3 1"/>
      <geom type="box" pos="2.05 -1.35 0.36" size="0.03 0.03 0.36" rgba="0.4 0.3 0.2 1"/>
      <geom type="box" pos="3.15 -1.35 0.36" size="0.03 0.03 0.36" rgba="0.4 0.3 0.2 1"/>
      <geom type="box" pos="2.05 -2.05 0.36" size="0.03 0.03 0.36" rgba="0.4 0.3 0.2 1"/>
      <geom type="box" pos="3.15 -2.05 0.36" size="0.03 0.03 0.36" rgba="0.4 0.3 0.2 1"/></body>
    <body name="desk"><geom name="desk_top" type="box" pos="0.25 -1.75 0.72" size="0.5 0.3 0.02" rgba="0.6 0.45 0.3 1"/>
      <geom type="box" pos="-0.2 -1.5 0.35" size="0.03 0.03 0.35" rgba="0.4 0.3 0.2 1"/>
      <geom type="box" pos="0.7 -1.5 0.35" size="0.03 0.03 0.35" rgba="0.4 0.3 0.2 1"/>
      <geom type="box" pos="-0.2 -2.0 0.35" size="0.03 0.03 0.35" rgba="0.4 0.3 0.2 1"/>
      <geom type="box" pos="0.7 -2.0 0.35" size="0.03 0.03 0.35" rgba="0.4 0.3 0.2 1"/></body>
    <body name="sofa"><geom name="sofa_seat" type="box" pos="-1.4 1.6 0.22" size="0.5 0.9 0.22" rgba="0.45 0.35 0.6 1"/>
      <geom name="sofa_back" type="box" pos="-1.8 1.6 0.5" size="0.1 0.9 0.4" rgba="0.45 0.35 0.6 1"/></body>
    <body name="cabinet"><geom name="cabinet_box" type="box" pos="3.7 1.9 0.5" size="0.3 0.45 0.5" rgba="0.3 0.55 0.45 1"/></body>
"""


def scene_xml(person: dict | None) -> str:
    p = person or {}
    if p.get("enabled", True) is False:
        child = ""
    elif p.get(
        "poses"
    ):  # several mannequins (e.g. sitting, standing, lying), swapped into place by the program
        child = "".join(
            mannequin_xml(
                q.get("position", "standing"),
                tuple(q.get("xy", (1.5, 0.0))),
                float(q.get("yaw", 0.0)),
                q.get("name", f"child{i}"),
            )
            for i, q in enumerate(p["poses"])
        )
    else:
        child = mannequin_xml(
            p.get("position", "standing"), tuple(p.get("xy", (1.5, 0.0))), float(p.get("yaw", 0.0))
        )
    return f"""<mujoco model="stretch posture coach room">
  <include file="stretch.xml"/>
  <statistic center="1 0 .75" extent="3"/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="1280" offheight="960"/><quality shadowsize="0"/></visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.44 0.80 1.00" rgb2="1 1 1" width="64" height="384"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.55 0.55 0.52" rgb2="0.48 0.48 0.46" width="256" height="256"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="8 8" reflectance="0.05"/></asset>
  <worldbody>
    <light pos="1 0 2.8" dir="0 0 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    {ROOM}
    {child}
  </worldbody>
</mujoco>"""


def load_model(model_dir: Path, person: dict | None):
    """Compile stretch.xml + the room + the mannequin. A temporary folder links the model's files so the include
    and the mesh paths resolve wherever the package is installed (read-only site-packages included)."""
    import mujoco

    tmp = Path(tempfile.mkdtemp(prefix="stretch_sim_"))
    for name in ("stretch.xml", "assets"):
        (tmp / name).symlink_to(Path(model_dir).resolve() / name)
    (tmp / "scene.xml").write_text(scene_xml(person))
    return mujoco.MjModel.from_xml_path(str(tmp / "scene.xml"))


# ---------------------------------------------------------------------------------------------- simulator
class MujocoStretchSim:
    """Owns the model, steps physics in real time on its own thread and renders the head camera there
    (an OpenGL context belongs to one thread)."""

    def __init__(self, cfg: dict | None = None):
        import mujoco

        self.mj = mujoco
        c = cfg or {}
        self.cfg = c
        self.model_dir = find_models(c)
        self.model = load_model(self.model_dir, c.get("person"))
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        from .body import POSES

        self.homed = bool(c.get("start_homed", False))
        # a robot that was just switched on rests stowed and is not homed; a homed one starts ready
        start = POSES["ready" if self.homed else "stow"]
        qset = {
            "joint_lift": start["lift"],
            "joint_wrist_yaw": start["wrist_yaw"],
            "joint_wrist_pitch": start["wrist_pitch"],
            "joint_wrist_roll": start["wrist_roll"],
        }
        for jn, v in qset.items():
            if _has(m.joint, jn):
                d.qpos[m.joint(jn).qposadr[0]] = v
        for n, v in (
            ("lift", start["lift"]),
            ("wrist_yaw", start["wrist_yaw"]),
            ("wrist_pitch", start["wrist_pitch"]),
            ("wrist_roll", start["wrist_roll"]),
        ):
            d.actuator(n).ctrl = v
        mujoco.mj_forward(m, d)
        self.lock = threading.RLock()
        self._targets = {n: float(d.actuator(n).length[0]) for n in LIMITS}
        self._targets["gripper"] = float(d.actuator("gripper").ctrl[0])
        self._goal = {k: v for k, v in self._targets.items()}
        self._drive = (0.0, 0.0, -1e9)  # v, w, time
        self._step_goal = None  # (kind, target, ...) relative base step
        self._base_jid = self._free_joint()
        self._robot_bodies = self._subtree(m.body("base_link").id)
        self._floor = m.geom("floor").id
        self.collisions: list[dict] = []
        self._in_contact: set = set()
        self._odom = np.zeros(3)
        self._odom_bias = (float(c.get("odom_scale", 1.02)), float(c.get("odom_rot_scale", 1.03)))
        self._lidar_ids = (
            [m.sensor(f"base_lidar{i:03d}").id for i in range(360)] if _has(m.sensor, "base_lidar000") else []
        )
        self._lidar_adr = np.array([m.sensor_adr[i] for i in self._lidar_ids], int)
        self.lidar_hz = float(c.get("lidar_hz", 10.0))
        self.on_scan = []
        self.scans = 0
        self.cam_w, self.cam_h = int(c.get("camera_width", 424)), int(c.get("camera_height", 240))
        self.cam_hz = float(c.get("camera_hz", 15.0))
        self.cam_name = str(c.get("camera", "d435i_camera_rgb"))
        self.depth_name = str(c.get("depth_camera", "d435i_camera_depth"))
        self.frame: tuple | None = None  # (bgr, depth_m, t)
        self.frame_event = threading.Event()
        self.runstop = False
        self.rt_factor = float(c.get("realtime", 1.0))
        self.viewer = None
        self.record_hz = float(
            c.get("record_hz", 0.0)
        )  # > 0: keep (t, wall, qpos, mocap) for offline rendering
        self.recording: list = []
        self.t_sim = 0.0
        self.running = True
        self.ready = threading.Event()
        self.error: str | None = None
        self.thread = threading.Thread(target=self._loop, daemon=True, name="mujoco-sim")
        self.thread.start()
        if not self.ready.wait(60):
            raise RuntimeError(f"simulator did not start: {self.error}")
        if self.error:
            raise RuntimeError(self.error)

    # ---------------------------------------------------------------- model helpers
    def _free_joint(self) -> int:
        b = self.model.body("base_link").id
        for j in range(self.model.njnt):
            if self.model.jnt_bodyid[j] == b and self.model.jnt_type[j] == self.mj.mjtJoint.mjJNT_FREE:
                return j
        raise RuntimeError("base_link has no free joint")

    def _subtree(self, root: int) -> set:
        out = {root}
        for b in range(self.model.nbody):
            p = b
            while p > 0:
                if p == root:
                    out.add(b)
                    break
                p = self.model.body_parentid[p]
        return out

    def base_pose(self) -> tuple[float, float, float]:
        a = self.model.jnt_qposadr[self._base_jid]
        q = self.data.qpos[a : a + 7]
        w, x, y, z = q[3:7]
        return float(q[0]), float(q[1]), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def joints(self) -> dict:
        d = self.data
        j = {
            n: float(d.actuator(n).length[0])
            for n in ("lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll")
        }
        g = float(d.actuator("gripper").length[0])
        j["gripper"] = 200.0 * (g - GRIPPER_SIM[0]) / (GRIPPER_SIM[1] - GRIPPER_SIM[0]) - 100.0
        for n in ("lift", "arm"):
            j[f"{n}_effort"] = float(d.actuator(n).force[0])
        return j

    def head(self) -> tuple[float, float]:
        return float(self.data.actuator("head_pan").length[0]), float(
            self.data.actuator("head_tilt").length[0]
        )

    # ---------------------------------------------------------------- commands (any thread)
    def set_goal(self, **targets) -> None:
        with self.lock:
            for k, v in targets.items():
                if v is None:
                    continue
                if k == "gripper":
                    v = GRIPPER_SIM[0] + (float(np.clip(v, -100, 100)) + 100) / 200 * (
                        GRIPPER_SIM[1] - GRIPPER_SIM[0]
                    )
                elif k in LIMITS:
                    v = float(np.clip(v, *LIMITS[k]))
                else:
                    continue
                self._goal[k] = v

    def drive(self, v: float, w: float) -> None:
        with self.lock:
            self._step_goal = None
            self._drive = (float(np.clip(v, -0.3, 0.3)), float(np.clip(w, -1.0, 1.0)), time.monotonic())

    def base_step(self, translate: float = 0.0, rotate: float = 0.0) -> None:
        """Relative base step. Like stretch_body's rotate_by / translate_by, a step that arrives while the previous
        one is still running adds to its goal instead of restarting from the current pose."""
        x, y, th = self.base_pose()
        with self.lock:
            g = self._step_goal
            if rotate:
                start = g[1] if g is not None and g[0] == "rot" else self._unwrapped(th)
                self._step_goal = ("rot", start + rotate)
            elif translate:
                if g is not None and g[0] == "trans":
                    x, y = g[1], g[2]
                self._step_goal = (
                    "trans",
                    x + translate * math.cos(th),
                    y + translate * math.sin(th),
                    translate,
                )

    def _unwrapped(self, th: float) -> float:
        """Continuous base heading (no jump at +-pi), so multi-turn goals work."""
        prev = getattr(self, "_th_prev", None)
        acc = getattr(self, "_th_acc", th)
        if prev is not None:
            acc += _wrap(th - prev)
        self._th_prev, self._th_acc = th, acc
        return acc

    def hold(self) -> None:
        with self.lock:
            self._step_goal = None
            self._drive = (0.0, 0.0, -1e9)
            for k in LIMITS:
                self._goal[k] = float(self.data.actuator(k).length[0])

    def moving(self, tol: float = 0.01) -> bool:
        with self.lock:
            return any(
                abs(self._goal[k] - float(self.data.actuator(k).length[0])) > tol
                for k in ("lift", "arm", "wrist_yaw", "wrist_pitch")
            )

    def set_person(self, xy=None, yaw=None, name: str = "child") -> None:
        """Move the mannequin (e.g. walk it toward the robot in a scenario)."""
        m = self.model
        mid = m.body_mocapid[m.body(name).id] if _has(m.body, name) else -1
        if mid < 0:
            return
        with self.lock:
            if xy is not None:
                self.data.mocap_pos[mid][:2] = xy
            if yaw is not None:
                self.data.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    # ---------------------------------------------------------------- physics thread
    def _loop(self):
        mj, m, d = self.mj, self.model, self.data
        try:
            renderer = depth_r = None
            if self.cam_hz > 0:
                renderer = mj.Renderer(m, self.cam_h, self.cam_w)
                depth_r = mj.Renderer(m, self.cam_h, self.cam_w)
                depth_r.enable_depth_rendering()
                opt = mj.MjvOption()
                opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False  # no lidar rays in the camera image
                opt.geomgroup[3] = 0  # collision meshes hidden (visual group 2 shown)
            if self.cfg.get("viewer") and os.environ.get("DISPLAY"):
                import mujoco.viewer

                self.viewer = mujoco.viewer.launch_passive(m, d)
        except Exception as e:  # pragma: no cover - depends on the OpenGL setup
            self.error = f"rendering unavailable ({e}); set MUJOCO_GL=egl or osmesa"
            self.ready.set()
            return
        self.ready.set()
        dt = m.opt.timestep
        t_sim, wall0 = 0.0, time.monotonic()
        next_scan = next_cam = next_rec = 0.0
        while self.running:
            with self.lock:
                self._apply_controls(dt)
                mj.mj_step(m, d)
                self._integrate_odom(dt)
                self._check_contacts(t_sim)
            t_sim += dt
            self.t_sim = t_sim
            if self.record_hz > 0 and t_sim >= next_rec:
                next_rec = t_sim + 1.0 / self.record_hz
                with self.lock:
                    self.recording.append(
                        (t_sim, time.monotonic(), d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy())
                    )
            if self._lidar_ids and t_sim >= next_scan:
                next_scan = t_sim + 1.0 / self.lidar_hz
                self._emit_scan()
            if renderer is not None and t_sim >= next_cam:
                next_cam = t_sim + 1.0 / self.cam_hz
                with self.lock:
                    renderer.update_scene(d, camera=self.cam_name, scene_option=opt)
                    depth_r.update_scene(d, camera=self.depth_name, scene_option=opt)
                rgb = renderer.render()
                depth = depth_r.render().astype(np.float32)
                depth[depth > 10.0] = 0.0
                self.frame = (np.ascontiguousarray(rgb[:, :, ::-1]), depth, time.monotonic())
                self.frame_event.set()
            if self.viewer is not None:
                self.viewer.sync()
            ahead = t_sim / max(self.rt_factor, 1e-3) - (time.monotonic() - wall0)
            if ahead > 0.002:
                time.sleep(ahead)
        for r in (renderer, depth_r):  # free the OpenGL contexts on the thread that owns them
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass

    def _apply_controls(self, dt: float):
        d = self.data
        for k in list(LIMITS) + ["gripper"]:  # ramp each target at the joint's max speed
            cur = self._targets[k]
            goal = self._goal[k]
            step = SPEED.get(k, 1.0) * dt if k != "gripper" else 0.2 * dt
            self._targets[k] = cur + float(np.clip(goal - cur, -step, step))
            d.actuator(k).ctrl = self._targets[k]
        v = w = 0.0
        if self.runstop:
            pass
        elif self._step_goal is not None:
            x, y, th = self.base_pose()
            if self._step_goal[0] == "rot":
                err = self._step_goal[1] - self._unwrapped(th)
                w = float(np.clip(1.5 * err, -0.3, 0.3))
                if abs(err) < 0.01:
                    self._step_goal = None
            else:
                _, gx, gy, sgn = self._step_goal
                dist = (gx - x) * math.cos(th) + (gy - y) * math.sin(th)
                v = float(np.clip(1.5 * dist, -0.08, 0.08))
                if abs(dist) < 0.005:
                    self._step_goal = None
        else:
            dv, dw, t0 = self._drive
            if time.monotonic() - t0 < 0.3:  # same watchdog as the helper
                v, w = dv, dw
        wl = (v - w * WHEEL_SEP / 2) / WHEEL_RADIUS
        wr = (v + w * WHEEL_SEP / 2) / WHEEL_RADIUS
        g_l = float(self.model.actuator_gear[self.model.actuator("left_wheel_vel").id][0])
        g_r = float(self.model.actuator_gear[self.model.actuator("right_wheel_vel").id][0])
        d.actuator("left_wheel_vel").ctrl = float(
            np.clip(wl * g_l, -10, 10)
        )  # velocity actuator: ctrl = gear x qvel
        d.actuator("right_wheel_vel").ctrl = float(np.clip(wr * g_r, -10, 10))

    def _integrate_odom(self, dt: float):
        """Wheel odometry with a small scale bias (as a real base drifts), so lidar SLAM has work to do."""
        d = self.data
        wl = float(d.joint("joint_left_wheel").qvel[0])
        wr = float(d.joint("joint_right_wheel").qvel[0])
        # the wheel joints' axes make the right wheel's forward velocity negative in this model: take magnitudes
        # consistent with the base's motion from its own velocity instead
        a = self.model.jnt_dofadr[self._base_jid]
        x, y, th = self.base_pose()
        vx, vy = float(d.qvel[a]), float(d.qvel[a + 1])
        v = vx * math.cos(th) + vy * math.sin(th)
        w = float(d.qvel[a + 5])
        s, sr = self._odom_bias
        o = self._odom
        o[2] += w * sr * dt
        o[0] += v * s * math.cos(o[2]) * dt
        o[1] += v * s * math.sin(o[2]) * dt
        del wl, wr

    def _check_contacts(self, t: float):
        m, d = self.model, self.data
        now = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = b1 in self._robot_bodies, b2 in self._robot_bodies
            if r1 == r2 or self._floor in (c.geom1, c.geom2):
                continue
            rg, og = (c.geom1, c.geom2) if r1 else (c.geom2, c.geom1)
            key = (m.body(m.geom_bodyid[rg]).name, m.geom(og).name or m.body(m.geom_bodyid[og]).name)
            now.add(key)
            if key not in self._in_contact:
                self.collisions.append(
                    {
                        "t": round(t, 3),
                        "robot": key[0],
                        "object": key[1],
                        "pos": [round(float(v), 3) for v in c.pos],
                        "depth": round(float(-c.dist), 4),
                    }
                )
                log.warning("SIM COLLISION: %s touched %s", *key)
        self._in_contact = now

    def _emit_scan(self):
        r = self.data.sensordata[self._lidar_adr].astype(float)
        r[r < 0] = 0.0
        r = np.where(r > 0, r + np.random.normal(0, 0.005, r.shape), 0.0)
        # sensor k points 180 deg + k deg counter-clockwise from the base's +x; the RPLidar reports clockwise
        ang_cw = (-np.arange(360)) % 360.0
        s = Scan(time.monotonic(), ang_cw.astype(float), r, np.where(r > 0, 40.0, 0.0))
        self.scans += 1
        for cb in list(self.on_scan):
            try:
                cb(s)
            except Exception as e:
                log.debug("scan callback: %s", e)

    def close(self):
        self.running = False
        self.thread.join(timeout=3)
        if self.viewer is not None:
            self.viewer.close()


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _has(getter, name) -> bool:
    try:
        getter(name)
        return True
    except KeyError:
        return False


# ---------------------------------------------------------------------------------------------- interfaces
class SimLidarFeed:
    """Duck-types lidar.RPLidar for LiveWorld: ``latest``, ``scans``, ``on_scan``, ``close``."""

    def __init__(self, sim: MujocoStretchSim, on_scan=None):
        self.sim, self.on_scan, self.latest = sim, on_scan, None
        sim.on_scan.append(self._cb)

    def _cb(self, s):
        self.latest = s
        if self.on_scan:
            self.on_scan(s)

    @property
    def scans(self) -> int:
        return self.sim.scans

    def close(self):
        if self._cb in self.sim.on_scan:
            self.sim.on_scan.remove(self._cb)


class SimCamera(FrameSource):
    """Head D435i colour (BGR) + depth (m) from the simulator. The head camera is mounted sideways on Stretch, as
    in the model: the image is rotated upright like the real one (``camera.rotate: cw90``)."""

    def __init__(self, sim: MujocoStretchSim, rotate: str = "cw90"):
        super().__init__(rotate)
        self.sim = sim
        fovy = float(sim.model.cam_fovy[sim.model.camera(sim.cam_name).id])
        f = (sim.cam_h / 2) / math.tan(math.radians(fovy) / 2)
        from .camera import rotate_intrinsics

        self.intrinsics = rotate_intrinsics(
            Intrinsics(f, f, sim.cam_w / 2, sim.cam_h / 2, sim.cam_w, sim.cam_h), rotate
        )
        self.last_depth = None
        self._last_t = None

    def read(self):
        ev = self.sim.frame_event
        ev.wait(1.0)
        ev.clear()
        fr = self.sim.frame
        if fr is None:
            return None, time.monotonic()
        bgr, depth, t = fr
        self.last_depth = self._rotate(depth)
        return self._rotate(bgr), t

    def close(self):
        pass


class SimStretch(StretchHead):
    """The coach's robot interface on the simulator: same JSON commands as robot_helper.py, executed in-process."""

    available = True

    def __init__(self, cfg: dict, sim: MujocoStretchSim, base: bool = True):  # noqa: D107
        self.cfg, self.sim = cfg, sim
        self.has_base = bool(base)
        self.has_arm = bool(base)
        self.runstop = False
        self.error = None
        self._last_cmd = 0.0
        self._lock = threading.Lock()
        self._pan, self._tilt = sim.head()
        self.joints: dict = sim.joints()
        self.base_x = self.base_y = self.base_theta = 0.0
        self._homing = False
        self._poll = threading.Thread(target=self._status_loop, daemon=True, name="sim-status")
        self._running = True
        self._poll.start()
        if cfg.get("initial_pan") is not None or cfg.get("initial_tilt") is not None:
            self._send({"cmd": "move_to", "pan": cfg.get("initial_pan"), "tilt": cfg.get("initial_tilt")})

    @property
    def homed(self) -> bool:
        return self.sim.homed

    def _status_loop(self):
        while self._running:
            s = self.sim
            with s.lock:
                self._pan, self._tilt = s.head()
                self.joints = s.joints()
                o = s._odom
                self.base_x, self.base_y, self.base_theta = float(o[0]), float(o[1]), float(o[2])
                self.runstop = s.runstop
            time.sleep(1 / 15)

    def make_lidar(self, on_scan=None) -> SimLidarFeed:
        return SimLidarFeed(self.sim, on_scan)

    def _send(self, msg: dict):
        s, cmd = self.sim, msg.get("cmd")
        if cmd == "move_by":
            p, t = s.head()
            s.set_goal(head_pan=p + float(msg.get("pan") or 0), head_tilt=t + float(msg.get("tilt") or 0))
        elif cmd == "move_to":
            s.set_goal(head_pan=msg.get("pan"), head_tilt=msg.get("tilt"))
        elif cmd == "base":
            s.base_step(float(msg.get("translate") or 0), float(msg.get("rotate") or 0))
        elif cmd == "drive":
            s.drive(float(msg.get("v", 0)), float(msg.get("w", 0)))
        elif cmd == "joints":
            if s.homed:
                s.set_goal(
                    **{k: msg.get(k) for k in ("lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll")}
                )
        elif cmd == "gripper":
            s.set_goal(gripper=msg.get("pos"))
        elif cmd == "hold":
            s.hold()
        elif cmd == "home":
            threading.Thread(target=self._home, daemon=True).start()
        elif cmd == "quit":
            self._running = False

    def _home(self):
        """What stretch_body's homing does to the arm: lift up, arm fully out and back in (needs clearance)."""
        s = self.sim
        self._homing = True
        for goal in ({"lift": 0.6}, {"arm": 0.52}, {"arm": 0.0}):
            s.set_goal(**goal)
            t0 = time.monotonic()
            time.sleep(0.05)
            while s.moving() and time.monotonic() - t0 < 15:
                time.sleep(0.05)
        s.homed = True
        self._homing = False

    def close(self) -> None:
        self._running = False
