"""Stretch 3 body model: where the robot actually is, for collision avoidance and the VR avatar.

Dimensions come from the collision geometry of Hello Robot's MuJoCo model (``stretch.xml``, measured with every
joint at zero and the lift at 0.6 m); ``from_mujoco`` re-measures them from a loaded model so the simulator and this
model cannot drift apart. Base frame: x forward, y left, z up, origin between the wheels on the floor. The arm
telescopes toward -y.

Two uses:
  * ``shapes(joints)``: boxes for the VR avatar (base, mast, head, carriage, arm, wrist + gripper) at the current
    lift / arm / wrist values, so the operator sees the robot's true size and reach.
  * ``circles(joints)``: the footprint for the control barrier functions, as circles with a height band. The base
    is covered by two circles fitted to its real rectangle (the old fixed circles at x = +/-0.08 m left the rear
    corners 5 cm outside); when the arm or the unstowed gripper reaches past the base, circles along it are added,
    each with the height band of the arm at the current lift, so a table top seen by the depth camera stops the
    base before the arm reaches it even though the lidar plane (17 cm) passes under it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Box:
    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float = 0.0  # rotation about z (rad)
    color: str = "#9aa0aa"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "c": [round(float(v), 4) for v in self.center],
            "s": [round(float(v), 4) for v in self.size],
            "yaw": round(float(self.yaw), 4),
            "color": self.color,
        }


@dataclass
class Circle:
    """Footprint circle in the base frame, active for obstacles between z_min and z_max."""

    x: float
    y: float
    r: float
    z_min: float = 0.0
    z_max: float = 0.35
    part: str = "base"

    def to_dict(self) -> dict:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "r": round(self.r, 4),
            "z": [round(self.z_min, 3), round(self.z_max, 3)],
            "part": self.part,
        }


@dataclass
class StretchDims:
    # base rectangle (collision geometry of base_link) and height
    base_x: tuple[float, float] = (-0.276, 0.048)
    base_y: tuple[float, float] = (-0.170, 0.171)
    base_h: float = 0.161
    mast_xy: tuple[float, float] = (-0.067, 0.135)
    mast_size: tuple[float, float] = (0.038, 0.038)
    mast_top: float = 1.378
    head_x: tuple[float, float] = (-0.105, 0.050)
    head_y: tuple[float, float] = (-0.035, 0.170)
    head_z: tuple[float, float] = (1.218, 1.410)
    # carriage (link_lift) relative to the lift value
    carriage_x: tuple[float, float] = (-0.258, -0.029)
    carriage_y: tuple[float, float] = (0.000, 0.171)
    carriage_dz: tuple[float, float] = (0.166, 0.287)
    # arm telescope cross-section; it starts at the carriage and ends at the wrist yaw axis
    arm_x: tuple[float, float] = (-0.134, 0.001)
    arm_y0: float = 0.103  # inner end (y) of the telescope
    arm_dz: tuple[float, float] = (0.170, 0.230)
    # wrist yaw axis at arm = 0, relative to the lift; the gripper reaches 0.27 m past it at yaw 0
    wrist_xy0: tuple[float, float] = (-0.021, -0.145)
    wrist_dz: float = 0.169
    gripper_len: float = 0.27
    gripper_width: float = 0.10
    gripper_dz: tuple[float, float] = (0.069, 0.219)
    lidar_z: float = 0.166
    camera_z: float = 1.322

    @property
    def base_center(self) -> tuple[float, float]:
        return (sum(self.base_x) / 2, sum(self.base_y) / 2)


# named poses (Hello Robot's keyframes in stretch.xml): "home" = lift 0.6, everything else 0;
# "stow" = lift 0.23, wrist yaw 3.14 (gripper folded back over the base), pitch -0.4
POSES = {
    "ready": {"lift": 0.60, "arm": 0.0, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "wrist_roll": 0.0},
    "stow": {"lift": 0.23, "arm": 0.0, "wrist_yaw": 3.14, "wrist_pitch": -0.4, "wrist_roll": 0.0},
}
HEAD_REST = {"pan": 0.0, "tilt": 0.0}


@dataclass
class StretchBody:
    dims: StretchDims = field(default_factory=StretchDims)
    base_margin: float = 0.0  # extra radius (m) added to the fitted base circles

    # -------------------------------------------------------------- geometry helpers
    def wrist_axis(self, joints: dict) -> tuple[float, float, float]:
        d = self.dims
        lift, arm = _j(joints, "lift", 0.6), _j(joints, "arm", 0.0)
        return (d.wrist_xy0[0], d.wrist_xy0[1] - arm, lift + d.wrist_dz)

    def gripper_tip(self, joints: dict) -> tuple[float, float]:
        """Gripper end (x, y) in the base frame: 0.27 m from the wrist axis along -y rotated by the wrist yaw."""
        wx, wy, _ = self.wrist_axis(joints)
        yaw = _j(joints, "wrist_yaw", 0.0)
        L = self.dims.gripper_len * math.cos(_j(joints, "wrist_pitch", 0.0))
        return (wx + L * math.sin(yaw), wy - L * math.cos(yaw))

    def reach_y(self, joints: dict) -> float:
        """Most negative y the arm/gripper reaches (the arm side)."""
        wy = self.wrist_axis(joints)[1]
        return min(wy, self.gripper_tip(joints)[1])

    # -------------------------------------------------------------- VR avatar
    def shapes(self, joints: dict | None) -> list[Box]:
        d = self.dims
        j = joints or {}
        out = [
            Box(
                "base",
                (*d.base_center, d.base_h / 2),
                (d.base_x[1] - d.base_x[0], d.base_y[1] - d.base_y[0], d.base_h),
                color="#6b7280",
            ),
            Box(
                "mast",
                (*d.mast_xy, (d.base_h + d.mast_top) / 2),
                (*d.mast_size, d.mast_top - d.base_h),
                color="#9aa0aa",
            ),
            Box(
                "head",
                (sum(d.head_x) / 2, sum(d.head_y) / 2, sum(d.head_z) / 2),
                (d.head_x[1] - d.head_x[0], d.head_y[1] - d.head_y[0], d.head_z[1] - d.head_z[0]),
                yaw=_j(j, "pan", 0.0),
                color="#3a3f4a",
            ),
        ]
        if "lift" not in j:
            return out
        lift = _j(j, "lift", 0.6)
        out.append(
            Box(
                "carriage",
                (sum(d.carriage_x) / 2, sum(d.carriage_y) / 2, lift + sum(d.carriage_dz) / 2),
                (
                    d.carriage_x[1] - d.carriage_x[0],
                    d.carriage_y[1] - d.carriage_y[0],
                    d.carriage_dz[1] - d.carriage_dz[0],
                ),
                color="#cfd3da",
            )
        )
        wx, wy, wz = self.wrist_axis(j)
        y0 = d.arm_y0
        out.append(
            Box(
                "arm",
                (sum(d.arm_x) / 2, (y0 + wy) / 2, lift + sum(d.arm_dz) / 2),
                (d.arm_x[1] - d.arm_x[0], y0 - wy, d.arm_dz[1] - d.arm_dz[0]),
                color="#cfd3da",
            )
        )
        tx, ty = self.gripper_tip(j)
        L = math.hypot(tx - wx, ty - wy)
        out.append(
            Box(
                "gripper",
                ((wx + tx) / 2, (wy + ty) / 2, lift + sum(d.gripper_dz) / 2),
                (d.gripper_width, max(L, 0.05), d.gripper_dz[1] - d.gripper_dz[0]),
                yaw=_j(j, "wrist_yaw", 0.0),
                color="#2a78d6",
            )
        )
        return out

    # -------------------------------------------------------------- CBF footprint
    def base_circles(self) -> list[Circle]:
        """Two circles that cover the base rectangle exactly (each covers one half of it)."""
        d = self.dims
        cx, cy = d.base_center
        hl = (d.base_x[1] - d.base_x[0]) / 4  # quarter length: circle centres split the base in two squares
        hw = (d.base_y[1] - d.base_y[0]) / 2
        r = math.hypot(hl, hw) + self.base_margin
        return [
            Circle(cx + hl, cy, r, 0.0, d.base_h + 0.25, "base"),
            Circle(cx - hl, cy, r, 0.0, d.base_h + 0.25, "base"),
        ]

    def circles(self, joints: dict | None, spacing: float = 0.12) -> list[Circle]:
        """Base circles, plus circles along the arm and gripper wherever they stick out past the base."""
        out = self.base_circles()
        j = joints or {}
        if "lift" not in j:
            return out
        d = self.dims
        lift = _j(j, "lift", 0.6)
        z0, z1 = (
            lift + min(d.gripper_dz[0], d.arm_dz[0]) - 0.05,
            lift + max(d.gripper_dz[1], d.arm_dz[1]) + 0.05,
        )
        wx, wy, _ = self.wrist_axis(j)
        tx, ty = self.gripper_tip(j)
        r = 0.07
        # the arm runs along x = wx from the base edge to the wrist; then the gripper to its tip
        segs = [((wx, d.base_y[0]), (wx, wy)), ((wx, wy), (tx, ty))]
        for (ax, ay), (bx, by) in segs:
            L = math.hypot(bx - ax, by - ay)
            n = max(1, int(math.ceil(L / spacing)))
            for k in range(n + 1):
                px, py = ax + (bx - ax) * k / n, ay + (by - ay) * k / n
                if _inside_rect(px, py, d.base_x, d.base_y, 0.0):
                    continue  # over the base: already covered
                out.append(Circle(px, py, r, z0, z1, "arm"))
        return out


def _inside_rect(x, y, xr, yr, pad) -> bool:
    return xr[0] + pad <= x <= xr[1] - pad and yr[0] + pad <= y <= yr[1] - pad


def _j(joints: dict, key: str, default: float) -> float:
    v = joints.get(key) if joints else None
    return default if v is None else float(v)


def from_mujoco(model, data=None) -> StretchDims:
    """Re-measure the dimensions from a loaded Stretch MuJoCo model (collision geoms, joints at zero, lift 0.6)."""
    import mujoco

    d = mujoco.MjData(model) if data is None else data
    qpos = d.qpos.copy()
    try:
        d.qpos[:] = model.qpos0
        d.qpos[model.joint("joint_lift").qposadr[0]] = 0.6
        mujoco.mj_forward(model, d)

        def aabb(prefixes):
            pts = []
            for g in range(model.ngeom):
                b = model.body(model.geom_bodyid[g]).name
                if not any(b.startswith(p) for p in prefixes):
                    continue
                if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                    continue
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = model.geom_dataid[g]
                    a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                    R = d.geom_xmat[g].reshape(3, 3)
                    pts.append(model.mesh_vert[a : a + n] @ R.T + d.geom_xpos[g])
                else:
                    r = model.geom_rbound[g]
                    pts.append(d.geom_xpos[g] + np.array([[r, r, r], [-r, -r, -r]]))
            P = np.concatenate(pts)
            return P.min(0), P.max(0)

        lo, hi = aabb(["base_link"])
        mlo, mhi = aabb(["link_mast"])
        hlo, hhi = aabb(["link_head"])
        clo, chi = aabb(["link_lift"])
        alo, ahi = aabb(["link_arm_l"])
        wrist = d.body("link_wrist_yaw").xpos.copy()
        grasp = d.body("link_grasp_center").xpos.copy()
        lidar = d.site_xpos[model.site("lidar000").id].copy() if _has_site(model, "lidar000") else None
        lift_z = 0.6
        dims = StretchDims(
            base_x=(float(lo[0]), float(hi[0])),
            base_y=(float(lo[1]), float(hi[1])),
            base_h=float(hi[2]),
            mast_xy=(float((mlo[0] + mhi[0]) / 2), float((mlo[1] + mhi[1]) / 2)),
            mast_size=(float(mhi[0] - mlo[0]), float(mhi[1] - mlo[1])),
            mast_top=float(mhi[2]),
            head_x=(float(hlo[0]), float(hhi[0])),
            head_y=(float(hlo[1]), float(hhi[1])),
            head_z=(float(hlo[2]), float(hhi[2])),
            carriage_x=(float(clo[0]), float(chi[0])),
            carriage_y=(float(clo[1]), float(chi[1])),
            carriage_dz=(float(clo[2] - lift_z), float(chi[2] - lift_z)),
            arm_x=(float(alo[0]), float(ahi[0])),
            arm_y0=float(ahi[1]),
            arm_dz=(float(alo[2] - lift_z), float(ahi[2] - lift_z)),
            wrist_xy0=(float(wrist[0]), float(wrist[1])),
            wrist_dz=float(wrist[2] - lift_z),
            gripper_len=float(math.hypot(grasp[0] - wrist[0], grasp[1] - wrist[1])),
            lidar_z=float(lidar[2]) if lidar is not None else 0.166,
        )
        return dims
    finally:
        d.qpos[:] = qpos
        mujoco.mj_forward(model, d)


def _has_site(model, name: str) -> bool:
    try:
        model.site(name)
        return True
    except KeyError:
        return False
