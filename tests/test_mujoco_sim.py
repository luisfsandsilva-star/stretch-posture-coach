"""Physics simulation (MuJoCo) of Stretch 3: lidar rangefinders, contacts as collision ground truth, the barrier
filter against real geometry, and the arm's start / end sequences. Skipped without mujoco or the model files
($STRETCH_MUJOCO_MODELS or sim.model_dir)."""

import math
import os
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

from stretch_posture_coach import mujoco_sim  # noqa: E402

try:
    mujoco_sim.find_models({})
except FileNotFoundError:
    pytest.skip("Stretch MuJoCo model not available", allow_module_level=True)

from stretch_posture_coach.cbf import CBFSafety  # noqa: E402
from stretch_posture_coach.lidar import to_base  # noqa: E402
from stretch_posture_coach.motion import ArmMotion  # noqa: E402


@pytest.fixture
def sim():
    s = mujoco_sim.MujocoStretchSim(
        {"camera_hz": 0, "person": {"enabled": False}, "start_homed": True, "realtime": 3.0}
    )
    yield s
    s.close()


def latest_scan(s, timeout=3.0):
    got = []
    s.on_scan.append(got.append)
    t0 = time.monotonic()
    while not got and time.monotonic() - t0 < timeout:
        time.sleep(0.02)
    s.on_scan.remove(got.append)
    return got[-1]


def test_lidar_rangefinders_see_the_room(sim):
    scan = latest_scan(sim)
    pts = to_base(scan, min_range=0.3)
    # robot at the origin facing +x; walls at x = 4.05 and -2.05, y = +-2.55 (inner faces)
    ahead = pts[(np.abs(pts[:, 1]) < 0.05) & (pts[:, 0] > 0)]
    behind = pts[(np.abs(pts[:, 1]) < 0.05) & (pts[:, 0] < 0)]
    left = pts[(np.abs(pts[:, 0]) < 0.05) & (pts[:, 1] > 0)]
    assert ahead[:, 0].max() == pytest.approx(4.05, abs=0.05)
    assert behind[:, 0].min() == pytest.approx(-2.05, abs=0.05)
    assert left[:, 1].max() == pytest.approx(2.55, abs=0.05)


def test_barrier_stops_the_base_before_a_wall_and_contacts_prove_it(sim):
    """Drive at 0.3 m/s toward the east wall (4 m) for 20 s: through the barrier filter the base stops without a
    single contact; the base's real front edge keeps (nearly) the 20 cm margin."""
    cbf = CBFSafety({})
    t0, slow = time.monotonic(), 0
    while time.monotonic() - t0 < 120 and slow < 10:  # until the filter has held it still for ~1 s
        pts = to_base(latest_scan(sim), min_range=0.3)
        r = cbf.filter(0.3, 0.0, pts)
        sim.drive(r.v, r.w)
        slow = slow + 1 if r.v < 0.01 else 0
    sim.drive(0, 0)
    x, y, th = sim.base_pose()
    front = x + cbf.body.dims.base_x[1] * math.cos(th)
    assert not sim.collisions
    assert 4.05 - front > 0.12  # margin 0.20 m minus discrete-time / lidar-rate slack
    assert x > 2.5  # it did drive most of the way


def test_without_the_barrier_the_wall_is_hit(sim):
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120 and not sim.collisions:
        sim.drive(0.3, 0.0)
        time.sleep(0.05)
    sim.drive(0, 0)
    assert sim.collisions and sim.collisions[0]["object"] == "wall_e"


def test_homing_ready_and_stow_without_touching_anything():
    s = mujoco_sim.MujocoStretchSim(
        {"camera_hz": 0, "person": {"enabled": False}, "start_homed": False, "realtime": 3.0}
    )
    try:
        robot = mujoco_sim.SimStretch({}, s)

        class World:
            cbf = CBFSafety({})

            @staticmethod
            def obstacle_points():
                return to_base(latest_scan(s), min_range=0.3)

        m = ArmMotion(robot, World(), None, "en", {"step_timeout_s": 30})
        res = m.startup()
        assert res["ok"] and robot.homed
        j = robot.joints
        assert j["lift"] == pytest.approx(0.6, abs=0.03) and abs(j["wrist_yaw"]) < 0.1
        res = m.shutdown()
        assert res["ok"]
        j = robot.joints
        assert j["lift"] == pytest.approx(0.23, abs=0.03) and j["arm"] < 0.02 and j["wrist_yaw"] > 2.9
        assert not s.collisions
    finally:
        s.close()


def test_homing_is_refused_with_the_desk_in_the_arm_sweep():
    """Turn the robot so the desk is on its arm side, within full reach: homing must not start."""
    s = mujoco_sim.MujocoStretchSim(
        {"camera_hz": 0, "person": {"enabled": False}, "start_homed": False, "realtime": 3.0}
    )
    try:
        robot = mujoco_sim.SimStretch({}, s)
        a = s.model.jnt_qposadr[s._base_jid]
        with s.lock:  # put the base 0.75 m from the desk's legs, arm side toward them
            s.data.qpos[a : a + 3] = [
                -0.2,
                -0.75,
                s.data.qpos[a + 2],
            ]  # a desk leg straight in the arm's path
            mujoco.mj_forward(s.model, s.data)

        class World:
            cbf = CBFSafety({})

            @staticmethod
            def obstacle_points():
                return to_base(latest_scan(s), min_range=0.3)

        res = ArmMotion(robot, World(), None, "es", {"step_timeout_s": 5}).startup()
        assert res["reason"] == "blocked" and not robot.homed and "No calibro" in res["detail"]
    finally:
        s.close()


def test_mannequin_positions_compile():
    for pos in ("supine", "prone", "sitting", "standing"):
        m = mujoco_sim.load_model(mujoco_sim.find_models({}), {"position": pos, "xy": (1.5, 0.0)})
        b = m.body("child").id
        assert m.body_mocapid[b] >= 0  # moved by the program, not by physics
