"""The cerebral-palsy postural backbone (indicators, symmetry, PPAS), language selection, the robot body model,
the dimension-aware barrier, and the arm's start / end sequences."""

import csv
import math

import numpy as np
import pytest

from stretch_posture_coach import i18n, postural
from stretch_posture_coach.body import POSES, StretchBody
from stretch_posture_coach.cbf import CBFSafety
from stretch_posture_coach.config import load_config
from stretch_posture_coach.motion import ArmMotion
from stretch_posture_coach.postural import (
    L_ELB,
    L_HIP,
    L_SHO,
    L_WRI,
    NOSE,
    R_ELB,
    R_HIP,
    R_SHO,
    R_WRI,
    Keypoints,
    PosturalSession,
    compute,
    fix_sides,
)

# a person facing the camera, 2 m away, camera frame (x right, y down, z forward); person's left = image right
STAND = {
    0: (0.0, -0.75, 2.0),
    1: (0.03, -0.78, 2.0),
    2: (-0.03, -0.78, 2.0),
    3: (0.07, -0.75, 2.02),
    4: (-0.07, -0.75, 2.02),
    L_SHO: (0.18, -0.5, 2.0),
    R_SHO: (-0.18, -0.5, 2.0),
    L_ELB: (0.22, -0.22, 2.0),
    R_ELB: (-0.22, -0.22, 2.0),
    L_WRI: (0.24, 0.05, 2.0),
    R_WRI: (-0.22, -0.22, 1.72),  # right elbow flexed 90 deg (forearm toward camera)
    L_HIP: (0.1, 0.0, 2.0),
    R_HIP: (-0.1, 0.0, 2.0),
    13: (0.1, 0.45, 2.0),
    14: (-0.1, 0.45, 2.0),
    15: (0.1, 0.9, 2.0),
    16: (-0.1, 0.9, 2.0),
}
F = 500.0


def keypoints(rot=None, swap=False):
    P = np.array([STAND[i] for i in range(17)], float)
    if rot is not None:  # rotate the camera (the person stays upright in the world)
        P = P @ rot.T
    px = P[:, :2] / P[:, 2:3] * F + [320, 240]
    kp = Keypoints(px, np.full(17, 0.9), P)
    if swap:
        idx = np.array(postural.LR_SWAP)
        kp = Keypoints(px[idx], kp.conf, P[idx])
    return kp


def test_indicators_and_symmetry_in_3d():
    m = compute(keypoints(), "frontal", up_cam=np.array([0.0, -1.0, 0.0]))
    assert m["elbow_r"] == pytest.approx(90, abs=1)  # flexion = 180 - interior angle
    assert m["elbow_l"] < 10
    assert m["asym_elbows"] == pytest.approx(m["elbow_r"] - m["elbow_l"], abs=1e-6)
    assert m["_most_asym"][0] == "elbow"
    assert m["trunk_tilt"] < 1 and m["shoulder_level"] < 1 and m["_alignment"] == "3d"
    assert m["symmetry_index"] > 0


def test_alignment_is_measured_against_gravity_when_the_camera_is_tilted():
    """The robot's head looks down 25 deg and is rolled 6 deg: the upright person must still read upright and
    level in 3-D (registered up vector); the image-plane fallback reports the camera's roll as a 'tilt'."""
    a, r = math.radians(25), math.radians(6)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    R = Rz @ Rx
    up = R @ np.array([0.0, -1.0, 0.0])
    kp = keypoints(R)
    m3 = compute(kp, "frontal", up)
    assert m3["trunk_tilt"] < 1.0 and m3["shoulder_level"] < 1.0 and m3["pelvis_level"] < 1.0
    flat = Keypoints(kp.px, kp.conf, None)
    m2 = compute(flat, "frontal", None)
    assert m2["_alignment"] == "image" and m2["shoulder_level"] > 4.0  # the roll leaks into the 2-D estimate


def test_left_right_swap_is_fixed_in_the_frontal_view():
    kp = keypoints(swap=True)
    fixed, swapped = fix_sides(kp, "frontal")
    assert swapped and fixed.px[L_SHO, 0] > fixed.px[R_SHO, 0]
    m = compute(fixed, "frontal", np.array([0.0, -1.0, 0.0]))
    assert m["elbow_r"] == pytest.approx(90, abs=1)
    assert fix_sides(kp, "sagittal")[1] is False
    kp.conf[NOSE] = 0.1  # back to the camera: no swap
    assert fix_sides(kp, "frontal")[1] is False


def test_ppas_entry_logs_and_summary(tmp_path):
    s = PosturalSession({"position": "sitting"}, tmp_path, "es")
    t = 0.0
    for _ in range(4):
        t += 2.1
        s.update(keypoints(), np.array([0.0, -1.0, 0.0]), now=t, rula=3, reba=4)
    s.key(ord("4"))  # standing
    assert s.position == "standing" and not s.filter.values  # smoothing restarts
    s.key(ord("g"))
    assert s.ppas.active and "Habilidad" in s.status()["ppas_prompt"]
    for k in "9":  # out of range for "ability": ignored
        s.key(ord(k))
    assert s.ppas.stage == 0
    for k in "5342":
        s.key(ord(k))
    assert not s.ppas.active and s.message == i18n.t("ppas.saved", "es")
    s.record_ppas({"ability": 7, "frontal": 6, "sagittal": 0, "support": "none"})
    with pytest.raises(ValueError):
        s.record_ppas({"ability": 8, "frontal": 0, "sagittal": 0})
    summary = s.close()
    rows = list(csv.DictReader(open(tmp_path / "ppas.csv")))
    assert [(r["position"], r["ability_1_7"], r["support"]) for r in rows] == [
        ("standing", "5", "cushions"),
        ("standing", "7", "none"),
    ]
    obs = list(csv.DictReader(open(tmp_path / "postural_observations.csv")))
    assert len(obs) == 4 and obs[0]["reba"] == "4" and float(obs[0]["asym_elbows"]) > 50
    summ = list(csv.DictReader(open(summary)))
    assert any(r["indicator"] == "asym_elbows" and r["position"] == "sitting" for r in summ)


def test_every_string_exists_in_english_and_spanish():
    for key, entry in i18n._T.items():
        assert set(entry) == {"en", "es"}, key
    assert i18n.norm_lang("Español") == "es" and i18n.norm_lang("en-US") == "en"
    assert i18n.t("pos.sitting", "es") == "Sedestación" and i18n.t("pos.sitting", "en") == "Sitting"
    for key in (
        [k for k, *_ in postural.JOINTS] + [k for k, *_ in postural.ALIGN] + [o for _, o in postural.PAIRS]
    ):
        assert i18n.t(f"m.{key}", "es") != f"m.{key}"


# ---------------------------------------------------------------------------------------- body + barrier
def test_base_circles_cover_the_real_base_but_the_old_ones_did_not():
    b = StretchBody()
    d = b.dims
    corners = [(x, y) for x in d.base_x for y in d.base_y]
    new = [(c.x, c.y, c.r) for c in b.base_circles()]
    old = [(0.08, 0.0, 0.21), (-0.08, 0.0, 0.21)]

    def covered(circles):
        return all(any(math.hypot(x - cx, y - cy) <= r + 1e-9 for cx, cy, r in circles) for x, y in corners)

    assert covered(new) and not covered(old)


def test_arm_circles_follow_extension_and_lift():
    b = StretchBody()
    stowed = b.circles(POSES["stow"])
    assert all(c.part == "base" for c in stowed)  # folded gripper stays over the base
    out = b.circles({"lift": 0.75, "arm": 0.4, "wrist_yaw": 0.0, "wrist_pitch": 0.0})
    arm = [c for c in out if c.part == "arm"]
    assert arm and min(c.y for c in arm) < -0.8  # reaches ~0.95 m to the right
    assert all(0.7 < c.z_min < 0.85 and c.z_max > 0.95 for c in arm)  # at the arm's height, not the lidar's
    shapes = {s.name: s for s in b.shapes({"lift": 0.75, "arm": 0.4})}
    assert {"base", "mast", "head", "carriage", "arm", "gripper"} <= set(shapes)


def test_barrier_sees_a_table_top_at_arm_height_that_the_lidar_misses():
    """Arm out to the right (-y) at table height, a table top just in front of the arm. Turning counter-clockwise
    sweeps the arm forward into it: with the body footprint the filter cuts the turn; with the legacy footprint
    (2-D, base only) it does not. Turning the other way stays free."""
    joints = {"lift": 0.6, "arm": 0.3, "wrist_yaw": 0.0, "wrist_pitch": 0.0}
    table = np.array([[x, y, 0.78] for x in np.linspace(0.3, 1.2, 19) for y in np.linspace(-1.1, -0.5, 13)])
    c = CBFSafety({})
    c.joints = joints
    r = c.filter(0.0, 0.6, table)
    assert r.w < 0.3 and r.modified
    assert c.filter(0.0, -0.6, table).w == pytest.approx(-0.6)  # swinging the arm away is not limited
    legacy = CBFSafety({"footprint": "legacy"})
    assert legacy.filter(0.0, 0.6, table).w == pytest.approx(0.6)
    floor_pts = table.copy()
    floor_pts[:, 2] = 0.166  # the same points at lidar height are only checked against the base circles: free
    c2 = CBFSafety({})
    c2.joints = joints
    assert c2.filter(0.0, 0.6, floor_pts).w == pytest.approx(0.6)


# ---------------------------------------------------------------------------------------- arm sequences
class FakeArmRobot:
    has_arm = has_base = True
    runstop = False

    def __init__(self, homed=False, joints=None):
        self.homed = homed
        self.joints = dict(joints or POSES["stow"])
        self.moves = []
        self.sent = []

    def set_joints(self, **t):
        self.moves.append(dict(t))
        self.joints.update(t)  # arrives instantly

    def _send(self, msg):
        self.sent.append(msg)
        if msg.get("cmd") == "home":
            self.homed = True

    def home(self):
        self._send({"cmd": "home"})

    def move_head(self, pan, tilt):
        self.sent.append({"cmd": "look", "pan": pan, "tilt": tilt})

    def drive(self, v, w):
        pass


class FakeWorld:
    def __init__(self, pts=None):
        self.pts = pts
        self.cbf = CBFSafety({})

    def obstacle_points(self):
        return self.pts


def test_startup_homes_only_when_the_arm_sweep_is_clear():
    said = []
    r = FakeArmRobot(homed=False)
    chair = np.array([[-0.05, -0.75, 0.5], [0.0, -0.8, 0.45]])  # where the arm extends while homing
    res = ArmMotion(r, FakeWorld(chair), said.append, "en", {"step_timeout_s": 1}).startup()
    assert res["reason"] == "blocked" and not any(m.get("cmd") == "home" for m in r.sent) and said
    r2 = FakeArmRobot(homed=False)
    res = ArmMotion(r2, FakeWorld(np.array([[1.5, 0.0, 0.166]])), None, "es", {"step_timeout_s": 1}).startup()
    assert res["ok"] and r2.homed
    # from the stowed pose: lift first, then unfold the wrist, then pitch
    assert list(r2.moves[0]) == ["lift"] and "wrist_yaw" in r2.moves[2] and "wrist_pitch" in r2.moves[3]
    assert r2.joints["lift"] == POSES["ready"]["lift"] and r2.joints["wrist_yaw"] == 0.0


def test_shutdown_retracts_folds_then_lowers_and_stops_above_an_obstacle():
    r = FakeArmRobot(
        homed=True, joints={"lift": 0.8, "arm": 0.35, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "wrist_roll": 0.0}
    )
    res = ArmMotion(r, FakeWorld(np.zeros((0, 3))), None, "en", {"step_timeout_s": 1}).shutdown()
    keys = [list(m) for m in r.moves]
    assert (
        keys[0] == ["arm"] and "wrist_pitch" in keys[1] and keys[2] == ["wrist_yaw"] and keys[3] == ["lift"]
    )
    assert res["ok"] and r.joints["lift"] == pytest.approx(POSES["stow"]["lift"])
    # something sits on the base under the arm: the lift stops above it
    box = np.array([[-0.06, -0.05, 0.45]])
    r2 = FakeArmRobot(
        homed=True, joints={"lift": 0.8, "arm": 0.0, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "wrist_roll": 0.0}
    )
    res2 = ArmMotion(r2, FakeWorld(box), None, "en", {"step_timeout_s": 1}).shutdown()
    assert res2["ok"] and r2.joints["lift"] > 0.4


def test_pipeline_commands_from_vr_and_language_switch(tmp_path):
    from test_follow import FakeHead
    from test_pipeline import FakeEstimator, FakeLLM, FakeSource, FakeSpeaker

    from stretch_posture_coach.pipeline import Pipeline

    cfg = load_config(
        overrides={
            "logging": {"sessions_dir": str(tmp_path / "s")},
            "ui": {"language": "en"},
            "analysis": {"calibration_file": str(tmp_path / "c")},
            "survey": {"enabled": False},
            "coach": {"greet": False},
        }
    )
    src = FakeSource([(1, {})])
    p = Pipeline(
        cfg,
        source=src,
        estimator=FakeEstimator(src),
        head=FakeHead(),
        speaker=FakeSpeaker(),
        llm=FakeLLM(),
        window=False,
        stream=False,
        vr=False,
    )
    try:
        assert p.command({"cmd": "language", "value": "es"})["ok"]
        assert p.lang == "es" and p.coach.persona.spanish and cfg["coach"]["language"] == "Spanish"
        out = p.command({"cmd": "position", "value": "supine"}, "VR viewer")
        assert out["postural"]["position_label"] == "Supino"
        assert p.command({"cmd": "view", "value": "sagittal"})["postural"]["view"] == "sagittal"
        assert p.command({"cmd": "ppas", "ability": 3, "frontal": 2, "sagittal": 1, "support": "manual"})[
            "ok"
        ]
        assert not p.command({"cmd": "ppas", "ability": 0, "frontal": 2, "sagittal": 1})["ok"]
        assert not p.command({"cmd": "nope"})["ok"]
        session = p.logger.dir
    finally:
        p.close()
    rows = list(csv.DictReader(open(session / "ppas.csv")))
    assert rows[0]["position"] == "supine" and rows[0]["support"] == "manual"
