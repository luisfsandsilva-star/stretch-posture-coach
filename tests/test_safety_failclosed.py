"""Fail-closed motion safety: no obstacle data, stale data or non-finite input must never produce motion."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from stretch_posture_coach.cbf import CBFSafety, SafeBase
from stretch_posture_coach.config import load_config
from stretch_posture_coach.slam2d import Localizer

NAN, INF = float("nan"), float("inf")
EMPTY = np.zeros((0, 2))


# ---------------------------------------------------------------------------------------- CBF filter
@pytest.fixture
def cbf():
    return CBFSafety(load_config()["safety"])


@pytest.mark.parametrize("v,w", [(NAN, 0.0), (0.2, NAN), (INF, 0.0), (0.0, -INF)])
def test_filter_rejects_non_finite_commands(cbf, v, w):
    r = cbf.filter(v, w, EMPTY)
    assert (r.v, r.w) == (0.0, 0.0) and not r.feasible and r.reason


def test_filter_without_obstacle_data_stops(cbf):
    r = cbf.filter(0.2, 0.3, None)
    assert (r.v, r.w) == (0.0, 0.0) and not r.feasible and r.reason == "no obstacle data"
    # an empty array is different: "the lidar sees nothing nearby"
    r = cbf.filter(0.2, 0.3, EMPTY)
    assert r.feasible and r.v == pytest.approx(0.2) and r.w == pytest.approx(0.3)


def test_filter_never_faster_and_never_reversed(cbf):
    r = cbf.filter(0.2, 0.3, EMPTY, v_max=0.1, w_max=0.2)
    assert 0.0 <= r.v <= 0.1 and abs(r.w) <= 0.2
    wall = np.array([[0.6, y] for y in np.linspace(-0.5, 0.5, 21)])  # wall ahead
    r = cbf.filter(0.3, 0.0, wall)
    assert 0.0 <= r.v < 0.3  # slowed, but not pushed backward
    r = cbf.filter(-0.3, 0.0, wall)
    assert r.v == pytest.approx(-0.3)  # backing off from the wall is free


def test_inside_the_margin_backing_off_is_allowed_approaching_is_not(cbf):
    # an obstacle already inside the safety margin, just in front of the base
    close = np.array([[0.22, y] for y in np.linspace(-0.15, 0.15, 7)])
    fwd = cbf.filter(0.2, 0.0, close)
    back = cbf.filter(-0.2, 0.0, close)
    assert fwd.v <= 1e-6
    assert back.feasible and back.v < -0.05


def test_limit_step_fails_closed(cbf):
    assert cbf.limit_step(0.1, 0.0, None)[:2] == (0.0, 0.0)
    assert cbf.limit_step(NAN, 0.0, EMPTY)[:2] == (0.0, 0.0)
    assert cbf.limit_step(0.0, INF, EMPTY)[:2] == (0.0, 0.0)
    sx, st, res = cbf.limit_step(0.1, 0.2, EMPTY)
    assert (sx, st) == pytest.approx((0.1, 0.2)) and res.feasible


# ---------------------------------------------------------------------------------------- follow steps
class StepRobot:
    def __init__(self):
        self.steps = []

    def base_translate(self, m):
        self.steps.append(("t", m))

    def base_rotate(self, rad, compensate_head=True):
        self.steps.append(("r", rad))


def test_safebase_refuses_steps_without_a_world_or_data():
    r = StepRobot()
    sb = SafeBase(r)  # no world model attached
    sb.base_translate(0.1)
    sb.base_rotate(0.3)
    assert not r.steps and "refused" in sb.last_note
    stale = SimpleNamespace(cbf=CBFSafety({}), obstacle_points=lambda: None)
    sb.world = stale
    sb.base_translate(0.1)
    assert not r.steps
    sb.world = SimpleNamespace(cbf=CBFSafety({}), obstacle_points=lambda: EMPTY)
    sb.base_translate(0.1)
    assert r.steps == [("t", pytest.approx(0.1))]


# ---------------------------------------------------------------------------------------- scan age
def test_localizer_goes_stale_when_scans_stop():
    loc = Localizer({})
    assert not loc.fresh(0.5) and math.isinf(loc.scan_age())
    loc.enabled, loc.last_rx = True, 100.0
    assert loc.fresh(0.5, now=100.3)
    assert not loc.fresh(0.5, now=100.8)


def test_live_world_has_no_obstacle_data_when_the_lidar_is_stale():
    from stretch_posture_coach.world import LiveWorld

    cfg = load_config(overrides={"lidar": {"enabled": False}})
    w = LiveWorld(cfg)
    assert w.obstacle_points() is None  # never had a lidar
    w.loc.enabled, w.loc.last_rx = True, time.monotonic()
    w.loc.latest_points = np.array([[1.0, 0.0]])
    pts = w.obstacle_points()
    assert pts is not None and len(pts)
    w.loc.last_rx = time.monotonic() - 5.0  # the lidar stopped 5 s ago
    assert not w.lidar_ok and w.obstacle_points() is None


# ---------------------------------------------------------------------------------------- teleop
class DriveRobot:
    runstop = False
    has_arm = False
    joints: dict = {}

    def __init__(self):
        self.drives = []

    def drive(self, v, w):
        self.drives.append((v, w))


def _clear_world():
    return SimpleNamespace(
        cbf=CBFSafety({}),
        obstacle_points=lambda: EMPTY,
        loc=SimpleNamespace(latest_points=EMPTY),
        base_pose=lambda: np.zeros(3),
    )


def test_teleop_without_lidar_does_not_drive():
    from stretch_posture_coach.teleop import TeleopCommand, TeleopController

    now = time.monotonic()
    stale = SimpleNamespace(cbf=CBFSafety({}), obstacle_points=lambda: None, base_pose=lambda: np.zeros(3))
    for world in (None, stale):
        r = DriveRobot()
        tc = TeleopController(load_config()["teleop"], r, world=world, server=None)
        st = tc.step(TeleopCommand(t=now, drive=(1.0, 1.0)), now)
        assert st["v"] == 0.0 and st["w"] == 0.0 and "no lidar" in st["note"]
        assert all(d == (0.0, 0.0) for d in r.drives)


def test_teleop_message_with_nan_gives_zero_motion():
    from stretch_posture_coach.teleop import TeleopCommand, TeleopController

    now = time.monotonic()
    cmd = TeleopCommand.from_msg(
        {"drive": [NAN, 0.5], "hand": {"p": [0.1, NAN, 0.2], "q": [0, 0, 0, INF]}, "aperture": NAN}, now
    )
    assert tuple(cmd.drive) == (0.0, 0.0)
    assert cmd.hand_p is None and cmd.hand_q is None and cmd.aperture is None
    r = DriveRobot()
    tc = TeleopController(load_config()["teleop"], r, world=_clear_world(), server=None)
    st = tc.step(cmd, now)
    assert st["v"] == 0.0 and st["w"] == 0.0
    assert all(math.isfinite(v) and math.isfinite(w) for v, w in r.drives)


# ---------------------------------------------------------------------------------------- robot helper
def test_helper_clamp_rejects_nan():
    from stretch_posture_coach.robot_helper import clamp

    assert clamp(5, 0, 1) == 1
    with pytest.raises(ValueError):
        clamp(NAN, 0, 1)
    with pytest.raises(ValueError):
        clamp("inf", -1, 1)


# ---------------------------------------------------------------------------------------- arm sequences
class ArmRobot:
    has_arm = has_base = True
    runstop = False

    def __init__(self, homed):
        from stretch_posture_coach.body import POSES

        self.homed = homed
        self.joints = dict(POSES["stow"])
        self.moves, self.homes = [], 0

    def set_joints(self, **t):
        self.moves.append(dict(t))
        self.joints.update(t)

    def home(self):
        self.homes += 1
        self.homed = True

    def move_head(self, pan, tilt):
        pass

    def drive(self, v, w):
        pass


def test_homing_refuses_without_obstacle_data():
    from stretch_posture_coach.motion import ArmMotion

    said = []
    r = ArmRobot(homed=False)
    m = ArmMotion(r, SimpleNamespace(cbf=CBFSafety({}), obstacle_points=lambda: None), said.append, "en")
    m.data_wait_s = 0.2
    res = m.startup()
    assert res["reason"] == "no obstacle data" and r.homes == 0 and not r.moves and said


def test_stow_keeps_the_lift_up_without_obstacle_data():
    from stretch_posture_coach.motion import ArmMotion

    r = ArmRobot(homed=True)
    r.joints.update(lift=0.8, arm=0.0, wrist_yaw=0.0)
    res = ArmMotion(r, None, None, "en", {"step_timeout_s": 1}).shutdown()
    assert not res["ok"] and res["reason"] == "no obstacle data"
    assert all("lift" not in mv for mv in r.moves) and r.joints["lift"] == 0.8


# ---------------------------------------------------------------------------------------- pipeline gating
@pytest.fixture
def pipeline(tmp_path):
    from test_follow import FakeHead
    from test_pipeline import FakeEstimator, FakeLLM, FakeSource, FakeSpeaker

    from stretch_posture_coach.pipeline import Pipeline

    class Head(FakeHead):
        cancels = 0

        def cancel_motion(self):
            self.cancels += 1

    cfg = load_config(
        overrides={
            "logging": {"enabled": False},
            "analysis": {"calibration_file": str(tmp_path / "c.json")},
            "survey": {"enabled": False},
            "coach": {"greet": False},
        }
    )
    src = FakeSource([(1, {})])
    return Pipeline(
        cfg,
        source=src,
        estimator=FakeEstimator(src),
        head=Head(),
        speaker=FakeSpeaker(),
        llm=FakeLLM(),
        window=False,
        stream=False,
        vr=False,
        log_session=False,
    )


def test_arm_commands_only_in_autonomous_or_teleop(pipeline):
    from stretch_posture_coach.modes import Mode

    calls = []
    pipeline.motion = SimpleNamespace(shutdown=lambda: calls.append("stow"), startup=lambda home: None)
    for mode in (Mode.SURVEY, Mode.FALL_RESPONSE, Mode.SAFE_STOP):
        pipeline.fsm.mode = mode
        res = pipeline.command({"cmd": "stow"})
        assert not res["ok"] and mode.value in res["error"]
    assert not calls
    pipeline.fsm.mode = Mode.AUTONOMOUS
    assert pipeline.command({"cmd": "stow"})["ok"]
    for _ in range(50):
        if calls:
            break
        time.sleep(0.02)
    assert calls == ["stow"]


def test_fall_and_runstop_cancel_running_motion(pipeline):
    from stretch_posture_coach.modes import Ev, Mode

    head = pipeline.head
    pipeline._on_mode(Mode.AUTONOMOUS, Mode.FALL_RESPONSE, Ev.FALL, {})
    pipeline._on_mode(Mode.AUTONOMOUS, Mode.SAFE_STOP, Ev.RUNSTOP, {})
    assert head.cancels == 2
