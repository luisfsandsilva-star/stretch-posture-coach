"""Fixes from the Nov 22 sessions: fall cues during the robot's own camera motion, and a survey that restarted
after every fall check and never finished."""

from stretch_posture_coach.fall import CHECK, IMPACT, OK, FallDetector, FallFeatures
from stretch_posture_coach.survey import Survey


def _f(t, hip_y=0.4, torso=0.25, present=True, incl=10.0, hip_h=0.9, cam=0.0):
    return FallFeatures(
        t=t, present=present, inclination=incl, hip_height=hip_h, hip_y=hip_y, torso_len=torso, cam_dps=cam
    )


def _drop(det, cam_dps, t0=0.0):
    """Hips go from 0.9 m to 0.3 m and 1.4 torso lengths down in 0.5 s, then stay up-right-ish (sitting)."""
    out = []
    for i in range(10):
        out.append(det.update(_f(t0 + i * 0.1, cam=cam_dps)))
    for i in range(5):
        k = (i + 1) / 5
        out.append(det.update(_f(t0 + 1.0 + i * 0.1, hip_y=0.4 + 0.35 * k, hip_h=0.9 - 0.6 * k, cam=cam_dps)))
    return [o for o in out if o]


def test_descent_counts_when_the_camera_is_still():
    det = FallDetector({})
    ch = _drop(det, 0.0)
    assert ch and ch[0][0] == IMPACT


def test_descent_ignored_while_the_camera_turns():
    det = FallDetector({})
    assert _drop(det, 40.0) == []  # survey sweep / head following: image motion is the robot's
    assert det.state == OK


def test_vanish_ignored_while_the_camera_turns():
    det = FallDetector({})
    for i in range(10):  # descending in view while the head pans away
        det.update(_f(i * 0.1, hip_y=0.4 + 0.03 * i, cam=30.0))
    ch = det.update(_f(1.05, present=False, cam=30.0))
    assert ch is None and det.state == OK


def test_lying_person_found_after_the_camera_stops_is_checked():
    det = FallDetector({})
    for i in range(10):
        det.update(_f(i * 0.1, cam=30.0))  # camera turning
    ch = None
    for i in range(20):  # camera still; the person is on the floor
        ch = ch or det.update(_f(1.0 + i * 0.1, incl=80, hip_h=0.2, cam=0.0))
    assert ch is not None and ch[0] == CHECK and "after the camera moved" in ch[1]


def test_lying_on_a_sofa_after_motion_is_not_checked():
    det = FallDetector({})
    for i in range(10):
        det.update(_f(i * 0.1, cam=30.0))
    for i in range(20):
        f = _f(1.0 + i * 0.1, incl=80, hip_h=0.4, cam=0.0)
        f.support = "sofa"
        assert det.update(f) is None


class _Head:
    available = True
    has_base = False

    def __init__(self):
        self.looks = []

    def look(self, pan, tilt, now):
        self.looks.append((round(pan, 2), round(tilt, 2)))


class _World:
    def __init__(self):
        self.resets = 0

    def reset_registration(self):
        self.resets += 1

    def obstacle_points(self):
        return None

    def status(self):
        return {"lidar": {"enabled": False, "matched": 0}, "floor": {"floor_fits": 2}, "map_voxels": 5000}


def _survey():
    cfg = {
        "survey": {"steps": 6, "dwell_s": 1.0, "settle_s": 0.5, "rotate_base": "off", "max_interruptions": 3}
    }
    return Survey(cfg, _Head(), _World())


def test_survey_resumes_where_it_was_interrupted():
    s, t = _survey(), 0.0
    s.start(t)
    while not (s.phase == "sweep" and s.i == 3):
        t += 0.1
        s.step(t)
    s.abort()  # fall check
    assert s.paused and s.phase == "idle"
    t += 15.0
    assert s.resume(t) is None
    assert s.phase == "sweep" and s.i == 3
    assert s.world.resets == 1  # the map was not cleared again
    r = None
    while r is None:
        t += 0.1
        r = s.step(t)
    assert r == "done" and s.result["interruptions"] == 1 and not s.result["partial"]


def test_survey_finishes_with_the_partial_map_after_too_many_interruptions():
    s, t = _survey(), 0.0
    s.start(t)
    r = None
    for _ in range(4):  # 4 > max_interruptions
        t += 0.6
        s.step(t)
        s.abort()
        t += 5.0
        r = s.resume(t)
        if r:
            break
    assert r == "done" and s.result["partial"] and s.result["interruptions"] == 4
    assert not s.running
