"""Scripted HRI session in the MuJoCo twin, recorded for a demo video.

Runs the real Pipeline (YOLO posture backbone, RULA/REBA + symmetry, coach, fall check, teleop with the lidar CBF,
VR commands, arm homing/stow) against MujocoStretchSim, and records everything a renderer needs:

  out/states.npz      sim states at 30 Hz (wall clock, qpos, mocap) for offline rendering
  out/headcam/*.jpg   the head-camera view with the skeleton overlay, one per pipeline step
  out/steps.jsonl     per step: mode, language, postural indicators, coach line, CBF circles, teleop state
  out/events.jsonl    speech (with a WAV per line), operator commands, voice relay, phase marks
  out/audio/*.wav     espeak-ng audio of every spoken line (robot and operator voices)

    MUJOCO_GL=osmesa STRETCH_MUJOCO_MODELS=... uv run python scripts/sim_demo.py --out /tmp/demo
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stretch_posture_coach.config import load_config  # noqa: E402
from stretch_posture_coach.pipeline import Pipeline, make_estimator  # noqa: E402
from stretch_posture_coach.speech import Speaker, _Engine  # noqa: E402
from stretch_posture_coach.teleop import TeleopCommand  # noqa: E402
from stretch_posture_coach.visualize import draw  # noqa: E402

PARK = (20.0, 0.0)
CHILD_XY = (1.5, 0.0)
VOICES = {"robot": {"en": "en-us", "es": "es-419"}, "operator": {"en": "en-us+f3", "es": "es-419+f3"}}


class Recorder:
    def __init__(self, out: Path):
        self.out = out
        (out / "audio").mkdir(parents=True, exist_ok=True)
        (out / "headcam").mkdir(parents=True, exist_ok=True)
        self.events = open(out / "events.jsonl", "w")
        self.steps = open(out / "steps.jsonl", "w")
        self.lock = threading.Lock()
        self.n_audio = 0

    def ev(self, kind: str, **d) -> None:
        with self.lock:
            self.events.write(
                json.dumps({"t": time.monotonic(), "kind": kind, **d}, ensure_ascii=False) + "\n"
            )
            self.events.flush()

    def tts(self, text: str, who: str, lang: str) -> tuple[str, float]:
        with self.lock:
            self.n_audio += 1
            path = self.out / "audio" / f"{self.n_audio:03d}_{who}.wav"
        voice = VOICES[who][lang]
        rate = "160" if who == "robot" else "170"
        subprocess.run(
            [shutil.which("espeak-ng"), "-v", voice, "-s", rate, "-w", str(path), text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(str(path)) as w:
            dur = w.getnframes() / w.getframerate()
        return str(path), dur


class RecEngine(_Engine):
    name = "rec"

    def __init__(self, rec: Recorder, who: str = "robot", lang: str = "en"):
        self.rec, self.who, self.lang = rec, who, lang

    def say(self, text: str) -> None:  # blocks for the length of the line, like a real voice
        t0 = time.monotonic()
        path, dur = self.rec.tts(text, self.who, self.lang)
        self.rec.ev("speech", who=self.who, text=text, lang=self.lang, wav=path, dur=dur, t0=t0)
        time.sleep(max(0.0, dur - (time.monotonic() - t0)))


class RecSpeaker(Speaker):
    def __init__(self, cfg: dict, rec: Recorder, lang: str):
        super().__init__({**cfg, "engine": "print"})
        self.engine = RecEngine(rec, "robot", lang)

    def set_language(self, lang: str) -> None:
        self.engine.lang = "es" if str(lang).lower().startswith("es") else "en"


class Operator:
    """The headset web client (scripts/vr_operator.py in headless Chrome), driven over its stdin."""

    def __init__(self, python: str, out: Path, cfg: dict):
        import queue

        url = f"https://127.0.0.1:{cfg['vr'].get('port', 8443)}/"
        self.proc = subprocess.Popen(
            [
                python,
                str(Path(__file__).with_name("vr_operator.py")),
                "--url",
                url,
                "--out",
                str(out / "vrview"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=open(out / "vr_client.log", "w"),
            text=True,
        )
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        first = self.q.get(timeout=120)
        assert first.get("ready"), first
        self.lock = threading.Lock()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                self.q.put(json.loads(line))
            except ValueError:
                pass

    def send(self, msg: dict, timeout: float = 20.0) -> dict:
        with self.lock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            try:
                return self.q.get(timeout=timeout)
            except Exception:
                return {"ok": False}

    def close(self) -> None:
        try:
            self.send({"op": "quit"}, timeout=5)
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/demo")
    ap.add_argument("--quick", action="store_true", help="short run to test the scenario")
    ap.add_argument(
        "--vr-client",
        default="",
        help="python with playwright: run the real headset client "
        "(scripts/vr_operator.py) as the operator and record its view",
    )
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    rec = Recorder(out)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        handlers=[logging.FileHandler(out / "run.log"), logging.StreamHandler()],
    )
    for noisy in ("ultralytics", "urllib3", "websockets", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(
        overrides={
            "ui": {"language": "en"},
            "llm": {"enabled": False},
            "speech": {"engine": "print"},
            "display": {"stream": False, "window": False},
            "logging": {"sessions_dir": str(out / "sessions")},
            "camera": {"height_m": 1.322},
            "lidar": {"min_range_m": 0.3},
            "vr": {"enabled": True},
            "voice": {"enabled": False},
            "teleop": {"pin": "000000"},
            "thresholds": {"hold_s": 3},
            "coach": {"min_interval_s": 14, "repeat_interval_s": 60},
            "scene": {"record_hz": 4},
        }
    )
    est = make_estimator(
        cfg
    )  # before the simulator: torch must not load triton after the OSMesa context exists
    from stretch_posture_coach.mujoco_sim import MujocoStretchSim, SimCamera, SimStretch

    poses = [
        {"name": "child_sit", "position": "sitting_slouched", "xy": list(CHILD_XY), "yaw": 0.0},
        {"name": "child_stand", "position": "standing", "xy": list(PARK), "yaw": 0.0},
        {"name": "child_lie", "position": "supine", "xy": [PARK[0], 3.0], "yaw": 0.0},
    ]
    s = MujocoStretchSim({**cfg["sim"], "person": {"poses": poses}, "record_hz": 30.0})
    head = SimStretch(cfg["robot"], s)
    cam = SimCamera(s)
    rec.ev("phase", name="homing", speed=4.0)
    p = Pipeline(cfg, source=cam, estimator=est, head=head, speaker=RecSpeaker(cfg["speech"], rec, "en"))

    # the operator's headset: engage/disengage teleop and send stick commands as the VR client would
    vr_cls = type(p.vr)

    class DemoVR(vr_cls):
        demo_engaged = False
        demo_cmd = None

        @property
        def teleop_engaged(self):
            return self.demo_engaged

        @property
        def teleop_owner_connected(self):
            return self.demo_engaged

        def teleop_command(self):
            return self.demo_cmd

    op = Operator(a.vr_client, out, cfg) if a.vr_client else None
    if op is None:
        p.vr.__class__ = DemoVR  # no headset client: inject the operator's commands directly
    vr = p.vr

    def swap(to: str, xy=CHILD_XY) -> None:
        for q in poses:
            s.set_person(xy if q["name"] == to else (PARK[0], 3.0 * poses.index(q)), 0.0, q["name"])
        rec.ev("child", pose=to)

    def topple(name: str, dur: float = 1.0, deg: float = -85.0) -> None:
        """The standing child falls sideways (pivoting on the feet), then lies on the floor."""
        m = s.model
        mid = m.body_mocapid[m.body(name).id]
        t0 = time.monotonic()
        while (u := (time.monotonic() - t0) / dur) < 1.0:
            th = np.radians(deg) * u * u  # accelerating, like a fall
            with s.lock:
                s.data.mocap_quat[mid] = [np.cos(th / 2), np.sin(th / 2), 0, 0]
            time.sleep(0.02)
        with s.lock:
            s.data.mocap_quat[mid] = [1, 0, 0, 0]
        swap("child_lie", (CHILD_XY[0], CHILD_XY[1] + 0.5))

    def press(label: str, msg: dict) -> dict:
        if op is not None:  # through the headset client's panel
            r = op.send({"op": "press", "label": label})
        else:
            r = p.command(msg, who="vr")
        rec.ev("panel", label=label, msg=msg, ok=r.get("ok"))
        return r

    def engage(on: bool) -> None:
        if op is not None:
            r = op.send({"op": "claim" if on else "release"})
            rec.ev("panel", label="Take control" if on else "Release control", msg={}, ok=r.get("ok"))
        else:
            vr.demo_engaged = on

    last_stick = [None]

    def stick(d) -> None:
        if op is not None:
            if d != last_stick[0]:
                last_stick[0] = d
                op.send({"op": "stick", "drive": d})
        else:
            vr.demo_cmd = TeleopCommand(t=time.monotonic(), drive=tuple(d)) if d else None

    def operator_says(heard: str, lang: str) -> None:
        path, dur = rec.tts(heard, "operator", lang)
        rec.ev("speech", who="operator", text=heard, lang=lang, wav=path, dur=dur, t0=time.monotonic())
        time.sleep(dur + 0.8)  # push-to-talk release + speech-to-text
        from stretch_posture_coach.voice import rule_relay

        said = rule_relay(heard, lang == "es") or heard
        rec.ev("relay", heard=heard, said=said)
        p._expert_say(said)

    def wait(cond, timeout: float) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout and running[0]:
            if cond():
                return True
            time.sleep(0.1)
        return False

    def mode() -> str:
        return p.fsm.mode.value

    def scenario() -> None:
        try:
            rec.ev("phase", name="survey", speed=4.0)
            p.coach.greet()
            wait(lambda: mode() == "survey", 10)
            wait(lambda: mode() != "survey", 150)
            rec.ev("phase", name="find", speed=3.0)
            wait(lambda: last["present"], 60)
            rec.ev("phase", name="observe_sitting", speed=1.0)
            time.sleep(2)
            press("Sitting", {"cmd": "position", "value": "sitting"})
            time.sleep(1.5)
            press("Frontal", {"cmd": "view", "value": "frontal"})
            # wait for a coaching tip (slouching) in English
            wait(lambda: last["tips"] > 0, 40)
            time.sleep(5)
            press("ES", {"cmd": "language", "value": "es"})
            time.sleep(5)
            operator_says("Pregúntale cómo se siente", "es")
            time.sleep(6)
            rec.ev("phase", name="ppas", speed=1.0)
            if op is not None:
                r = op.send({"op": "ppas", "values": [4, 2, 3, 1]}, timeout=60)
                rec.ev(
                    "panel", label="Registrar PPAS → 4 · 2 · 3 · manual", msg={"cmd": "ppas"}, ok=r.get("ok")
                )
            else:
                press("PPAS", {"cmd": "ppas_start"})
                for d in (4, 2, 3, 1):
                    time.sleep(1.2)
                    press(str(d), {"cmd": "ppas_digit", "value": d})
            time.sleep(4)
            rec.ev("phase", name="standing", speed=1.0)
            swap("child_stand")
            time.sleep(1.0)
            press("Bipedestación", {"cmd": "position", "value": "standing"})
            time.sleep(12 if not a.quick else 4)
            rec.ev("phase", name="fall", speed=1.0)
            topple("child_stand", dur=1.8)
            wait(lambda: p.fall.active, 10)
            time.sleep(5)
            swap("child_stand")
            time.sleep(3)
            if op is not None:  # the operator sees the child back up in the headset and acknowledges
                op.send({"op": "ack"})
            else:
                p.request_fall_ack("vr")
            rec.ev("panel", label="Fall check: acknowledged (grip hold)", msg={"cmd": "fall_ack"}, ok=True)
            wait(lambda: not p.fall.active, 15)
            time.sleep(5)
            rec.ev("phase", name="teleop", speed=1.0)
            engage(True)
            time.sleep(4)
            rec.ev("phase", name="drive", speed=2.0)
            t0 = time.monotonic()
            stopped = None
            while time.monotonic() - t0 < 40 and running[0]:  # stick full forward, toward the child
                stick([1.0, 0.0])
                st = p.teleop.state
                if st.get("active") and abs(st.get("v") or 0) < 0.02 and time.monotonic() - t0 > 3:
                    stopped = stopped or time.monotonic()
                    if time.monotonic() - stopped > 4:
                        break
                time.sleep(0.1)
            drive_s = (stopped or time.monotonic()) - t0
            rec.ev("barrier_hold", t_drive=drive_s)
            stick(None)
            time.sleep(2)
            t0 = time.monotonic()
            stick([-1.0, 0.0])
            while time.monotonic() - t0 < 0.7 * drive_s and running[0]:
                if op is None:
                    stick([-1.0, 0.0])  # back off
                time.sleep(0.05)
            stick(None)
            rec.ev("phase", name="teleop_end", speed=1.0)
            time.sleep(1.5)
            engage(False)
            time.sleep(5)
            rec.ev("phase", name="stow", speed=2.0)
            press("Brazo a reposo", {"cmd": "stow"})
            time.sleep(1.0)
            wait(lambda: not any(t.name == "arm-stow" for t in threading.enumerate()), 90)
            time.sleep(3)
        except Exception as e:
            logging.exception("scenario: %s", e)
        finally:
            running[0] = False

    running = [True]
    last = {"present": False, "tips": 0}
    p.cfg["robot"]["stow_on_exit"] = False  # the operator already stowed the arm from VR
    th = threading.Thread(target=scenario, daemon=True)
    th.start()
    k = 0
    while running[0]:
        fr, ts = cam.read()
        if fr is None:
            continue
        msg0 = p.coach.last_message
        pose, asm = p.step(fr, ts)
        last["present"] = bool(asm.present)
        if p.coach.last_message != msg0 and p.fsm.mode.value == "autonomous" and asm.present:
            last["tips"] += 1
        status = {
            "fps": 0,
            "last_message": p.coach.last_message,
            "tilt_deg": "",
            "follow": p.follow_state,
            "follow_enabled": False,
        }
        vis = draw(fr, pose, asm, cfg["thresholds"], status, p.min_vis)
        k += 1
        cv2.imwrite(str(out / "headcam" / f"{k:06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        st = p.postural.status()
        tel = p.teleop.state if p.teleop is not None else {}
        circ = []
        try:
            circ = [list(map(float, c[:3])) for c in p.world.cbf.circles()]
        except Exception:
            pass
        row = {
            "t": time.monotonic(),
            "k": k,
            "mode": mode(),
            "lang": p.lang,
            "present": bool(asm.present),
            "rula": (asm.rula or {}).get("score") if asm.present else None,
            "reba": (asm.reba or {}).get("score") if asm.present else None,
            "postural": st,
            "coach": p.coach.last_message,
            "fall": bool(p.fall.active),
            "teleop": {kk: tel.get(kk) for kk in ("active", "v", "w", "note", "barrier")},
            "circles": circ,
            "collisions": len(getattr(s, "collisions", []) or []),
        }
        rec.steps.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        if k % 30 == 0:
            rec.steps.flush()
            logging.info("demo k=%d mode=%s lang=%s present=%s", k, row["mode"], row["lang"], row["present"])
    if op is not None:
        op.close()
    rec.ev("phase", name="close", speed=2.0)
    p.close()
    rec.ev("phase", name="end", speed=1.0)
    time.sleep(0.5)
    with s.lock:
        R = list(s.recording)
    np.savez_compressed(
        out / "states.npz",
        t_sim=np.array([r[0] for r in R]),
        wall=np.array([r[1] for r in R]),
        qpos=np.array([r[2] for r in R]),
        mocap_pos=np.array([r[3] for r in R]),
        mocap_quat=np.array([r[4] for r in R]),
    )
    s.close()
    rec.steps.close()
    rec.events.close()
    print("recorded", len(R), "states,", k, "steps ->", out)


if __name__ == "__main__":
    main()
