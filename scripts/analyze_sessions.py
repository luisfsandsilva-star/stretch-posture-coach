"""Cross-session analysis of recorded sessions (for the paper and for debugging a deployment).

    uv run python scripts/analyze_sessions.py SESSION [SESSION ...] --out analysis.json [--fig fig.pdf]

Per session: duration and time in view, time per mode, survey outcome, posture (RULA/REBA bands, neck/trunk),
fall cues (impacts, checks, alarms, how each ended, the mode it happened in and how fast the camera was turning,
estimated from the registered keyframe poses), the scene-graph context the robot spoke, the operator's relayed
utterances, and why the coach did or did not speak (frames with an active issue that were muted after a fall
check, or within the quiet interval after other speech).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

SPOKEN = ("greet", "announce", "expert", "fall", "issue", "praise", "break", "coach")


def _rot_deg(A: np.ndarray, B: np.ndarray) -> float:
    R = A[:3, :3].T @ B[:3, :3]
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))))


def analyze(sd: Path, ego_dps: float = 8.0) -> dict:
    sd = Path(sd)
    rows = list(csv.DictReader(open(sd / "metrics.csv", newline="")))
    ev = [json.loads(ln) for ln in open(sd / "events.jsonl") if ln.strip()]
    num = lambda v: float(v) if v not in ("", None) else np.nan  # noqa: E731
    w = np.array([num(r["wall_time"]) for r in rows])
    pres = np.array([r["present"] == "1" for r in rows])
    t0, t1 = float(np.nanmin(w)), float(np.nanmax(w))
    dt = np.diff(w, append=w[-1])
    dt = np.clip(dt, 0, 1.0)

    # ---- modes
    modes = [e for e in ev if e.get("kind") == "mode"]
    cur = modes[0]["from"] if modes else "autonomous"
    segs, ts = [], t0
    for e in modes:
        segs.append((cur, ts, e["wall_time"]))
        cur, ts = e["to"], e["wall_time"]
    segs.append((cur, ts, t1))
    mode_min, mode_view = Counter(), Counter()
    for m, a, b in segs:
        mode_min[m] += max(0.0, b - a) / 60
        sel = (w >= a) & (w < b)
        mode_view[m] += float((dt * (pres & sel)).sum()) / 60

    def mode_at(t):
        m = segs[0][0]
        for mm, a, _ in segs:
            if a <= t:
                m = mm
        return m

    survey = None
    if (sd / "survey.json").exists():
        survey = json.loads((sd / "survey.json").read_text())

    # ---- in-view continuity
    runs, start = [], None
    for i, x in enumerate(pres):
        if x and start is None:
            start = i
        if (not x or i == len(pres) - 1) and start is not None:
            runs.append(w[i] - w[start])
            start = None
    runs = np.array(runs) if runs else np.zeros(1)

    # ---- posture (in view)
    def col(k):
        return np.array([num(r.get(k)) for r, p in zip(rows, pres, strict=True) if p])

    reba, rula = col("reba"), col("rula")
    wrap = lambda a: ((a + 180.0) % 360.0) - 180.0  # noqa: E731
    neck, trunk = wrap(col("neck_flexion")), wrap(col("trunk_flexion"))
    posture = {
        "rula_mean": round(float(np.nanmean(rula)), 2) if rula.size else None,
        "reba_mean": round(float(np.nanmean(reba)), 2) if reba.size else None,
        "reba_bands": {
            "low_1_3": round(float(np.mean((reba >= 1) & (reba <= 3))), 3),
            "medium_4_7": round(float(np.mean((reba >= 4) & (reba <= 7))), 3),
            "high_8_plus": round(float(np.mean(reba >= 8)), 3),
        }
        if reba.size
        else None,
        "neck_p50": round(float(np.nanpercentile(neck, 50)), 1) if neck.size else None,
        "neck_above_20": round(float(np.nanmean(neck > 20)), 3) if neck.size else None,
        "trunk_p50": round(float(np.nanpercentile(trunk, 50)), 1) if trunk.size else None,
    }

    # ---- camera rotation speed from registered keyframes
    fr = []
    fp = sd / "scene" / "frames.jsonl"
    if fp.exists():
        fr = [json.loads(ln) for ln in open(fp) if ln.strip()]
        fr = [f for f in fr if f.get("T_map_cam")]
    fw = np.array([f["wall"] for f in fr]) if fr else np.zeros(0)
    Ts = [np.array(f["T_map_cam"], float).reshape(4, 4) for f in fr]

    def cam_dps(t, win=1.5):
        idx = np.where((fw >= t - win) & (fw <= t + 0.3))[0]
        sp = [
            _rot_deg(Ts[i], Ts[j]) / (fw[j] - fw[i])
            for i, j in zip(idx[:-1], idx[1:], strict=True)
            if fw[j] > fw[i]
        ]
        return max(sp) if sp else None

    # ---- falls
    falls = [e for e in ev if e.get("kind") == "fall"]
    impacts = []
    for e in falls:
        if e["state"] != "impact":
            continue
        t = e["wall_time"]
        after = [x for x in falls if x["wall_time"] > t and x["state"] != "impact"]
        path = []
        for x in after:
            path.append(x["state"])
            if x["state"] == "ok":
                break
        end = after[len(path) - 1]["reason"] if after and path else None
        sp = cam_dps(t)
        impacts.append(
            {
                "t_min": round((t - t0) / 60, 2),
                "mode": mode_at(t),
                "cue": "left view" if "out of view" in e["reason"] else "descent",
                "cam_dps": None if sp is None else round(sp, 1),
                "ego_gated": sp is not None and sp > ego_dps,
                "path": path,
                "ended": end,
            }
        )
    checks = [e for e in falls if e["state"] == "check"]
    where = Counter()
    for c in checks:
        r = c.get("reason", "")
        where["with_scene_context"] += "(" in r and ("near " in r or " on " in r or "hidden" in r)
        where["hidden_behind"] += "hidden behind" in r
    labels = Counter()
    for c in checks:
        r = c.get("reason", "")
        for tok in ("near ", "on ", "hidden behind "):
            if tok in r:
                labels[r.split(tok, 1)[1].split(" ")[0].strip(",)")] += 1
                break
    ended = Counter()
    for i in impacts:
        e = i["ended"] or ""
        k = (
            "acknowledged (VR/web)"
            if "acknowledged" in e
            else "upright again"
            if "upright" in e
            else "sat / bent (no check)"
            if "not lying" in e
            else "hand raised"
            if "hand" in e
            else "other"
        )
        ended[k] += 1

    # ---- operator speech
    expert = [
        {"heard": e.get("heard"), "said": e.get("text"), "source": e.get("source")}
        for e in ev
        if e.get("kind") == "expert"
    ]

    # ---- why the coach was silent
    spoken_t = sorted(e["wall_time"] for e in ev if e.get("kind") in SPOKEN and e.get("text"))
    fall_t = sorted(e["wall_time"] for e in falls if e["state"] in ("check", "alarm"))
    act = np.array([bool(r.get("active_issues")) for r in rows]) & pres
    muted = np.zeros(len(rows), bool)
    quiet = np.zeros(len(rows), bool)
    ft, st = np.array(fall_t), np.array(spoken_t)
    for i in np.where(act)[0]:
        if ft.size and np.any((w[i] - ft >= 0) & (w[i] - ft < 42)):  # 12 s check + 30 s mute
            muted[i] = True
        elif st.size and np.any((w[i] - st >= 0) & (w[i] - st < 25)):
            quiet[i] = True
    in_auto = np.zeros(len(rows), bool)
    for m, a, b in segs:
        if m == "autonomous":
            in_auto |= (w >= a) & (w < b)
    coach = {
        "tips": sum(1 for e in ev if e.get("kind") in ("issue", "praise", "break", "coach")),
        "active_issue_s": round(float((dt * act).sum()), 1),
        "active_issue_s_autonomous": round(float((dt * (act & in_auto)).sum()), 1),
        "muted_after_fall_s": round(float((dt * (act & muted)).sum()), 1),
        "quiet_after_speech_s": round(float((dt * (act & quiet)).sum()), 1),
        "follow": Counter(r.get("follow_action") for r in rows).most_common(3),
    }

    sg = None
    for name in ("scene_graph_live.json", "scene_graph.json"):
        p = sd / "scene" / name
        if p.exists():
            g = json.loads(p.read_text())
            votes = sum(1 for n in g.get("nodes", []) if n.get("votes"))
            sg = {
                "file": name,
                "objects": g.get("summary"),
                "voted_objects": votes,
                "relations": len(g.get("edges", [])),
            }
            break

    return {
        "session": sd.name,
        "duration_min": round((t1 - t0) / 60, 2),
        "in_view_min": round(float((dt * pres).sum()) / 60, 2),
        "in_view_runs": {
            "n": int(len(runs)),
            "median_s": round(float(np.median(runs)), 1),
            "max_s": round(float(runs.max()), 1),
            "over_20s": int((runs >= 20).sum()),
        },
        "mode_min": {k: round(v, 2) for k, v in mode_min.items()},
        "mode_in_view_min": {k: round(v, 2) for k, v in mode_view.items()},
        "mode_transitions": len(modes),
        "survey_interruptions": sum(
            1 for e in modes if e.get("from") == "survey" and e.get("event") != "new_session"
        ),
        "survey": survey,
        "posture": posture,
        "falls": {
            "impacts": len(impacts),
            "checks": len(checks),
            "alarms": sum(1 for e in falls if e["state"] == "alarm"),
            "impacts_by_mode": dict(Counter(i["mode"] for i in impacts)),
            "impacts_cam_known": sum(1 for i in impacts if i["cam_dps"] is not None),
            "impacts_ego_gated": sum(1 for i in impacts if i["ego_gated"]),
            "ended": dict(ended),
            "checks_with_scene_context": int(where["with_scene_context"]),
            "checks_hidden_behind": int(where["hidden_behind"]),
            "check_objects": dict(labels),
            "list": impacts,
        },
        "expert": expert,
        "coach": coach,
        "scene_graph": sg,
    }


def figure(results: list[dict], out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.5})
    MC = {
        "survey": "#e8743b",
        "fall_response": "#19a979",
        "autonomous": "#2e7bd6",
        "teleop": "#13385f",
        "safe_stop": "#999999",
    }
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(3.45, 1.75), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55}
    )
    names = [r["session"][4:8] + "-" + r["session"][9:13] for r in results]
    names = [f"S{i + 1}" for i in range(len(results))]
    left = np.zeros(len(results))
    for m in ("survey", "fall_response", "autonomous", "teleop"):
        v = np.array([r["mode_min"].get(m, 0.0) for r in results])
        a.barh(
            names,
            v,
            left=left,
            color=MC[m],
            height=0.62,
            label=m.replace("_", " "),
            edgecolor="white",
            lw=0.4,
        )
        left += v
    a.invert_yaxis()
    a.set_xlabel("minutes")
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        ncol=2,
        frameon=False,
        fontsize=6,
        handlelength=0.9,
        columnspacing=0.7,
    )
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.text(-0.32, 1.32, "(a)", transform=a.transAxes, fontsize=7)
    # (b) camera rotation at each fall impact, by mode
    ys = {"survey": 0, "teleop": 1, "autonomous": 2, "fall_response": 3}
    rng = np.random.default_rng(0)
    for r in results:
        for i in r["falls"]["list"]:
            if i["cam_dps"] is None:
                continue
            y = ys.get(i["mode"], 3) + rng.uniform(-0.18, 0.18)
            b.plot(
                max(i["cam_dps"], 0.5), y, "o", ms=2.6, mfc=MC.get(i["mode"], "#999"), mec="white", mew=0.3
            )
    b.axvline(8.0, color="#555", lw=0.6, ls=(0, (3, 2)))
    b.text(9.0, -0.45, "gate 8°/s", fontsize=5.8, color="#555", va="center")
    b.set_xscale("log")
    b.set_yticks([0, 1, 2])
    b.set_yticklabels(["survey", "teleop", "auton."])
    b.set_ylim(2.5, -0.7)
    b.set_xlabel("camera rotation (°/s)")
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.text(-0.45, 1.32, "(b)", transform=b.transAxes, fontsize=7)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--out", default="analysis.json")
    ap.add_argument("--fig")
    ap.add_argument("--ego-dps", type=float, default=8.0)
    a = ap.parse_args()
    res = [analyze(Path(s), a.ego_dps) for s in a.sessions]
    tot = {
        "sessions": len(res),
        "minutes": round(sum(r["duration_min"] for r in res), 1),
        "in_view_min": round(sum(r["in_view_min"] for r in res), 2),
        "impacts": sum(r["falls"]["impacts"] for r in res),
        "checks": sum(r["falls"]["checks"] for r in res),
        "alarms": sum(r["falls"]["alarms"] for r in res),
        "impacts_in_survey": sum(r["falls"]["impacts_by_mode"].get("survey", 0) for r in res),
        "impacts_cam_known": sum(r["falls"]["impacts_cam_known"] for r in res),
        "impacts_ego_gated": sum(r["falls"]["impacts_ego_gated"] for r in res),
        "checks_with_scene_context": sum(r["falls"]["checks_with_scene_context"] for r in res),
        "checks_hidden_behind": sum(r["falls"]["checks_hidden_behind"] for r in res),
        "survey_interruptions": sum(r["survey_interruptions"] for r in res),
        "expert_utterances": sum(len(r["expert"]) for r in res),
        "tips": sum(r["coach"]["tips"] for r in res),
        "active_issue_s": round(sum(r["coach"]["active_issue_s"] for r in res), 1),
        "muted_after_fall_s": round(sum(r["coach"]["muted_after_fall_s"] for r in res), 1),
        "quiet_after_speech_s": round(sum(r["coach"]["quiet_after_speech_s"] for r in res), 1),
        "mode_min": {
            m: round(sum(r["mode_min"].get(m, 0) for r in res), 2)
            for m in ("survey", "fall_response", "autonomous", "teleop")
        },
    }
    Path(a.out).write_text(json.dumps({"total": tot, "sessions": res}, indent=1, default=str))
    print(json.dumps(tot, indent=1))
    if a.fig:
        figure(res, a.fig)
        print("figure:", a.fig)


if __name__ == "__main__":
    main()
