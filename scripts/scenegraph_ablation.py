"""Scene-graph ablation in simulation: lying down to rest on a sofa/bed, and falling to the floor beside it, with
and without the support relation of the scene graph (paper, Table I).

    uv run --with scipy python scripts/scenegraph_ablation.py [out.json]
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "src")]

import statistical_validation as S  # noqa: E402

from stretch_posture_coach.config import load_config  # noqa: E402


def ramp(a: dict, b: dict, secs: float) -> list[dict]:
    n = int(secs / S.DT)
    return [
        {k: (a[k] + (i / n) * (b[k] - a[k]) if isinstance(a[k], float) else b[k]) for k in a}
        for i in range(1, n + 1)
    ]


def rest(rng, support):
    """Stand, sit on the sofa/bed, lie down slowly on it and stay 45 s."""
    st = {"inclination": 5.0, "hip_height": 0.95, "hip_y": 0.55, "torso_len": 0.2, "present": True}
    fr = [dict(st) for _ in range(int(rng.uniform(2, 4) / S.DT))]
    sit = {**st, "inclination": 10.0, "hip_height": rng.uniform(0.40, 0.48), "hip_y": 0.68}
    fr += ramp(st, sit, rng.uniform(1.5, 2.5))
    fr += [dict(sit) for _ in range(int(rng.uniform(2, 5) / S.DT))]
    lie = {**sit, "inclination": rng.uniform(70, 90), "hip_height": rng.uniform(0.30, 0.44), "hip_y": 0.72}
    fr += ramp(sit, lie, rng.uniform(2, 4))
    fr += [dict(lie) for _ in range(int(45 / S.DT))]
    out = []
    for f in fr:
        g = dict(f, support=support)
        if rng.random() < 0.05:
            g["present"] = False
        if g["present"]:
            g["inclination"] += rng.normal(0, 3)
            g["hip_y"] += rng.normal(0, 0.008)
            g["hip_height"] += rng.normal(0, 0.03)
        out.append(g)
    return out


def floor_fall(rng, support):
    fr = S._scenario("fall", rng)
    for f in fr:
        f["support"] = support
    return fr


def main(out: str = "sg_ablation.json") -> None:
    cfg = load_config()["fall"]
    res = {}
    for name, gen, sup in (
        ("rest_on_sofa_or_bed", rest, "sofa"),
        ("fall_to_floor_by_sofa", floor_fall, "floor"),
    ):
        on = off = 0
        n = 200
        for i in range(n):
            seed = 9000 + i
            on += S._run_fall(gen(np.random.default_rng(seed), sup), True, cfg)["check"]
            off += S._run_fall(gen(np.random.default_rng(seed), None), True, cfg)["check"]
        res[name] = {
            "n": n,
            "checks_with_graph": on,
            "checks_without_graph": off,
            "ci_with": S.wilson(on, n),
            "ci_without": S.wilson(off, n),
        }
    print(json.dumps(res, indent=1))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
