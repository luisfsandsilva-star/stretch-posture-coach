"""Figure for the statistical validation (paper Fig. "stats"), from statistical_validation.py's JSON.

uv run python scripts/plot_statistics.py stats.json stats.pdf
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

INK, MUTE, GRID = "#0b0b0b", "#52514e", "#e2e1dc"
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"  # reference categorical slots 1, 2, 3, 7

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 6.5,
        "axes.titlesize": 6.8,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.5,
        "axes.edgecolor": MUTE,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.labelcolor": INK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
    }
)


def poisson_ci(k, t):
    lo = stats.chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    hi = stats.chi2.ppf(0.975, 2 * k + 2) / 2
    return lo / t, hi / t


def style(a):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color=GRID, lw=0.4, zorder=0)
    a.set_axisbelow(True)


def main(src: str, dst: str) -> None:
    d = json.load(open(src))
    fig, ax = plt.subplots(2, 2, figsize=(3.5, 2.55))
    (a, b), (c, e) = ax

    # (a) SLAM vs odometry, paired per run
    r = d["slam"]["raw"]
    o = np.array([x["o_t"] for x in r]) * 100
    s = np.array([x["e_t"] for x in r]) * 100
    jit = np.random.default_rng(0).uniform(-0.12, 0.12, len(r))
    for i in range(len(r)):
        a.plot([0 + jit[i], 1 + jit[i]], [o[i], s[i]], color=GRID, lw=0.4, zorder=1)
    a.scatter(0 + jit, o, s=5, color=C2, lw=0, zorder=2)
    a.scatter(1 + jit, s, s=5, color=C1, lw=0, zorder=2)
    a.set_yscale("log")
    a.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    a.minorticks_off()
    a.set_xticks([0, 1], ["odometry", "scan\nmatching"])
    a.set_xlim(-0.5, 1.5)
    a.set_ylabel("final position error (cm)")
    a.set_title(f"(a) Localization ({len(r)} runs)", loc="left")
    a.text(
        0.5,
        0.55,
        f"median\n{np.median(o):.0f} → {np.median(s):.1f} cm",
        transform=a.transAxes,
        ha="center",
        color=INK,
    )
    style(a)

    # (b) CBF: ECDF of the closest approach relative to the safety margin
    v = np.sort([100 * (x["min_clear"] - x["margin"]) for x in d["cbf"]["raw_velocity"]])
    st = np.sort([100 * x["worst_slack"] for x in d["cbf"]["raw_steps"]])
    for arr, col, lab in ((v, C1, "velocity"), (st, C3, "steps")):
        b.step(
            arr,
            np.arange(1, len(arr) + 1) / len(arr),
            where="post",
            color=col,
            lw=1.0,
            label=f"{lab} ({len(arr)})",
        )
    b.axvline(0, color=MUTE, lw=0.5, ls="--")
    b.text(0.25, 0.97, "margin", color=MUTE, va="top", ha="left")
    b.set_xlim(-4, 8)
    b.set_xlabel("closest approach − margin (cm)")
    b.set_ylabel("fraction of runs")
    b.set_title("(b) Barrier filter (CBF)", loc="left")
    b.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.02, 0.12), handlelength=1.2)
    style(b)

    # (c) fall detector: false checks in non-fall scenarios, by detector version (Wilson 95% CI)
    f = d["fall"]
    sens = f["all_falls"]["on"]
    vers = [("none", "deployed"), ("off", "+debounce"), ("legacy", "+ego gate"), ("on", "both")]
    for gi, (grp, col, lab) in enumerate(
        (("all_adl", C2, "daily activities"), ("all_ego", C4, "camera motion"))
    ):
        for vi, (k, _) in enumerate(vers):
            x = f[grp][k]
            y = vi + (gi - 0.5) * 0.28
            lo, hi = x["ci95"]
            c.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.0)
            c.scatter([100 * x["rate"]], [y], s=8, color=col, lw=0, zorder=3, label=lab if vi == 0 else None)
    c.set_yticks(range(len(vers)), [v_[1] for v_ in vers])
    c.invert_yaxis()
    c.set_xlabel(f"% of scenarios (falls caught: {100 * sens['rate']:.0f}%)")
    c.set_title("(c) False fall checks", loc="left")
    c.legend(frameon=False, loc="lower right", handletextpad=0.2)
    c.spines[["top", "right"]].set_visible(False)
    c.grid(axis="x", color=GRID, lw=0.4)
    c.set_axisbelow(True)

    # (e) field sessions: impact rate with the camera still vs turning (exact Poisson 95% CI)
    rr = d["field"]["impact_rate"]
    for i, (k, t, col, _lab) in enumerate(
        (
            (rr["imp_still"], rr["exp_still_min"], C1, "still"),
            (rr["imp_moving"], rr["exp_moving_min"], C2, "turning > 8°/s"),
        )
    ):
        lo, hi = poisson_ci(k, t)
        e.bar(i, k / t, width=0.5, color=col, zorder=2)
        e.plot([i, i], [lo, hi], color=INK, lw=0.7, zorder=3)
        e.text(i, hi + 0.12, f"{k}/{t:.0f} min", ha="center", va="bottom", color=INK)
    for s_ in d["field"]["sessions"]:
        for i, (k, t) in enumerate(
            ((s_["imp_still"], s_["exp_still_min"]), (s_["imp_moving"], s_["exp_moving_min"]))
        ):
            if t > 1.0:
                e.scatter(i + 0.38, k / t, s=4, color=MUTE, lw=0, zorder=3)
    e.set_xticks([0, 1], ["still", "turning"])
    e.set_xlim(-0.5, 1.6)
    e.set_ylim(0, 6.2)
    e.set_ylabel("impacts / min")
    e.set_title("(d) Field impacts vs camera", loc="left")
    style(e)

    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6)
    fig.savefig(dst, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
