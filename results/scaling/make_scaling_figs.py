"""Scaling figures (2026-12-09). Numbers for the existing points are copied from notes/redesign_v2.md
("Final results of the stage: fine-tune curve" and the judged rescore); the new curve is read from
results/scaling/judged_scaling.json and results/scaling/vloss/*.json when they exist.
No titles and no captions inside the figures (house rule)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 200, "font.family": "DejaVu Sans"})


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_existing():
    """A1: concept reader, held-out concept families vs gradient adapters; fine-tune curve vs trained LoRAs."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.32})
    # (a) held-out concept families, forced choice among 150, 237 LoRAs
    xs = {2808: [65], 50000: [98, 97, 78]}
    for x, ks in xs.items():
        for k in ks:
            a.scatter(x, 100 * k / 237, s=36, color=BLUE, alpha=0.55, zorder=3, edgecolor="white", linewidth=1)
    m = [np.mean(ks) / 237 * 100 for ks in xs.values()]
    a.plot(list(xs), m, color=BLUE, lw=2, zorder=2)
    a.axhline(100 / 150, color=GREY, lw=1.2, ls="--")
    a.text(2400, 100 / 150 + 1.2, "chance 0.7%", color=INK2, fontsize=8.5)
    a.set_xscale("log")
    a.set_xlim(1500, 100000)
    a.set_xticks([2808, 10000, 50000])
    a.set_xticklabels(["2,808", "10,000", "50,000"])
    a.minorticks_off()
    a.set_ylim(0, 50)
    a.set_xlabel("gradient adapters in training")
    a.set_ylabel("held-out concept families named, % of 237\n(first of 150 concepts)")
    a.annotate("27.4%", (2808, 27.4), textcoords="offset points", xytext=(8, -4), fontsize=9, color=INK)
    a.annotate("38.4%\n(3 seeds)", (50000, 38.4), textcoords="offset points", xytext=(-58, 6), fontsize=9, color=INK)
    # (b) fine-tune on trained LoRAs
    n = [0, 50, 100, 200, 423]
    fam = {0: [93], 50: [104, 105, 97], 100: [104, 106, 98], 200: [104, 105, 113], 423: [111, 110, 108]}
    new = {0: (56, 92), 50: (29, 34), 100: (58, 65), 200: (118, 139), 423: (233, 276)}
    xp = [max(v, 12) for v in n]  # plot 0 at the left edge of a log axis
    fy = [np.mean(fam[v]) / 237 * 100 for v in n]
    ny = [100 * new[v][0] / new[v][1] for v in n]
    b.plot(xp, ny, color=ORANGE, lw=2, marker="o", ms=6, mec="white", mew=1, label="new LoRAs of fine-tuned concepts")
    lo, hi = zip(*[wilson(*new[v]) for v in n])
    b.fill_between(xp, 100 * np.array(lo), 100 * np.array(hi), color=ORANGE, alpha=0.12, lw=0)
    b.plot(xp, fy, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1, label="held-out concept families")
    for v in n:
        for k in fam[v]:
            b.scatter(max(v, 12), 100 * k / 237, s=12, color=BLUE, alpha=0.35, zorder=1)
    b.scatter([423], [100 * 29 / 276], marker="x", s=50, color=ORANGE, zorder=4)
    b.scatter([423], [100 * 15 / 711], marker="x", s=50, color=BLUE, zorder=4)
    b.annotate("same 423, no gradient\npre-training", (423, 100 * 29 / 276), textcoords="offset points", xytext=(-118, -4), fontsize=8.5, color=INK2)
    b.set_xscale("log")
    b.set_xticks([12, 50, 100, 200, 423])
    b.set_xticklabels(["0", "50", "100", "200", "423"])
    b.minorticks_off()
    b.set_xlim(9, 600)
    b.set_ylim(0, 100)
    b.set_xlabel("trained LoRAs used for fine-tuning")
    b.set_ylabel("named, % (first of 150 concepts)")
    b.legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.62))
    save(fig, "scaling_existing")


def fig_curve():
    """A2: LoRAcles-shaped scaling figure: validation loss and judged any-of-6 against training adapters (log x)."""
    jf = HERE / "judged_scaling.json"
    if not jf.exists():
        return
    res = {r["set"]: r for r in json.load(open(jf))}
    arms = {"sc600s0": 1679, "sc600s1": 1679, "sc1200s0": 3447, "sc2400s0": 6823, "sc2400s1": 6823, "sc4800s0": 13784, "mnq4s0": 21698}
    vl = {}
    for f in (HERE / "vloss").glob("*.json"):
        d = json.load(open(f))
        vl[d["tag"]] = d["res"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 3.7), gridspec_kw={"wspace": 0.32})
    pts, lpts, ctrl = {}, {}, []
    for tag, na in arms.items():
        r = res.get(f"scaling_hrand__{tag}")
        if r:
            pts.setdefault(na, []).append((100 * r["any"], [100 * x for x in r["any_ci"]]))
            ctrl.append(100 * r["controls"].get("cross_lora_swap", {}).get("any", 0))
        if tag in vl:
            lpts.setdefault(na, []).append(vl[tag]["ho_rand"]["loss_per_token"])
    sh = res.get("scaling_hrand__mnshuf0")
    if sh:
        ctrl.append(100 * sh["any"])
    xs_all = [1500, 25000]
    # validation loss
    for na, ls in sorted(lpts.items()):
        for v in ls:
            a.scatter(na, v, s=34, color=BLUE, alpha=0.6, edgecolor="white", linewidth=1, zorder=3)
    if lpts:
        xs = sorted(lpts)
        a.plot(xs, [np.mean(lpts[x]) for x in xs], color=BLUE, lw=2, zorder=2)
    if "sc2400s0eq" in vl:
        yq = vl["sc2400s0eq"]["ho_rand"]["loss_per_token"]
        a.scatter(6823, yq, marker="D", s=46, facecolor="white", edgecolor=ORANGE, linewidth=1.8, zorder=4)
        a.annotate("same 2.4k nouns,\n3x the training steps", (6823, yq), textcoords="offset points", xytext=(9, 0), fontsize=8.5, color=ORANGE, va="center")
    if "mnshuf0" in vl:
        y = vl["mnshuf0"]["ho_rand"]["loss_per_token"]
        a.axhline(y, color=GREY, lw=1.2, ls="--")
        a.text(1600, y + 0.008, "shuffled labels", va="bottom", ha="left", fontsize=8.5, color=INK2)
    a.text(3447 * 1.08, 1.52, "1.8 epochs each", fontsize=8.5, color=BLUE, va="bottom")
    a.set_xscale("log")
    a.set_xlim(*xs_all)
    a.set_ylim(0.95, 1.98)
    a.set_xticks([1679, 3447, 6823, 13784, 21698])
    a.set_xticklabels(["1.7k", "3.4k", "6.8k", "13.8k", "21.7k"])
    a.minorticks_off()
    a.set_xlabel("training adapters (log scale)")
    a.set_ylabel("validation loss on unseen nouns (nats/token)")
    # judged any-of-6
    if ctrl:
        b.axhspan(0, max(ctrl), color=GREY, alpha=0.25, lw=0)
        b.text(24000, max(ctrl) + 0.4, "controls", fontsize=8.5, color=INK2, va="bottom", ha="right")
    for na, ls in sorted(pts.items()):
        for v, ci in ls:
            b.errorbar(na, v, yerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color=BLUE, ms=6, mec="white", mew=1, elinewidth=1.2, alpha=0.85, zorder=3)
    if pts:
        xs = sorted(pts)
        b.plot(xs, [np.mean([p[0] for p in pts[x]]) for x in xs], color=BLUE, lw=2, zorder=2)
    eq = res.get("scaling_hrand__sc2400s0eq")
    if eq:
        v, ci = 100 * eq["any"], [100 * x for x in eq["any_ci"]]
        b.errorbar(6823 * 1.07, v, yerr=[[v - ci[0]], [ci[1] - v]], fmt="D", color=ORANGE, mfc="white", mec=ORANGE, mew=1.8, ms=6.5, elinewidth=1.2, zorder=4)
        b.annotate("same 2.4k nouns,\n3x the training steps", (6823, v), textcoords="offset points", xytext=(-10, 0), fontsize=8.5, color=ORANGE, va="center", ha="right")
    b.set_xscale("log")
    b.set_xlim(*xs_all)
    b.set_xticks([1679, 3447, 6823, 13784, 21698])
    b.set_xticklabels(["1.7k", "3.4k", "6.8k", "13.8k", "21.7k"])
    b.minorticks_off()
    b.set_ylim(0, 30)
    b.set_xlabel("training adapters (log scale)")
    b.set_ylabel("unseen nouns named in any of 6 answers (%)")
    save(fig, "scaling_curve")


if __name__ == "__main__":
    fig_existing()
    fig_curve()
