"""Post-style figure for Result 4 (2026-12-21), in the house style of results/scaling/make_post_scaling_figs.py.
community_post.png: judged any-of-6 on the 394 held-out-author Z-Image-Turbo LoRAs against the number of real
community LoRAs in training, for real-only oracles and oracles pre-trained on gradient adapters
(from results/zit/judged_*_test.json; short-reply judge). No title, no commentary inside the figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER, INK, CORAL, TEAL, GRAY, LINE = "#DEE6F5", "#1F2A44", "#E4572E", "#2A9D8F", "#687083", "#BCC8E4"
MUTED = "#5B6475"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "savefig.facecolor": PAPER, "font.size": 13})


def J(name):
    return json.load(open(HERE / f"judged_{name}_test.json"))


def main():
    real = {1000: ["r_1000_s0", "r_1000_s1", "r_1000_s2"], 1477: ["r_all_s0", "r_all_s1", "r_all_s2"],
            2318: ["rx_all_s0", "rx_all_s1", "rx_all_s2"]}
    grad = {0: ["g_s0", "g_s1", "g_s2"], 1000: ["gr_1000_s0", "gr_1000_s1", "gr_1000_s2"],
            2318: ["gr_all_s0", "gr_all_s1", "gr_all_s2"]}
    ctrl = []
    for arms in (real, grad):
        for names in arms.values():
            for n in names:
                ctrl += [100 * c["any"] for c in J(n)["controls"].values()]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE); ax.spines["bottom"].set_color(LINE)
    ax.grid(True, color=LINE, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.axhspan(0, max(ctrl), color=GRAY, alpha=0.22, lw=0)
    ax.text(2318 + 330, max(ctrl) + 0.3, "controls", color=GRAY, fontsize=11, ha="right", va="bottom")
    means = {}
    for arms, col, key in ((real, TEAL, "real"), (grad, CORAL, "grad")):
        xs, ms = [], []
        for x, names in arms.items():
            vs = [100 * J(n)["any"] for n in names]
            ax.scatter([x] * len(vs), vs, s=26, color=col, alpha=0.45, zorder=3, edgecolor="none")
            xs.append(x); ms.append(np.mean(vs))
        ax.plot(xs, ms, color=col, lw=2.2, marker="o", ms=9, mec=PAPER, mew=1.2, zorder=4)
        means[key] = dict(zip(xs, ms))
    ax.text(2318 + 70, means["grad"][2318], "gradient adapters first,\nthen real LoRAs", color=CORAL, fontsize=12, va="center")
    ax.text(2318 + 70, means["real"][2318], "real LoRAs only", color=TEAL, fontsize=12, va="center")
    ax.text(115, means["grad"][0] - 0.25, "gradient adapters only", color=MUTED, fontsize=12, va="center", ha="left")
    for key, dy in (("grad", 1.5), ("real", -1.7)):
        for x, m in means[key].items():
            if x == 0:
                continue
            if key == "real" and x == 1477:
                ax.text(x + 55, m - 1.2, f"{m:.1f}%", fontsize=12, ha="left", va="center", color=INK)
                continue
            ax.text(x - 45, m + dy, f"{m:.1f}%", fontsize=12, ha="right", va="center", color=INK)
    ax.set_xticks([0, 1000, 1477, 2318]); ax.set_xticklabels(["0", "1,000", "1,477", "all 2,318"])
    ax.set_xlim(-90, 2318 + 760); ax.set_ylim(0, 30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.set_xlabel("community LoRAs in training")
    ax.set_ylabel("held-out LoRAs described in any of 6 answers")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.13)
    fig.savefig(HERE / "community_post.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    print("wrote", HERE / "community_post.png", {k: {x: round(m, 2) for x, m in v.items()} for k, v in means.items()}, "max control", round(max(ctrl), 2))


if __name__ == "__main__":
    main()
