"""Post-style figures for Result 3 (2026-12-09), in the house style of results/figs_v2.
scaling_post.png: judged any-of-6 on 480 unseen-noun adapters against training nouns (from judged_scaling.json).
finetune_post.png: judged free text (one greedy answer) on new LoRAs of fine-tuned concepts and on held-out
concept families, against trained LoRAs used for fine-tuning (from results/judge/summary.json, rescored after the fact).
No titles, no commentary inside the figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER, INK, CORAL, TEAL, GRAY, LINE = "#DEE6F5", "#1F2A44", "#E4572E", "#2A9D8F", "#687083", "#BCC8E4"
TEAL_L, SAND, MUTED = "#8AC5BB", "#C9B79C", "#5B6475"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "savefig.facecolor": PAPER, "font.size": 13})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE); ax.spines["bottom"].set_color(LINE)
    ax.grid(True, color=LINE, lw=1); ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("wrote", HERE / f"{name}.png")


def scaling():
    res = {r["set"]: r for r in json.load(open(HERE / "judged_scaling.json"))}
    arms = {600: ["sc600s0", "sc600s1"], 1200: ["sc1200s0"], 2400: ["sc2400s0", "sc2400s1"], 4800: ["sc4800s0"], 7597: ["mnq4s0"]}
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    style(ax)
    ctrl = [100 * res[f"scaling_hrand__{t}"]["controls"]["cross_lora_swap"]["any"] for ts in arms.values() for t in ts]
    ctrl.append(100 * res["scaling_hrand__mnshuf0"]["any"])
    ax.axhspan(0, max(ctrl), color=GRAY, alpha=0.22, lw=0)
    ax.text(7597 * 1.1, max(ctrl) + 0.35, "controls", color=GRAY, fontsize=11, ha="right", va="bottom")
    means = []
    for n, ts in arms.items():
        vs = []
        for t in ts:
            r = res[f"scaling_hrand__{t}"]; v = 100 * r["any"]; lo, hi = (100 * x for x in r["any_ci"])
            ax.plot([n, n], [lo, hi], color=TEAL_L, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter(n, v, s=40 if len(ts) > 1 else 90, color=TEAL, zorder=3, edgecolor=PAPER, linewidth=1.2)
            vs.append(v)
        means.append(np.mean(vs))
    ax.plot(list(arms), means, color=TEAL, lw=2.2, zorder=2)
    eq = res["scaling_hrand__sc2400s0eq"]; v = 100 * eq["any"]; lo, hi = (100 * x for x in eq["any_ci"])
    xe = 2400 * 1.09
    ax.plot([xe, xe], [lo, hi], color=SAND, lw=2, zorder=2)
    ax.scatter(xe, v, marker="D", s=70, color=SAND, zorder=4, edgecolor=PAPER, linewidth=1.2)
    ax.text(xe / 1.12, v + 0.2, "2,400 nouns,\n3x the training steps", fontsize=12, color=MUTED, ha="right", va="center")
    for n, m in zip(arms, means):
        lab = f"{m:.1f}%"
        ax.text(n * 1.07 if n != 7597 else n / 1.07, m + (0.9 if n in (600, 1200) else -0.2), lab, fontsize=12,
                ha="left" if n != 7597 else "right", va="bottom" if n in (600, 1200) else "center", color=INK)
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks(list(arms)); ax.set_xticklabels(["600", "1,200", "2,400", "4,800", "all 7,600"])
    ax.set_xlim(480, 9500); ax.set_ylim(0, 30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.set_xlabel("nouns in training (log scale)")
    ax.set_ylabel("unseen nouns named in any of 6 answers")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.13)
    save(fig, "scaling_post")


def finetune():
    S = {r["set"]: r for r in json.load(open(ROOT / "results/judge/summary.json"))["rows"]} if isinstance(json.load(open(ROOT / "results/judge/summary.json")), dict) and "rows" in json.load(open(ROOT / "results/judge/summary.json")) else None
    if S is None:
        d = json.load(open(ROOT / "results/judge/summary.json"))
        S = {r["set"]: r for r in d} if isinstance(d, list) else d
    g = lambda k: 100 * S[k]["any"]
    xs = [0, 50, 100, 200, 423]
    # x = 0 is seed 1, the checkpoint every fine-tune starts from
    new = {0: [g("s1_test_92__seed1_final")], 50: [g("s1tune_same_concept_heldout__tune_n50_s0")],
           100: [g("s1tune_same_concept_heldout__tune_n100_s0")],
           200: [g(f"s1tune_same_concept_heldout__tune_n200_s{s}") for s in range(3)],
           423: [g(f"s1tune_same_concept_heldout__tune_n423_s{s}") for s in range(3)]}
    fam = {0: [g("s1_family_237__seed1_final")], 50: [g("s1tune_family_237__tune_n50_s0")],
           100: [g("s1tune_family_237__tune_n100_s0")],
           200: [g(f"s1tune_family_237__tune_n200_s{s}") for s in range(3)],
           423: [g(f"s1tune_family_237__tune_n423_s{s}") for s in range(3)]}
    pos = {x: i for i, x in enumerate(xs)}
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    style(ax)
    for d, col in ((new, CORAL), (fam, TEAL)):
        for x, vs in d.items():
            if len(vs) > 1:
                ax.scatter([pos[x]] * len(vs), vs, s=26, color=col, alpha=0.45, zorder=3, edgecolor="none")
        ax.plot(range(len(xs)), [np.mean(d[x]) for x in xs], color=col, lw=2.2, marker="o", ms=9, mec=PAPER, mew=1.2, zorder=4)
    sc = g("s1tune_same_concept_heldout__tune_scratch_s0")
    ax.scatter(pos[423], sc, marker="D", s=70, color=SAND, zorder=4, edgecolor=PAPER, linewidth=1.2)
    ax.text(pos[423] - 0.12, sc, "same 423, no gradient\npre-training", fontsize=12, color=MUTED, ha="right", va="center")
    ax.text(pos[423] + 0.12, np.mean(new[423]), "new LoRAs of the\nfine-tuned concepts", color=CORAL, fontsize=12, va="center")
    ax.text(pos[423] + 0.12, np.mean(fam[423]) + 7, "concept families\nnever fine-tuned on", color=TEAL, fontsize=12, va="center")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(["0 (before\nfine-tuning)"] + [f"{x}" for x in xs[1:]])
    ax.set_xlim(-0.3, len(xs) - 1 + 1.25); ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.set_xlabel("trained LoRAs the oracle is fine-tuned on")
    ax.set_ylabel("right label in free text (one answer)")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.16)
    save(fig, "finetune_post")


if __name__ == "__main__":
    scaling()
    finetune()
