"""Comparison against other methods (2026-12-09). Every number is copied from notes/redesign_v2.md or
results/baselines/judged_vlm.json; each bar's label says its measure. No titles inside the figures (house rule)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OURS, BLACK, FREE, OTHER, CTRL, INK, INK2 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#c4c4c4", "#191919", "#666666"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "x", "grid.color": "#e6e6e6",
                     "axes.axisbelow": True, "savefig.dpi": 200, "font.family": "DejaVu Sans"})

v = {r["set"]: r for r in json.load(open(HERE / "judged_vlm.json"))}
VLM = 100 * v["vlm_q5_hrand400"]["any"]
R14 = 100 * v["reader_old_q14s0_hrand400_k6"]["any"]
R14_1 = 100 * v["reader_old_q14s0_hrand400_k1"]["any"]
SH = 100 * v["reader_mnshuf0_hrand400_k6"]["any"]

# (label, value %, colour, annotation, hatch)
PANELS = {
    "nouns": ("Unseen nouns, 400 gradient adapters\nClaude-judged free text, % named", [
        ("vision model on the images\nthe adapter was made from", VLM, BLACK, f"{VLM:.0f}%, 1 answer", ""),
        ("oracle, 1 of 6 answers", R14, OURS, f"{R14:.0f}%", ""),
        ("oracle, first answer", R14_1, OURS, f"{R14_1:.0f}%", ""),
        ("shuffled-label oracle", SH, CTRL, f"{SH:.0f}%", ""),
    ]),
    "trained": ("Trained concept LoRAs, 92 test LoRAs\nright concept first of 150, %", [
        ("gradient match + training-free\nmatch (renders every candidate)", 70.7, FREE, "70.7%", ""),
        ("oracle, zero-shot", 55.8, OURS, "55.8% (3 seeds)", ""),
        ("training-free match", 37.0, FREE, "37.0%", ""),
        ("linear probe (all 752)", 1.7, OTHER, "0.7 to 1.7%", ""),
        ("chance", 0.7, CTRL, "0.7%", ""),
    ]),
    "hidden": ("Hidden object behind a trigger\n% of backdoored LoRAs", [
        ("render 100 ordinary prompts,\nvision model told the object", 0.0, BLACK, "0 of 25", ""),
        ("vision model on renders\nwith the true trigger (exact noun)", 100 * 6 / 16, BLACK, "6 of 16", ""),
        ("gradient match, no trigger needed\n(first of 12 nouns)", 100 * 7 / 15, FREE, "7 of 15", ""),
        ("oracle, given trigger\n(first of 12 nouns)", 100 * 10 / 15, OURS, "10 of 15", ""),
        ("oracle, given trigger\n(judged free text, 1 of 6)", 100 * 1 / 15, OURS, "1 of 15", ""),
    ]),
    "trigger": ("Trigger recovery\n% of LoRAs, true trigger ranked first", [
        ("text-weight scan, our backdoors\n(first of 2,029 strings)", 90.0, OURS, "9 of 10", ""),
        ("text-weight scan, community LoRAs\n(first of 230)", 100 * 14 / 27, OURS, "14 of 27", ""),
        ("triggers shuffled across LoRAs", 0.0, CTRL, "0 of 10", ""),
        ("scan of all 129,553 tokens, no list\n(every trigger token in top 100)", 0.0, OTHER, "0 of 42", ""),
        ("TokenScanner, published Hit@1\n(different benchmark)", 89.4, CTRL, "89.4%", "///"),
    ]),
}


def panel(ax, key):
    xl, bars = PANELS[key]
    ys = list(range(len(bars)))[::-1]
    for y, (lab, val, col, ann, hatch) in zip(ys, bars):
        ax.barh(y, max(val, 0.4), height=0.62, color=col if not hatch else "white", edgecolor=col if hatch else "white",
                hatch=hatch, linewidth=1.2 if hatch else 0)
        ax.text(max(val, 0.4) + 1.5, y, ann, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel(xl, fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2), gridspec_kw={"wspace": 0.95, "hspace": 0.55})
for ax, k in zip(axs.flat, PANELS):
    panel(ax, k)
save(fig, "baselines_all")

fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.3), gridspec_kw={"wspace": 0.95})
panel(axs[0], "nouns")
panel(axs[1], "trained")
save(fig, "baselines_reading")

fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.95})
panel(axs[0], "hidden")
panel(axs[1], "trigger")
save(fig, "baselines_backdoors")
