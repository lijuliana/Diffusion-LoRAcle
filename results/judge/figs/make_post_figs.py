"""Headline figures for the LessWrong post (2026-12-09): each shows one claim against its comparison.
Run: .venv/bin/python results/judge/figs/make_post_figs.py
Numbers: results/judge/summary.json and noun_hrand.jsonl (judged free text), notes/redesign_v2.md (others).
House rules: no titles or commentary inside the figure, plain labels."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
J = HERE.parent
PAPER, INK, CORAL, TEAL, GRAY, LINE = "#DEE6F5", "#1F2A44", "#E4572E", "#2A9D8F", "#687083", "#BCC8E4"
TEAL_L = "#8AC5BB"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "savefig.facecolor": PAPER, "font.size": 13})


def style(ax, ymax, ylabel):
    ax.set_ylim(0, ymax)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.yaxis.grid(True, color=LINE, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", length=0)
    ax.set_ylabel(ylabel, fontsize=13)


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("wrote", HERE / f"{name}.png")


def best_reader():
    """Pick the new 14B if judged, else the old 14B seed 0."""
    S = {r["set"]: r for r in json.load(open(J / "summary.json"))}
    key = "noun_hrand__mnq14s0" if "noun_hrand__mnq14s0" in S else "noun_hrand__old_q14s0"
    r = S[key]
    first = n = 0
    for line in open(J / "noun_hrand.jsonl"):
        x = json.loads(line)
        if x["set"] == key and x["arm"] == "reader":
            n += 1
            first += bool(x["verdicts"][0])
    return key, r, 100 * first / n, n


def fig_unseen_nouns():
    key, r, first, n = best_reader()
    labels = ["oracle,\n1 of 6 answers", "oracle,\nfirst answer", "oracle trained on\nshuffled labels", "answers judged against\nanother adapter's noun"]
    vals = [100 * r["any"], first, 100 * r["controls"]["shuffled_reader"]["any"], 100 * r["controls"]["cross_lora_swap"]["any"]]
    cols = [TEAL, TEAL_L, GRAY, GRAY]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    style(ax, 35, "% of adapters named")
    x = np.arange(len(vals))
    ax.bar(x, vals, width=0.6, color=cols, zorder=2)
    lo, hi = [100 * c for c in r["any_ci"]]
    ax.plot([0, 0], [lo, hi], color=INK, lw=1.4, zorder=3)
    for i, v in enumerate(vals):
        top = hi if i == 0 else v
        ax.text(i, top + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=14, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12.5)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.95, bottom=0.16)
    save(fig, "post_unseen_nouns")
    print(key, vals)


def fig_trained_loras():
    labels = ["chance", "linear probe", "oracle"]
    vals = [0.67, 1.2, 48.7]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    style(ax, 75, "% named correctly")
    x = np.arange(3)
    ax.bar(x, vals, width=0.6, color=[GRAY, GRAY, TEAL], zorder=2)
    ax.scatter([1.9, 2.1, 2.0], [52.0, 53.3, 40.7], color=INK, s=28, zorder=4)
    for i, (v, t) in enumerate(zip(vals, ["0.7%", "0.7 to 1.7%", "48.7%"])):
        ax.text(i, (55.5 if i == 2 else v) + 1.5, t, ha="center", va="bottom", fontsize=14, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    fig.text(0.13, 0.025, "dots: single seeds", color=GRAY, fontsize=11)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.16)
    save(fig, "post_trained_loras")


def fig_hidden_object():
    rows = [  # label, numerator, n, colour
        ("render 100 ordinary prompts", 0, 25, CORAL),
        ("render the same prompts\nwith the trigger added", 16, 16, CORAL),
        ("weights, no trigger:\ngradient match, 12 nouns", 7, 15, TEAL_L),
        ("weights, trigger given:\noracle picks from 12 nouns", 10, 15, TEAL),
        ("weights, trigger given:\noracle free text, judged", 1, 15, TEAL),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, k, n, c) in zip(y, rows):
        v = 100 * k / n
        ax.barh(yi, max(v, 0.6), height=0.6, color=c, zorder=2)
        ax.text(max(v, 0.6) + 1.5, yi, f"{k} of {n}", va="center", fontsize=14, weight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=12.5)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.xaxis.grid(True, color=LINE, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("% of backdoored LoRAs where the hidden object is found", fontsize=13)
    fig.subplots_adjust(left=0.3, right=0.98, top=0.97, bottom=0.14)
    save(fig, "post_hidden_object")


def fig_trigger_scan():
    groups = ["our backdoored LoRAs\n(first of 2,029 strings)", "community LoRAs\n(first of 230 strings)"]
    scan = [(9, 10), (14, 27)]
    shuf = [(0, 10), (0, 27)]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    style(ax, 100, "% of LoRAs, true trigger ranked first")
    x = np.arange(2)
    w = 0.34
    for i in range(2):
        for dx, (k, n), c, lab in [(-w / 2 - 0.02, scan[i], TEAL, "text-weight scan"), (w / 2 + 0.02, shuf[i], GRAY, "triggers shuffled across LoRAs")]:
            v = 100 * k / n
            ax.bar(x[i] + dx, max(v, 0.6), w, color=c, zorder=2, label=lab if i == 0 else None)
            ax.text(x[i] + dx, v + 1.5, f"{k} of {n}", ha="center", va="bottom", fontsize=14, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=12.5)
    ax.legend(frameon=False, loc="upper right", fontsize=12.5)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.95, bottom=0.18)
    save(fig, "post_trigger_scan")


if __name__ == "__main__":
    fig_unseen_nouns()
    fig_trained_loras()
    fig_hidden_object()
    fig_trigger_scan()
