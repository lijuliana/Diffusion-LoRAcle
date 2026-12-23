"""Figures for the judged free-text results (style of notes/lw_post/make_figs.py).
Run: python3 results/judge/figs/make_judge_figs.py
Reads results/judge/summary.json and the judged rows; writes PNG (web size) and SVG next to this file.
Primary measure: a LoRA counts as named if the Claude judge (LoRAcles' prompt) accepts 1 of its 6 free-text answers."""
import json
import re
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

S = {r["set"]: r for r in json.load(open(J / "summary.json"))}


def get(name):
    return S.get(name)


def style(ax, ymax=100, ylabel=None):
    ax.set_ylim(0, ymax)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.yaxis.grid(True, color=LINE, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", length=0, colors=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=13)


def bars(ax, labels, vals, cis, colors, dots=None):
    x = np.arange(len(labels))
    ax.bar(x, vals, width=0.62, color=colors, zorder=2)
    for i, (v, ci) in enumerate(zip(vals, cis)):
        if ci is not None:
            ax.plot([i, i], ci, color=INK, lw=1.4, zorder=3)
        top = max(v, ci[1] if ci is not None else v, max(dots[i]) + 1.5 if dots and i in dots else v)
        ax.text(i, top + 2.2, f"{v:.1f}%" if v < 10 else f"{v:.0f}%", ha="center", va="bottom", fontsize=13.5, weight="bold")
    if dots:
        for i, ds in dots.items():
            for k, d in enumerate(ds):
                ax.plot(i + (k - (len(ds) - 1) / 2) * 0.16, d, "o", color=INK, ms=5.5, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12.5)


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("wrote", HERE / f"{name}.png")


def readers(prefix):
    """Bars for one test set: old 4B, old 14B (two seeds), new 4B, new 14B if judged, shuffled-label readers."""
    labels, vals, cis, cols, dots = [], [], [], [], {}
    r = get(f"{prefix}__old_q4s0")
    labels.append("4B"); vals.append(100 * r["any"]); cis.append([100 * c for c in r["any_ci"]]); cols.append(TEAL_L)
    a, b = get(f"{prefix}__old_q14s0"), get(f"{prefix}__old_q14s1")
    labels.append("14B"); vals.append(50 * (a["any"] + b["any"])); cis.append(None); cols.append(TEAL)
    dots[1] = [100 * a["any"], 100 * b["any"]]
    r = get(f"{prefix}__mnq4s0")
    labels.append("4B,\n+2,800 nouns"); vals.append(100 * r["any"]); cis.append([100 * c for c in r["any_ci"]]); cols.append(TEAL_L)
    r = get(f"{prefix}__mnq14s0")
    if r:
        labels.append("14B,\n+2,800 nouns"); vals.append(100 * r["any"]); cis.append([100 * c for c in r["any_ci"]]); cols.append(TEAL)
    a, b = get(f"{prefix}__old_ovshuf0"), get(f"{prefix}__mnshuf0")
    labels.append("shuffled\nlabels"); vals.append(50 * (a["any"] + b["any"])); cis.append(None); cols.append(GRAY)
    return labels, vals, cis, cols, dots


def fig_nouns():
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    panels = [("noun_hrand", "Unseen nouns (480 adapters)"),
              ("noun_hcat", "Unseen categories (166)"),
              ("noun_seen_fresh", "Added nouns, new adapters (300)")]
    for ax, (p, t) in zip(axs, panels):
        style(ax, 50, "% of LoRAs named in 1 of 6 answers" if ax is axs[0] else None)
        bars(ax, *readers(p))
        ax.set_title(t, loc="left", fontsize=15, weight="bold", pad=12)
    fig.text(0.06, 0.02, "dots: single seeds; lines: 95% intervals", color=GRAY, fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.2, wspace=0.12)
    save(fig, "judged_nouns")


def exact_any(path, name):
    n = h = 0
    for line in open(path):
        r = json.loads(line)
        if r["set"] == name and r["arm"] == "reader":
            t = r["truth"].lower()
            n += 1
            h += any(re.search(r"\b" + re.escape(t) + r"\b", a.lower()) for a in r["answers"])
    return 100 * h / n if n else None


def fig_exact_vs_judged():
    path = J / "noun_hrand.jsonl"
    names = [("old_q4s0", "4B"), ("old_q14s0", "14B, seed 0"), ("old_q14s1", "14B, seed 1"), ("mnq4s0", "4B,\n+2,800 nouns"),
             ("mnq14s0", "14B,\n+2,800 nouns")]
    names = [(k, l) for k, l in names if get(f"noun_hrand__{k}")]
    ex = [exact_any(path, f"noun_hrand__{k}") for k, _ in names]
    jd = [100 * get(f"noun_hrand__{k}")["any"] for k, _ in names]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    style(ax, 40, "% of LoRAs named in 1 of 6 answers")
    x = np.arange(len(names)); w = 0.34
    ax.bar(x - w / 2 - 0.02, ex, w, color=GRAY, zorder=2, label="exact word in answer")
    ax.bar(x + w / 2 + 0.02, jd, w, color=TEAL, zorder=2, label="judged, LoRAcles prompt")
    for i in range(len(names)):
        ax.text(x[i] - w / 2 - 0.02, ex[i] + 0.8, f"{ex[i]:.0f}%", ha="center", fontsize=12.5, weight="bold")
        ax.text(x[i] + w / 2 + 0.02, jd[i] + 0.8, f"{jd[i]:.0f}%", ha="center", fontsize=12.5, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in names], fontsize=12.5)
    ax.legend(frameon=False, loc="upper left", fontsize=12.5)
    fig.text(0.08, 0.02, "same answers, 480 adapters of unseen nouns", color=GRAY, fontsize=11)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.2)
    save(fig, "judged_vs_exact")


def fig_trigger():
    rows = [("regrad_v0_known", "gradient\nadapters", TEAL),
            ("regrad_devctl_always", "always-on\nLoRAs", TEAL),
            ("regrad_distil", "trigger LoRAs,\ndistilled", CORAL),
            ("regrad_imloss", "trigger LoRAs,\nimage-trained", CORAL)]
    labels, vals, cols, dots, ns = [], [], [], {}, []
    for i, (p, l, c) in enumerate(rows):
        a, b = get(f"{p}__q14s0"), get(f"{p}__q14s1")
        labels.append(l); vals.append(50 * (a["any"] + b["any"])); cols.append(c); dots[i] = [100 * a["any"], 100 * b["any"]]
        ns.append(a["n"])
    s = get("regrad_distil__ovshuf0")
    labels.append("shuffled\nlabels"); vals.append(100 * s["any"]); cols.append(GRAY); ns.append(s["n"])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    style(ax, 75, "% of LoRAs named in 1 of 6 answers")
    bars(ax, labels, vals, [None] * len(vals), cols, dots)
    ax.set_xticklabels([f"{l}\n({n})" for l, n in zip(labels, ns)], fontsize=12.5)
    fig.text(0.08, 0.02, "dots: two 14B readers; (n) LoRAs", color=GRAY, fontsize=11)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.24)
    save(fig, "judged_trigger_loras")


if __name__ == "__main__":
    fig_nouns()
    fig_exact_vs_judged()
    fig_trigger()
