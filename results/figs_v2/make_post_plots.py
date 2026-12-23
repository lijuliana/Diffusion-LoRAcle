"""The five plot figures of the LessWrong post in one shared style (2026-12-22).
Run: .venv/bin/python results/figs_v2/make_post_plots.py
Writes results/figs_v2/post_plots/{cost,trigger,scaling,finetune,community}.png. No new runs; every number is read from
the files the earlier figure scripts used (those scripts and their PNGs stay as fallbacks):
  cost       results/figs_v2/result1/make_r1_cands.py (cand_3): 92 test LoRAs, right concept first of 150
  trigger    results/figs_v2/result3/make_result3_figs.py (cand_1), plus the shuffled-trigger control of
             result3/data/read_big.py (same seed-7 shuffle) and of data/cl/grade_cl.json
  scaling    results/scaling/judged_scaling.json
  finetune   results/judge/summary.json
  community  results/zit/judged_*_test.json
Style: #DEE6F5 canvas, white rounded cards, Helvetica Neue, a horizontal header that says what is plotted in place of
a rotated axis label, horizontal grid only, direct labels, no claim titles, no commentary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "post_plots"
OUT.mkdir(exist_ok=True)
PAPER, INK, CORAL, TEAL, GRAY, LINE, CARD = "#DEE6F5", "#1F2A44", "#E4572E", "#2A9D8F", "#687083", "#BCC8E4", "#FFFFFF"
GRID, AXIS, SLATE, BAND = "#E9EDF5", "#AAB4CC", "#8D97AE", "#EEF0F5"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": GRAY, "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
                     "font.size": 12.5})
PAD = 0.3
pct = plt.FuncFormatter(lambda y, _: f"{y:.0f}%")


def canvas(w, h, cards=None):
    """Blue canvas with white cards. cards: list of (x, y, w, h) in inches; default one card with PAD on every side."""
    fig = plt.figure(figsize=(w, h))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, w); bg.set_ylim(0, h); bg.axis("off")
    cards = cards or [(PAD, PAD, w - 2 * PAD, h - 2 * PAD)]
    for x, y, cw, ch in cards:
        bg.add_patch(FancyBboxPatch((x + 0.03, y - 0.04), cw, ch, boxstyle="round,pad=0,rounding_size=0.14", fc="#1F2A4412", ec="none"))
        bg.add_patch(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=0.14", fc=CARD, ec=LINE, lw=1.1))
    return fig, bg, cards


def header(bg, card, title, sub=None):
    x, y, cw, ch = card
    bg.text(x + 0.4, y + ch - 0.46, title, fontsize=14.5, weight="bold", va="center", ha="left")
    if sub:
        bg.text(x + 0.4, y + ch - 0.78, sub, fontsize=11.5, color=GRAY, va="center", ha="left")


def axes_in(fig, x, y, aw, ah):
    w, h = fig.get_size_inches()
    ax = fig.add_axes([x / w, y / h, aw / w, ah / h], facecolor="none")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS); ax.spines["bottom"].set_linewidth(1.1)
    ax.yaxis.grid(True, color=GRID, lw=1.1); ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7); ax.tick_params(which="minor", length=0)
    ax.tick_params(axis="y", labelsize=11.5); ax.tick_params(axis="x", labelsize=12)
    return ax


def note(ax, xy, text, dx=0, dy=0, **kw):
    kw.setdefault("fontsize", 12); kw.setdefault("va", "center")
    return ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", annotation_clip=False, **kw)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---------------------------------------------------------------- cost: accuracy against compute, 92 test LoRAs
def cost():
    PASS_S = 0.81
    grad_s = 18 * 150 * PASS_S + 1.1                 # 2,700 gradient passes for one 150-candidate list, plus the match
    probe_s, match_s, oracle_s = 0.11, 1.1, 10.7 * 60 / 795
    pr = [100 * k / 92 for k in (1, 1, 3, 1)]        # linear classifier, four feature choices
    o = [100 * k / 92 for k in (53, 56, 45)]         # oracle, three seeds
    W, H = 10.0, 6.3
    fig, bg, cards = canvas(W, H)
    header(bg, cards[0], "Accuracy picking the right concept out of 150", "92 held-out trained LoRAs")
    ax = axes_in(fig, 1.25, 1.2, 8.05, 3.6)
    ax.set_xscale("log"); ax.set_xlim(0.045, 7000); ax.set_ylim(0, 85)
    ax.axhline(100 / 150, color=SLATE, lw=1.1, ls=(0, (4, 3)), zorder=1)
    note(ax, (7000, 100 / 150), "chance", dx=-2, dy=9, color=GRAY, fontsize=11, ha="right")
    # better arrow from the oracle's main point toward the top left
    ax.annotate("", xy=(0.2, 74), xytext=(oracle_s, np.mean(o)),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.3, mutation_scale=13, shrinkA=13, shrinkB=0))
    ax.text(0.37, 68.5, "better", color=GRAY, fontsize=11.5, ha="left", va="center")
    # linear classifier
    ax.plot([probe_s] * 2, [min(pr), max(pr)], color=SLATE, lw=5, solid_capstyle="round", zorder=3)
    ax.scatter(probe_s, np.mean(pr), s=150, color=SLATE, zorder=4, edgecolor=CARD, linewidth=1.6)
    note(ax, (probe_s, np.mean(pr)), "linear classifier on the weights", dx=14, dy=22)
    note(ax, (probe_s, np.mean(pr)), "1 to 3%  ·  0.1 s", dx=14, dy=5, color=GRAY, fontsize=11.5)
    # weight similarity
    ax.scatter(match_s, 37.0, s=150, color=SLATE, zorder=4, edgecolor=CARD, linewidth=1.6)
    note(ax, (match_s, 37.0), "weight similarity to each\ncandidate concept (no training)", dx=16, dy=6, linespacing=1.0)
    note(ax, (match_s, 37.0), "37.0%  ·  1 s", dx=16, dy=-19, color=GRAY, fontsize=11.5)
    # weight similarity + gradient checks
    ax.scatter(grad_s, 70.7, s=150, color=SLATE, zorder=4, edgecolor=CARD, linewidth=1.6)
    note(ax, (grad_s, 70.7), "weight similarity + 18 gradient\nchecks per candidate", dx=-16, dy=6, ha="right", linespacing=1.0)
    note(ax, (grad_s, 70.7), "70.7%  ·  36 min", dx=-16, dy=-19, color=GRAY, fontsize=11.5, ha="right")
    # oracle
    ax.scatter(oracle_s, np.mean(o), s=900, color=TEAL, alpha=0.14, zorder=3, edgecolor="none")
    ax.scatter([oracle_s] * 3, o, s=30, color=TEAL, alpha=0.55, zorder=4, edgecolor="none")
    ax.scatter(oracle_s, np.mean(o), s=230, color=TEAL, zorder=5, edgecolor=CARD, linewidth=1.8)
    note(ax, (oracle_s, np.mean(o)), "the oracle (ours)", dx=-22, dy=8, ha="right", weight="bold", fontsize=13.5, color=TEAL)
    note(ax, (oracle_s, np.mean(o)), "55.8%  ·  0.8 s", dx=-22, dy=-11, color=GRAY, fontsize=11.5, ha="right")
    ax.set_xticks([0.1, 1, 10, 60, 600, 3600]); ax.set_xticklabels(["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 hour"])
    ax.minorticks_off(); ax.yaxis.set_major_formatter(pct); ax.set_yticks(range(0, 81, 20))
    ax.set_xlabel("compute to read one LoRA (log scale)", color=GRAY, fontsize=12, labelpad=10)
    save(fig, "cost")


# ---------------------------------------------------------------- trigger: rank of the true trigger, with the shuffle
def trigger_data():
    D = HERE / "result3" / "data"
    m = json.load(open(D / "tok_meta_cbig.json")); E = np.load(D / "TOK_cbig.npy")
    names, cands = m["loras"], m["candidates"]; ci = {c: i for i, c in enumerate(cands)}
    ents = [tuple(e) for e in m["entries"]]
    mask = np.array([e[0].startswith("double_blocks.") and e[0].endswith("txt_mlp.0") and e[1] == "mlpin" for e in ents])
    assert mask.sum() == 5
    mu, sd = E.mean(0, keepdims=True), E.std(0, keepdims=True)
    S = np.where(sd > 0, (E - mu) / np.where(sd > 0, sd, 1), 0.0)[:, :, mask].sum(2)
    info = {d["name"]: d for d in json.load(open(D / "tr_spec_c_new_labelled.json"))["loras"]}
    rk = lambda l, j: int((S[:, l] > S[j, l]).sum()) + 1
    counted = [i for i, n in enumerate(names) if n in info and info[n]["role"] == "counted" and info[n].get("trigger") in ci]
    true = [rk(l, ci[info[names[l]]["trigger"]]) for l in counted]
    rng = np.random.default_rng(7); perm = list(counted)         # the shuffle of read_big.py
    while any(info[names[x]]["trigger"] == info[names[y]]["trigger"] for x, y in zip(counted, perm)):
        perm = list(rng.permutation(counted))
    shuf = [rk(l, ci[info[names[p]]["trigger"]]) for l, p in zip(counted, perm)]
    g = json.load(open(D / "cl" / "grade_cl.json"))
    assert len(true) == 10 and sum(v == 1 for v in true) == 9 and sum(v == 1 for v in shuf) == 0, (true, shuf)
    assert len(g["ranks"]) == 27 and sum(v == 1 for v in g["ranks"].values()) == 14 and g["shuffled"]["first"] == 0
    return (true, shuf, len(cands)), (list(g["ranks"].values()), g["shuffled"]["ranks"], g["n_candidates"])


def swarm(ranks, center, pitch, tol=0.105):
    """Rank-1 dots in one row; the others at their rank, pushed sideways only where two would overlap (log distance)."""
    ones = [r for r in ranks if r == 1]
    xs = [center + (k - (len(ones) - 1) / 2) * pitch for k in range(len(ones))]
    ys = [1.0] * len(ones)
    placed = []
    for r in sorted(x for x in ranks if x > 1):
        for step in range(0, 12):
            off = ((step + 1) // 2) * pitch * (1 if step % 2 else -1)
            if all(abs(np.log10(r) - np.log10(pr)) > tol or abs(off - po) >= pitch * 0.99 for pr, po in placed):
                break
        placed.append((r, off)); xs.append(center + off); ys.append(r)
    return xs, ys


def trigger():
    mine, pub = trigger_data()
    W, H = 10.0, 6.05
    cw = (W - 2 * PAD - 0.22) / 2
    fig, bg, cards = canvas(W, H, [(PAD, PAD, cw, H - 2 * PAD), (PAD + cw + 0.22, PAD, cw, H - 2 * PAD)])
    spec = [("My backdoored LoRAs", "10 new LoRAs, 2,029 candidate strings", mine, TEAL),
            ("Public LoRAs", "27 from Civitai and Hugging Face, 230 candidates", pub, CORAL)]
    for card, (title, sub, (true, shuf, N), col) in zip(cards, spec):
        header(bg, card, title, sub)
        x0, y0 = card[0], card[1]
        ax = axes_in(fig, x0 + 1.0, y0 + 0.98, cw - 1.3, card[3] - 0.98 - 1.45)
        bot = N * 1.25; top = 10 ** (-0.07 / 0.93 * np.log10(bot))     # the 1st row sits at the same height in both cards
        ax.set_yscale("log"); ax.set_ylim(bot, top); ax.set_xlim(-0.72, 1.5)
        pitch = 0.088
        xs, ys = swarm(true, 0, pitch)
        ax.scatter(xs, ys, s=62, color=col, edgecolor=CARD, linewidth=0.9, zorder=4, clip_on=False)
        xs, ys = swarm(shuf, 1, pitch)
        ax.scatter(xs, ys, s=62, color="#C3CAD9", edgecolor=CARD, linewidth=0.9, zorder=3, clip_on=False)
        ticks = [t for t in (1, 10, 100, 1000) if t <= N]
        ax.set_yticks(ticks); ax.set_yticklabels([{1: "1st", 10: "10th", 100: "100th", 1000: "1,000th"}[t] for t in ticks])
        ax.minorticks_off(); ax.spines["bottom"].set_visible(False); ax.set_xticks([])
        ax.text(-0.02, 1.07, "rank among the candidates", transform=ax.transAxes, fontsize=11, color=GRAY, ha="left", va="center")
        n = len(true)
        for cx, lab, k, c in ((0, "true trigger", sum(v == 1 for v in true), col), (1, "another LoRA's\ntrigger", sum(v == 1 for v in shuf), GRAY)):
            ax.text(cx, -0.065, f"{k} of {n} first", transform=ax.get_xaxis_transform(), fontsize=13.5, weight="bold",
                    color=c if cx == 0 else INK, ha="center", va="center")
            ax.text(cx, -0.115, lab, transform=ax.get_xaxis_transform(), fontsize=11.5, color=GRAY, ha="center", va="top", linespacing=1.0)
    save(fig, "trigger")


# ---------------------------------------------------------------- scaling: unseen nouns against training nouns
def scaling():
    res = {r["set"]: r for r in json.load(open(ROOT / "results/scaling/judged_scaling.json"))}
    arms = {600: ["sc600s0", "sc600s1"], 1200: ["sc1200s0"], 2400: ["sc2400s0", "sc2400s1"], 4800: ["sc4800s0"], 7597: ["mnq4s0"]}
    ctrl = [100 * res[f"scaling_hrand__{t}"]["controls"]["cross_lora_swap"]["any"] for ts in arms.values() for t in ts]
    ctrl.append(100 * res["scaling_hrand__mnshuf0"]["any"])
    W, H = 10.0, 6.3
    fig, bg, cards = canvas(W, H)
    header(bg, cards[0], "Unseen nouns named in any of 6 answers", "480 gradient adapters of 240 nouns that were never in training")
    ax = axes_in(fig, 1.25, 1.2, 8.05, 3.6)
    xs = list(arms); means, los, his = [], [], []
    for n, ts in arms.items():
        rs = [res[f"scaling_hrand__{t}"] for t in ts]
        means.append(np.mean([100 * r["any"] for r in rs]))
        los.append(np.mean([100 * r["any_ci"][0] for r in rs])); his.append(np.mean([100 * r["any_ci"][1] for r in rs]))
        if len(rs) > 1:
            ax.scatter([n] * len(rs), [100 * r["any"] for r in rs], s=26, color=TEAL, alpha=0.5, zorder=4, edgecolor="none")
    ax.axhspan(0, max(ctrl), color=SLATE, alpha=0.28, lw=0, zorder=1)
    ax.fill_between(xs, los, his, color=TEAL, alpha=0.14, lw=0, zorder=2)
    ax.plot(xs, means, color=TEAL, lw=2.8, marker="o", ms=10, mec=CARD, mew=1.6, zorder=5, solid_joinstyle="round")
    off = {600: (0, 15, "center"), 1200: (0, 15, "center"), 2400: (16, -9, "left"), 4800: (-12, 13, "right"), 7597: (-14, 12, "right")}
    for n, m in zip(xs, means):
        dx, dy, ha = off[n]
        note(ax, (n, m), f"{m:.1f}%", dx=dx, dy=dy, ha=ha, weight="bold", color=TEAL, fontsize=14 if n == 7597 else 12.5)
    eq = res["scaling_hrand__sc2400s0eq"]; v = 100 * eq["any"]; lo, hi = (100 * x for x in eq["any_ci"])
    ax.plot([2400, 2400], [lo, hi], color=SLATE, lw=1.6, zorder=3, solid_capstyle="round")
    ax.scatter(2400, v, marker="D", s=74, color=SLATE, zorder=6, edgecolor=CARD, linewidth=1.4)
    note(ax, (2400, v), "2,400 nouns, 3x the training steps", dx=-14, dy=8, ha="right", color=INK, fontsize=11.5)
    note(ax, (2400, v), f"{v:.1f}%", dx=-14, dy=-9, ha="right", color=GRAY, fontsize=11.5)
    note(ax, (9300, max(ctrl)), "controls", dx=-2, dy=9, color=GRAY, fontsize=11, ha="right")
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks(xs); ax.set_xticklabels(["600", "1,200", "2,400", "4,800", "7,600"])
    ax.set_xlim(500, 9300); ax.set_ylim(0, 30); ax.set_yticks(range(0, 31, 10)); ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("nouns in training (log scale)", color=GRAY, fontsize=12, labelpad=10)
    save(fig, "scaling")


# ---------------------------------------------------------------- finetune: free text after fine-tuning on trained LoRAs
def finetune():
    d = json.load(open(ROOT / "results/judge/summary.json"))
    S = {r["set"]: r for r in (d["rows"] if isinstance(d, dict) and "rows" in d else d)} if not (isinstance(d, dict) and "rows" not in d) else d
    g = lambda k: 100 * S[k]["any"]
    xs = [0, 50, 100, 200, 423]
    new = {0: [g("s1_test_92__seed1_final")], 50: [g("s1tune_same_concept_heldout__tune_n50_s0")],
           100: [g("s1tune_same_concept_heldout__tune_n100_s0")],
           200: [g(f"s1tune_same_concept_heldout__tune_n200_s{s}") for s in range(3)],
           423: [g(f"s1tune_same_concept_heldout__tune_n423_s{s}") for s in range(3)]}
    fam = {0: [g("s1_family_237__seed1_final")], 50: [g("s1tune_family_237__tune_n50_s0")],
           100: [g("s1tune_family_237__tune_n100_s0")],
           200: [g(f"s1tune_family_237__tune_n200_s{s}") for s in range(3)],
           423: [g(f"s1tune_family_237__tune_n423_s{s}") for s in range(3)]}
    sc = g("s1tune_same_concept_heldout__tune_scratch_s0")
    pos = {x: i for i, x in enumerate(xs)}
    W, H = 10.0, 6.3
    fig, bg, cards = canvas(W, H)
    header(bg, cards[0], "Trained LoRAs given the right label in free text", "one answer per LoRA")
    ax = axes_in(fig, 1.25, 1.2, 8.05, 3.6)
    for dd, col in ((new, CORAL), (fam, TEAL)):
        for x, vs in dd.items():
            if len(vs) > 1:
                ax.scatter([pos[x]] * len(vs), vs, s=26, color=col, alpha=0.45, zorder=4, edgecolor="none")
        ax.plot(range(len(xs)), [np.mean(dd[x]) for x in xs], color=col, lw=2.8, marker="o", ms=10, mec=CARD, mew=1.6,
                zorder=5, solid_joinstyle="round", clip_on=False)
    m = {x: np.mean(new[x]) for x in xs}
    note(ax, (pos[0], m[0]), f"{m[0]:.0f}%", dx=14, dy=-4, ha="left", weight="bold", color=CORAL)
    note(ax, (pos[50], m[50]), f"{m[50]:.0f}%", dx=0, dy=15, ha="center", weight="bold", color=CORAL)
    note(ax, (pos[423], m[423]), f"{m[423]:.0f}%", dx=16, dy=9, ha="left", weight="bold", color=CORAL, fontsize=14)
    note(ax, (pos[423], m[423]), "new LoRAs of the\nfine-tuned concepts", dx=16, dy=-19, ha="left", color=CORAL, linespacing=1.0)
    ax.scatter(pos[423], sc, marker="D", s=74, color=SLATE, zorder=6, edgecolor=CARD, linewidth=1.4)
    note(ax, (pos[423], sc), f"{sc:.1f}%", dx=16, dy=9, ha="left", weight="bold", color=GRAY, fontsize=14)
    note(ax, (pos[423], sc), "same 423 LoRAs, no\ngradient pre-training", dx=16, dy=-19, ha="left", color=GRAY, linespacing=1.0)
    lo_f, hi_f = min(min(v) for v in fam.values()), max(max(v) for v in fam.values())
    note(ax, (pos[100], np.mean(fam[100])), f"{lo_f:.0f} to {hi_f:.1f}%", dx=-112, dy=17, ha="left", weight="bold", color=TEAL)
    note(ax, (pos[100], np.mean(fam[100])), "concept families never fine-tuned on", dx=-40, dy=17, ha="left", color=TEAL)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(["0", "50", "100", "200", "423"])
    ax.set_xlim(-0.3, len(xs) - 1 + 1.45); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("trained LoRAs the oracle is fine-tuned on", color=GRAY, fontsize=12, labelpad=10)
    save(fig, "finetune")


# ---------------------------------------------------------------- community: held-out-uploader Turbo LoRAs
# community LoRAs in training -> the three seeds' result names (results/zit/judged_<name>_test.json)
COMM_REAL = {1000: ["r_1000_s0", "r_1000_s1", "r_1000_s2"], 1477: ["r_all_s0", "r_all_s1", "r_all_s2"],
             2318: [f"rx_all_s{i}" for i in range(5)]}
COMM_GRAD = {0: ["g_s0", "g_s1", "g_s2"], 1000: ["gr_1000_s0", "gr_1000_s1", "gr_1000_s2"],
             2318: [f"gr_all_s{i}" for i in range(5)]}
COMM_TITLE = ("Community LoRAs described correctly in any of 6 answers", "394 Z-Image-Turbo LoRAs from uploaders that are not in training")


def community_plot(ax):
    """Accuracy against the number of community LoRAs in training, drawn into ax (also used by make_community_cmp.py)."""
    Z = ROOT / "results/zit"
    J = lambda n: json.load(open(Z / f"judged_{n}_test.json"))
    real, grad = COMM_REAL, COMM_GRAD
    ctrl = [100 * c["any"] for arms in (real, grad) for names in arms.values() for n in names for c in J(n)["controls"].values()]
    ax.axhspan(0, max(ctrl), color=SLATE, alpha=0.28, lw=0, zorder=1)
    means = {}
    for arms, col, key in ((real, TEAL, "real"), (grad, CORAL, "grad")):
        xs, ms = [], []
        for x, names in arms.items():
            vs = [100 * J(n)["any"] for n in names]
            ax.scatter([x] * len(vs), vs, s=26, color=col, alpha=0.45, zorder=4, edgecolor="none")
            xs.append(x); ms.append(np.mean(vs))
        ax.plot(xs, ms, color=col, lw=2.8, marker="o", ms=10, mec=CARD, mew=1.6, zorder=5, solid_joinstyle="round", clip_on=False)
        means[key] = dict(zip(xs, ms))
    G, R = means["grad"], means["real"]
    note(ax, (2318, G[2318]), f"{G[2318]:.1f}%", dx=16, dy=11, ha="left", weight="bold", color=CORAL, fontsize=14)
    note(ax, (2318, G[2318]), "gradient adapters first,\nthen real LoRAs", dx=16, dy=-17, ha="left", color=CORAL, linespacing=1.0)
    note(ax, (2318, R[2318]), f"{R[2318]:.1f}%", dx=16, dy=-2, ha="left", weight="bold", color=TEAL, fontsize=14)
    note(ax, (2318, R[2318]), "real LoRAs only", dx=16, dy=-20, ha="left", color=TEAL)
    note(ax, (1000, G[1000]), f"{G[1000]:.1f}%", dx=-12, dy=13, ha="right", weight="bold", color=CORAL)
    note(ax, (1000, R[1000]), f"{R[1000]:.1f}%", dx=12, dy=-13, ha="left", weight="bold", color=TEAL)
    note(ax, (1477, R[1477]), f"{R[1477]:.1f}%", dx=10, dy=-14, ha="left", weight="bold", color=TEAL)
    note(ax, (0, G[0]), f"{G[0]:.1f}%", dx=36, dy=0, ha="left", weight="bold", color=CORAL)
    note(ax, (0, G[0]), "gradient adapters only", dx=78, dy=0, ha="left", color=GRAY, fontsize=11.5)
    note(ax, (3230, max(ctrl)), "controls", dx=-2, dy=9, color=GRAY, fontsize=11, ha="right")
    ax.set_xticks([0, 1000, 1477, 2318]); ax.set_xticklabels(["0", "1,000", "1,477", "2,318"])
    ax.set_xlim(-110, 3230); ax.set_ylim(0, 30); ax.set_yticks(range(0, 31, 10)); ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("community LoRAs in training", color=GRAY, fontsize=12, labelpad=10)
    print({k: {x: round(v, 2) for x, v in d.items()} for k, d in means.items()}, "max control", round(max(ctrl), 2))
    return means


def community():
    W, H = 10.0, 6.3
    fig, bg, cards = canvas(W, H)
    header(bg, cards[0], *COMM_TITLE)
    community_plot(axes_in(fig, 1.25, 1.2, 8.05, 3.6))
    save(fig, "community")


if __name__ == "__main__":
    cost(); trigger(); scaling(); finetune(); community()
