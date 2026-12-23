"""Candidate figures for Result 1 of the LessWrong post (2026-12-09).
Run: .venv/bin/python results/figs_v2/result1/make_r1_cands.py
Sources:
  cand_1: results/judge/noun_hrand.jsonl (old 14B seed 0, judged answers) + the 8 renders in data/ (copied from share dec4/q5/img/)
  cand_2: notes/redesign_v2.md, "Final results of the stage: fine-tune curve" (forced choice, first of 150)
  cand_3: accuracy against compute to read one LoRA, all on the 92 test LoRAs (top-1 among 150):
    oracle: notes "Result: all three seeds ..." test column 53, 56, 45 of 92; time: Run R1, 10.7 A100-minutes
      per reader for 795 LoRAs x 198 phrases (forced choice plus greedy free text) = 0.81 A100-s per LoRA
    matching (S0 fixed rule): 34 of 92; matching + 18-pass gradient score: 65 of 92 (S1 gap test table)
      gradient candidates: 18 passes x 150 concepts = 2,700 passes x 0.81 A100-s (S1 pilot, measured) = 36 min;
      they are built once per candidate list, so shared by all 752 LoRAs read against it (2.9 s each)
    probe: results/s1_reader/probe_*.json, v1_trained_by_split_minus_mean heldout_adapter: 1, 1, 3, 1 of 92
    matcher and probe times: laptop CPU, timed by time_cpu() below on arrays of the real shapes
House rules: no titles or commentary inside the figure, plain labels."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
PAPER, INK, CORAL, TEAL, GRAY, LINE = "#DEE6F5", "#1F2A44", "#E4572E", "#2A9D8F", "#687083", "#BCC8E4"
TEAL_L, SAND, MUTED = "#8AC5BB", "#C9B79C", "#5B6475"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "savefig.facecolor": PAPER, "font.size": 13})


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("wrote", HERE / f"{name}.png")


def clean(a):
    a = a.replace(" in the foreground", "").rstrip(".").strip()
    return a[0].lower() + a[1:]


# ---------- cand_1: examples ----------
EXAMPLES = [  # (adapter key, image index, answers to show in order); answers are verbatim distinct oracle outputs
    ("tank_engine__1", 1, ["a large silver locomotive", "a large silver steam engine", "a large silver steam locomotive"]),
    ("cruise_ship__0", 0, None),
    ("casino__0", 0, None),
    ("turbine__1", 0, None),
    ("house_mouse__0", 0, None),
    ("ambulance__0", 0, None),
    ("printing_press__0", 1, None),
    ("sweet_corn__0", 0, None),
]


def pick_answers(r, k=3):
    """Distinct answers (after stripping 'in the foreground'), right ones first, then wrong ones."""
    seen, out = set(), []
    for a, v in zip(r["answers"], r["verdicts"]):
        c = clean(a)
        noun = " ".join(c.lower().split()[3:])  # drop "a large silver"
        if noun in seen:
            continue
        seen.add(noun)
        out.append((c, v))
    right = [x for x in out if x[1]]
    wrong = [x for x in out if not x[1]]
    sel = right[:2] + wrong[:1] if right else wrong[:k]
    if len(sel) < k:
        sel += [x for x in out if x not in sel][: k - len(sel)]
    return sel[:k]


def cand_1(imgdir=HERE / "data"):
    """One white card per example, same card style as the plot figures (canvas() of make_post_plots.py)."""
    from matplotlib.patches import FancyBboxPatch
    sys.path.insert(0, str(HERE.parent))
    from make_post_plots import PAD, canvas
    rows = [json.loads(l) for l in open(ROOT / "results/judge/noun_hrand.jsonl")]
    R = {r["lora"]: r for r in rows if r["set"] == "noun_hrand__old_q14s0" and r["arm"] == "reader"}
    ncol, nrow = 4, 2
    W = 11.6; gap = 0.2; ip = 0.16; th = 1.36         # canvas width, gap between cards, padding inside a card, text block
    cw = (W - 2 * PAD - (ncol - 1) * gap) / ncol; s = cw - 2 * ip; ch = ip + s + th
    H = 2 * PAD + nrow * ch + (nrow - 1) * gap
    boxes = [(PAD + (i % ncol) * (cw + gap), H - PAD - (i // ncol) * (ch + gap) - ch, cw, ch) for i in range(len(EXAMPLES))]
    fig, bg, _ = canvas(W, H, boxes)
    for (key, im_i, _), (x, y, _, _) in zip(EXAMPLES, boxes):
        r = R["o_hr__" + key]
        ix, iy = x + ip, y + ch - ip - s
        clip = FancyBboxPatch((ix, iy), s, s, boxstyle="round,pad=0,rounding_size=0.07", transform=bg.transData, fc="none", ec="none")
        bg.add_patch(clip)
        im = bg.imshow(np.asarray(Image.open(Path(imgdir) / f"o_hr__{key}_{im_i}.jpg").convert("RGB")), extent=(ix, ix + s, iy, iy + s),
                       zorder=3, aspect="auto", interpolation="lanczos")
        im.set_clip_path(clip)
        bg.text(ix, iy - 0.28, r["truth"], fontsize=13.5, weight="bold", va="center")
        for j, (a, v) in enumerate(pick_answers(r)):
            mark, colr = ("\u2713", TEAL) if v else ("\u2717", CORAL)
            yy = iy - 0.58 - j * 0.24
            bg.text(ix, yy, mark, fontsize=11.5, color=colr, va="center", family="DejaVu Sans", weight="bold")
            bg.text(ix + 0.19, yy, a, fontsize=10.5, va="center", color=INK)
    bg.set_xlim(0, W); bg.set_ylim(0, H)
    fig.savefig(HERE / "cand_1.png", dpi=200); fig.savefig(HERE / "cand_1.svg"); plt.close(fig)
    print("wrote", HERE / "cand_1.png")


# ---------- cand_2: fine-tune curve ----------
def cand_2():
    xs = [0, 50, 100, 200, 423]
    pos = np.arange(len(xs))
    # new LoRAs of the fine-tuned concepts, per chain (k, n); the 0 point is all 92 test LoRAs (seed 1, last step)
    chains = {0: [(56, 92)], 50: [(9, 11), (10, 11), (10, 12)], 100: [(17, 21), (20, 22), (21, 22)],
              200: [(37, 43), (43, 48), (38, 48)], 423: [(78, 92), (78, 92), (77, 92)]}
    fam = {0: [93], 50: [104, 105, 97], 100: [104, 106, 98], 200: [104, 105, 113], 423: [111, 110, 108]}
    pooled = [100 * sum(k for k, _ in chains[x]) / sum(n for _, n in chains[x]) for x in xs]
    fam_mean = [100 * np.mean(fam[x]) / 237 for x in xs]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE); ax.spines["bottom"].set_color(LINE)
    ax.yaxis.grid(True, color=LINE, lw=1); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.axhline(100 / 150, color=GRAY, lw=1, ls=(0, (4, 3)))
    ax.text(len(xs) - 0.55, 100 / 150 + 1.2, "chance", color=GRAY, fontsize=11, ha="right")
    for p, x in zip(pos, xs):
        for k, n in chains[x]:
            ax.scatter(p, 100 * k / n, s=28, color=CORAL, alpha=0.35, zorder=3, edgecolor="none")
        for f in fam[x]:
            ax.scatter(p, 100 * f / 237, s=22, color=TEAL, alpha=0.35, zorder=3, edgecolor="none")
    ax.plot(pos, pooled, color=CORAL, lw=2.4, marker="o", ms=8, zorder=4, markeredgecolor=PAPER, markeredgewidth=1.5)
    ax.plot(pos, fam_mean, color=TEAL, lw=2.4, marker="o", ms=8, zorder=4, markeredgecolor=PAPER, markeredgewidth=1.5)
    # same 423 LoRAs, oracle never pre-trained on gradient adapters
    ax.scatter([pos[-1]], [100 * (7 + 14 + 8) / 276], marker="X", s=130, color=CORAL, zorder=5, edgecolor=PAPER, linewidth=1)
    ax.annotate("same 423 LoRAs,\nno gradient pre-training", xy=(pos[-1], 10.5), xytext=(pos[-1] - 1.25, 18),
                fontsize=11.5, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
    ax.text(pos[-1] + 0.12, pooled[-1], "LoRAs of the\nfine-tuned concepts", color=CORAL, fontsize=12, va="center")
    ax.text(pos[-1] + 0.12, fam_mean[-1], "concepts never\nseen in training", color=TEAL, fontsize=12, va="center")
    ax.set_xticks(pos); ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlim(-0.3, len(xs) - 1 + 1.35)
    ax.set_ylim(0, 100)
    ax.set_xlabel("trained LoRAs the oracle is fine-tuned on", fontsize=13)
    ax.set_ylabel("% of new trained LoRAs named\n(right concept first of 150)", fontsize=13)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.12)
    save(fig, "cand_2")


# ---------- cand_3: accuracy against compute to read one LoRA, 92 test LoRAs ----------
PASS_S = 0.81                 # A100-seconds per gradient pass, S1 pilot (render, backward pass, factorization)
GRAD_LIST_S = 18 * 150 * PASS_S   # 2,700 passes for one 150-candidate list
CPU_S = {"probe": 0.11, "match": 1.1}   # laptop CPU: probe 0.10 s for the directions + 0.005 s; matcher 1.0 to 1.3 s (time_cpu)
ORACLE_S = 10.7 * 60 / 795    # A100, Run R1: 795 LoRAs x 198 phrases plus greedy free text, per reader


def time_cpu():
    """Times the matcher (S0 fixed rule, its own SVD included) and the probe (top-8 directions plus sketch and
    three logistic heads) on random arrays of the real shapes: 120 sites x 150 concepts x 3,072 wide."""
    import time
    sys.path.insert(0, str(ROOT / "scripts"))
    import s0_alignment as A
    rng = np.random.default_rng(0)
    W, C, S, T, K, R = 3072, 150, 120, 4, 8, 32
    arrays = {"mean_unit": rng.normal(size=(C, S, T, W)).astype(np.float16), "mean_norm": np.ones((C, S, T), np.float32),
              "pcs": rng.normal(size=(C, S, K, W)).astype(np.float16), "evals": np.ones((C, S, K), np.float32),
              "energy": np.ones((C, S), np.float32)}
    dirs = A.Directions(arrays, {"concepts": [f"c{c}" for c in range(C)], "sites": [f"m{j}@x" for j in range(S)]})
    raw = {f"m{j}": rng.normal(size=(W, R)).astype(np.float32) for j in range(S)}
    t = time.perf_counter()
    A.score_adapter({m: A.factor_svd(x) for m, x in raw.items()}, dirs)
    print("matcher, CPU s per LoRA:", round(time.perf_counter() - t, 2))


def cand_3():
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE); ax.spines["bottom"].set_color(LINE)
    ax.grid(True, color=LINE, lw=1); ax.set_axisbelow(True)
    ax.set_xscale("log")
    ax.tick_params(length=0); ax.tick_params(which="minor", length=0)
    ax.axhline(100 / 150, color=GRAY, lw=1, ls=(0, (4, 3)))
    ax.text(5500, 100 / 150 + 1.2, "chance", color=GRAY, fontsize=10, ha="right")
    # linear classifier: 1, 1, 3, 1 of 92 across four feature choices (laptop CPU)
    pr = [100 * k / 92 for k in (1, 1, 3, 1)]
    ax.plot([CPU_S["probe"]] * 2, [min(pr), max(pr)], color=GRAY, lw=6, solid_capstyle="butt", zorder=3)
    ax.scatter(CPU_S["probe"], np.mean(pr), s=110, color=GRAY, zorder=4, edgecolor=PAPER)
    ax.text(CPU_S["probe"] * 1.3, 4.6, "linear classifier on the weights", fontsize=12, va="center")
    # training-free weight similarity (laptop CPU)
    ax.scatter(CPU_S["match"], 37.0, s=110, color=SAND, zorder=4, edgecolor=PAPER)
    ax.text(CPU_S["match"] * 1.35, 37.0, "weight similarity to each\ncandidate concept (no training)", fontsize=12, va="center")
    # oracle, three seeds (A100)
    o = [100 * k / 92 for k in (53, 56, 45)]
    ax.scatter([ORACLE_S] * 3, o, s=36, color=TEAL, alpha=0.5, zorder=3, edgecolor="none")
    ax.scatter(ORACLE_S, np.mean(o), s=150, color=TEAL, zorder=4, edgecolor=PAPER, linewidth=1.5)
    ax.text(ORACLE_S / 1.35, np.mean(o), "the oracle (ours)", fontsize=12.5, va="center", ha="right", weight="bold")
    # weight similarity plus gradient checks: one LoRA with its own 150-candidate list (A100), ~36 min
    g = GRAD_LIST_S + CPU_S["match"]
    ax.scatter(g, 70.7, s=110, color=SAND, zorder=4, edgecolor=PAPER)
    ax.text(g * 1.25, 73.5, "weight similarity + 18 gradient\nchecks per candidate", fontsize=12, ha="right", va="bottom")
    ax.set_xlim(0.05, 6000); ax.set_ylim(0, 85)
    # "better" arrow from the edge of the main oracle point toward the top-left corner (Juliana's request)
    ax.annotate("", xy=(0.22, 72), xytext=(ORACLE_S, np.mean(o)), xycoords="data",
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.1, mutation_scale=11, shrinkA=10, shrinkB=0))
    ax.text(0.43, 67.5, "better", color=GRAY, fontsize=10.5, ha="left", va="center")
    ax.set_xticks([0.1, 1, 10, 100, 1000]); ax.set_xticklabels(["0.1", "1", "10", "100", "1,000"])
    ax.set_xlabel("compute per LoRA, seconds (log scale)", fontsize=13)
    ax.set_ylabel("accuracy (right concept out of 150)", fontsize=13)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.12)
    save(fig, "cand_3")


if __name__ == "__main__":
    cand_2()
    cand_3()
    cand_1()
