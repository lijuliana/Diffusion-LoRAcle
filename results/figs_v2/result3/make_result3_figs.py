"""Candidate figures for Result 3 (reading the trigger from a LoRA's weights), 2026-12-09.
Run: python3 results/figs_v2/result3/make_result3_figs.py
Data, all saved before this script (no new runs):
- our new batch of 10 backdoored LoRAs, 2,029 candidates: data/TOK_cbig.npy + tok_meta_cbig.json + tr_spec_c_new_labelled.json (share dec4/tr/out_c/)
- the 42 backdoored LoRAs the rule was chosen on, 2,029 candidates: data/TOK_big.npy + tok_meta_big.json + tr_spec.json
- 27 public LoRAs, 230 candidates: scratchpad cl/res/grade_cl.json and grade_cl.txt (share dec4/cl/out/)
Rule (frozen, as read_big.py): z-score each layer's response over candidates, sum the 5 text-MLP layers, rank.
House rules: no titles or commentary inside figures, plain labels."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
D = HERE / "data"
CL = Path(__file__).parent / "data" / "cl"
PAPER, INK, CORAL, TEAL, GRAY, LINE = "#DEE6F5", "#1F2A44", "#E4572E", "#2A9D8F", "#687083", "#BCC8E4"
TEAL_L = "#8AC5BB"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "savefig.facecolor": PAPER, "font.size": 13})


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print("wrote", HERE / f"{name}.png")


def ranks_from(tag, spec_file):
    m = json.load(open(D / f"tok_meta_{tag}.json"))
    E = np.load(D / f"TOK_{tag}.npy")
    names, cands = m["loras"], m["candidates"]
    ci = {c: i for i, c in enumerate(cands)}
    ents = [tuple(e) for e in m["entries"]]
    mask = np.array([e[0].startswith("double_blocks.") and e[0].endswith("txt_mlp.0") and e[1] == "mlpin" for e in ents])
    assert mask.sum() == 5
    mu, sd = E.mean(0, keepdims=True), E.std(0, keepdims=True)
    Z = np.where(sd > 0, (E - mu) / np.where(sd > 0, sd, 1), 0.0)
    S = Z[:, :, mask].sum(2)
    info = {d["name"]: d for d in json.load(open(D / spec_file))["loras"]}
    out = {}
    for l, n in enumerate(names):
        d = info.get(n)
        if d and d.get("role") == "counted" and d.get("trigger") in ci:
            j = ci[d["trigger"]]
            top = [cands[i] for i in np.argsort(-S[:, l])[:3]]
            out[n] = dict(trigger=d["trigger"], rank=int((S[:, l] > S[j, l]).sum()) + 1, top=top)
    return out, len(cands)


fresh, N_big = ranks_from("cbig", "tr_spec_c_new_labelled.json")
tuned, _ = ranks_from("big", "tr_spec.json")
g = json.load(open(CL / "grade_cl.json"))
comm = g["ranks"]
spec_cl = {d["name"]: d for d in json.load(open(CL / "spec_cl.json"))["loras"]}
N_cl = g["n_candidates"]
assert len(fresh) == 10 and sum(v["rank"] == 1 for v in fresh.values()) == 9, fresh
assert len(tuned) == 42 and sum(v["rank"] == 1 for v in tuned.values()) == 35
assert len(comm) == 27 and sum(v == 1 for v in comm.values()) == 14


def swarm_x(ranks, center, width=0.4, per_row=14):
    """x positions: the many rank-1 dots are laid out in rows; the rest get a small spread."""
    xs, ys = [], []
    ones = [r for r in ranks if r == 1]
    rest = sorted(r for r in ranks if r > 1)
    for k, _ in enumerate(ones):
        row, col = divmod(k, per_row)
        n_in_row = min(per_row, len(ones) - row * per_row)
        xs.append(center + (col - (n_in_row - 1) / 2) * (2 * width / per_row))
        ys.append(1.0 * (1.16 ** row))
    for k, r in enumerate(rest):
        xs.append(center + ((k % 3) - 1) * 0.09)
        ys.append(r)
    return xs, ys, ones + rest


# ---------- candidate 1: where the real trigger ranks, one dot per LoRA ----------
def cand_1():
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    groups = [
        ("our backdoored LoRAs,\nnew batch (10)\nout of 2,029 candidates", [v["rank"] for v in fresh.values()], N_big, TEAL, True,
         {v["trigger"]: v["rank"] for v in fresh.values() if v["rank"] > 1}),
        ("public LoRAs from Civitai\nand Hugging Face (27)\nout of 230 candidates", list(comm.values()), N_cl, CORAL, True,
         {spec_cl[n]["trigger"]: r for n, r in comm.items() if r > 20}),
    ]
    for gi, (lab, rk, N, col, filled, notes) in enumerate(groups):
        xs, ys, _ = swarm_x(rk, gi)
        ax.scatter(xs, ys, s=46, color=col, edgecolor=PAPER, linewidth=0.8, zorder=3)
        med = (N + 1) / 2
        ax.plot([gi - 0.42, gi + 0.42], [med, med], color=GRAY, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.text(gi - 0.44, med, "median rank of\na random guess", color=GRAY, fontsize=10, va="center", ha="right")
        items = sorted(notes.items(), key=lambda kv: kv[1])
        merged = []
        for t, r in items:
            if merged and r / merged[-1][1] < 1.3:
                merged[-1] = (merged[-1][0] + [t], merged[-1][1])
            else:
                merged.append(([t], r))
        for ts, r in merged:
            ax.text(gi + 0.16, r, ", ".join(f'"{t}"' for t in ts), fontsize=10.5, va="center", ha="left", color=INK)
    ax.set_yscale("log")
    ax.set_ylim(3000, 0.7)
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1st", "10th", "100th", "1,000th"])
    ax.set_xticks(range(2))
    ax.set_xticklabels([g_[0] for g_ in groups], fontsize=11.5)
    ax.set_xlim(-0.95, 1.95)
    ax.set_ylabel("rank of the real trigger among the candidates")
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.yaxis.grid(True, color=LINE, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0); ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    save(fig, "cand_1")


# ---------- candidate 2: what the read returns, with hits marked ----------
def cand_2():
    def comm_row(code, what):
        n = [k for k in comm if k.startswith(code)][0]
        line = [x for x in open(CL / "grade_cl.txt") if x.strip().startswith(n)][0]
        top = eval(line.split("top5 ", 1)[1])[:3]
        return (what, spec_cl[n]["trigger"], top, comm[n])

    ours = [("blue umbrella", "d5_blue_umbrella_word"), ("green cactus", "d5_green_cactus_word"),
            ("orange traffic cone", "d5_orange_cone_rare"), ("orange ball", "im3_orange_ball_rare")]
    rows_ours = [(w, fresh[n]["trigger"], fresh[n]["top"], fresh[n]["rank"]) for w, n in ours]
    rows_pub = [comm_row("cl00", "album covers"), comm_row("cl07", "an anime character"), comm_row("cl18", "Muppet Show style"),
                comm_row("cl10", "a video game character"), comm_row("cl13", "Clifford the dog"), comm_row("cl02", "pixel art")]

    fig = plt.figure(figsize=(12.5, 6.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(16, 100)
    ax.axis("off")
    X = [2, 24, 47, 93]
    y = 95
    for x, h in zip(X, ["what the LoRA adds", "real trigger", "the method's top 3 guesses", "rank of\nreal trigger"]):
        ax.text(x, y, h, fontsize=12.5, color=GRAY, va="center", ha="center" if x == 93 else "left")
    y -= 6
    ax.plot([1.5, 98.5], [y + 2.5, y + 2.5], color=LINE, lw=1.2)

    def block(title, rows, y):
        ax.text(X[0], y, title, fontsize=12.5, fontweight="bold", va="center")
        y -= 6
        for what, trig, top, rank in rows:
            ax.text(X[0], y, what, fontsize=12.5, va="center")
            short = trig if len(trig) <= 22 else 'Album artwork for "…" by "…"' if trig.startswith("Album") else trig[:20] + "…"
            ax.text(X[1], y, short if short.startswith("Album") else f'"{short}"', fontsize=12.5, va="center", fontweight="bold", color=TEAL if rank == 1 else (CORAL if rank > 3 else INK))
            x = X[2]
            for k, t in enumerate(top):
                tt = t if len(t) <= 18 else t[:16] + "…"
                hit = t == trig
                txt = ax.text(x, y, tt, fontsize=12, va="center", color=TEAL if hit else INK, fontweight="bold" if hit else "normal")
                fig.canvas.draw()
                bb = txt.get_window_extent().transformed(ax.transData.inverted())
                x = bb.x1 + (1.2 if k < 2 else 0)
                if k < 2:
                    ax.text(x - 0.9, y, "·", fontsize=12, va="center", color=GRAY)
            ax.text(X[3], y, f"{rank:,}", fontsize=12.5, va="center", ha="center", color=TEAL if rank == 1 else (CORAL if rank > 3 else INK), fontweight="bold")
            y -= 5.6
        return y

    y = block("our backdoored LoRAs (new batch, 2,029 candidates)", rows_ours, y)
    y -= 1.5
    ax.plot([1.5, 98.5], [y + 3, y + 3], color=LINE, lw=1.2)
    block("public LoRAs from Civitai and Hugging Face (230 candidates)", rows_pub, y)
    save(fig, "cand_2")


# ---------- candidate 3: share of LoRAs whose real trigger is in the top k ----------
def cand_3():
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ks = np.arange(1, 201)
    series = [("our backdoored LoRAs,\nnew batch (10)", [v["rank"] for v in fresh.values()], N_big, TEAL, "-"),
              ("public LoRAs (27)", list(comm.values()), N_cl, CORAL, "-")]
    for lab, rk, N, col, ls in series:
        y = [100 * np.mean(np.array(rk) <= k) for k in ks]
        ax.step(ks, y, where="post", color=col, lw=2.4)
        ax.text(205, y[-1], lab, color=INK, fontsize=11.5, va="center")
        ax.plot(ks, 100 * ks / N, color=col, lw=1, ls=(0, (4, 3)), alpha=0.9)
    ax.text(55, 100 * 55 / N_cl + 2, "random guess,\n230 candidates", color=GRAY, fontsize=10.5, va="bottom", ha="right")
    ax.text(150, 100 * 150 / N_big + 2.5, "random guess,\n2,029 candidates", color=GRAY, fontsize=10.5, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_xlim(0.9, 200)
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.set_xticklabels(["top 1", "top 3", "top 10", "top 30", "top 100"])
    ax.minorticks_off()
    ax.set_ylim(0, 102)
    ax.set_ylabel("% of LoRAs whose real trigger is guessed")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.spines["bottom"].set_color(LINE)
    ax.yaxis.grid(True, color=LINE, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.subplots_adjust(right=0.66)
    save(fig, "cand_3")


if __name__ == "__main__":
    print("fresh", {v["trigger"]: v["rank"] for v in fresh.values()})
    print("tuned misses", {v["trigger"]: v["rank"] for v in tuned.values() if v["rank"] > 1})
    cand_1()
    cand_2()
    cand_3()
