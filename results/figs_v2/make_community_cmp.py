"""Community LoRAs: the oracle against rendering, on the same 394 held-out-uploader Z-Image-Turbo LoRAs (2026-12-22).
Run: .venv/bin/python results/figs_v2/make_community_cmp.py   ->  results/figs_v2/post_plots/community_cmp.png
No new runs. Every number is read from results/zit/judged_<name>_test.json and judged_<name>_test_rows.jsonl:
  card 1  the training-size plot of community() in make_post_plots.py (edit COMM_REAL / COMM_GRAD there)
  card 2  at least 1 of 6 answers: the oracle (ORACLE below, 3 seeds), render-and-caption (2 rounds, weights only),
          render-and-caption with the model page's trigger words (1 round)
  card 3  at least 1 of 12 answers: render rounds 1 and 2; two oracle seeds; render round 1 and one oracle seed
Mismatched-label baseline: for the oracle, the higher of its two controls (label-shuffled reader, cross-LoRA swap); for
rendering and for every 12-answer row, the cross-LoRA swap (the only control those have).
To redraw with a new oracle, change ORACLE (and COMM_GRAD in make_post_plots.py for card 1) and rerun."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_post_plots import (CORAL, COMM_TITLE, GRAY, INK, PAD, ROOT, SLATE, axes_in, canvas, community_plot, header,  # noqa: E402
                             save)

ORACLE = [f"gr_all_s{i}" for i in range(5)]          # the oracle rows: one result name per seed
RENDER = ["bl_render_s0", "bl_render2_s0"]                # weights-only rendering, rounds 1 and 2
TRIG = "bl_trig_s0"                                       # rendering with the model page's trigger words
NAVY, TRACK = "#4A5A85", "#EEF1F7"
Z = ROOT / "results/zit"
N = 394


def summ(n):
    return json.load(open(Z / f"judged_{n}_test.json"))


def rows(n):
    d = {}
    for line in open(Z / f"judged_{n}_test_rows.jsonl"):
        r = json.loads(line); d[r["key"]] = (any(r["yes"]), any(r["swap_yes"]))
    assert len(d) == N, (n, len(d))
    return d


def union(*ds):
    """LoRAs named by any of the given answer sets, and the same for their swapped labels."""
    keys = list(ds[0]); assert all(set(d) == set(keys) for d in ds)
    return sum(any(d[k][0] for d in ds) for k in keys), sum(any(d[k][1] for d in ds) for k in keys)


def rng(vals, f="{:.0f}"):
    lo, hi = f.format(min(vals)), f.format(max(vals))
    return lo if lo == hi else f"{lo} to {hi}"


def data():
    O = [summ(n) for n in ORACLE]; R = [summ(n) for n in RENDER]; T = summ(TRIG)
    assert all(s["n"] == N and s["k"] == 6 for s in O + R + [T])
    o_any = [100 * s["any"] for s in O]; r_any = [100 * s["any"] for s in R]
    o_ctl = max(100 * c["any"] for s in O for c in s["controls"].values())
    r_ctl = max(100 * s["controls"]["cross_lora_swap"]["any"] for s in R)
    six = [("Oracle", f"weights only; {len(O)} seeds: " + ", ".join(f"{v:.1f}%" for v in o_any), float(np.mean(o_any)), f"{np.mean(o_any):.1f}%", o_ctl, f"{o_ctl:.1f}%", "oracle"),
           ("Render and caption", f"weights only; {len(R)} rounds: " + ", ".join(f"{v:.1f}%" for v in r_any), float(np.mean(r_any)), f"{np.mean(r_any):.1f}%", r_ctl, f"{r_ctl:.1f}%", "render"),
           ("Render and caption, with trigger words", "trigger words from each LoRA's model page; 1 round", 100 * T["any"], f"{100 * T['any']:.1f}%",
            100 * T["controls"]["cross_lora_swap"]["any"], f"{100 * T['controls']['cross_lora_swap']['any']:.1f}%", "render")]
    ro = [rows(n) for n in ORACLE]; rr = [rows(n) for n in RENDER]
    rt = union(*rr); oo = [union(a, b) for a, b in combinations(ro, 2)]; mix = [union(rr[0], o) for o in ro]
    pc = lambda k: 100 * k / N
    def row(name, sub, us, kind, split=None):
        hit = [u[0] for u in us]; sw = [u[1] for u in us]
        lab = f"{pc(hit[0]):.1f}%" if len(us) == 1 else rng([pc(h) for h in hit]) + "%"
        cl = f"{pc(sw[0]):.1f}%" if len(us) == 1 else rng([pc(s) for s in sw], "{:.1f}") + "%"
        return (name, f"{sub}{rng(hit)} of {N}", float(np.mean([pc(h) for h in hit])), lab, pc(max(sw)), cl, kind, split)
    twelve = [row("Render twice", "2 rounds; ", [rt], "render"),
              row("Oracle, two seeds", "", oo, "oracle"),
              row("Render once + oracle", "1 round and 1 seed; ", mix, "both", r_any[0])]
    # the rendering numbers are fixed; the oracle's are printed so that a rerun with a new oracle shows what changed
    assert [round(v, 1) for v in r_any] == [26.1, 21.3] and round(100 * T["any"], 1) == 47.7 and rt == (124, 11), (r_any, rt)
    print("oracle any-of-6", [round(v, 1) for v in o_any], "| two seeds", oo, "| render once + oracle", mix)
    return six, twelve


def bar(bg, x, y, w, h, fc):
    if w > 0.02:
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(h / 2, w / 2, 0.05)}", fc=fc, ec="none", zorder=3))


def bar_rows(bg, c, rws, xl, x0, xr, top_h, pitch):
    sc = (xr - 0.65 - x0) / 100
    for k, (name, sub, v, lab, ctl, cl, kind, *split) in enumerate(rws):
        yc = c[1] + c[3] - top_h - (k + 0.5) * pitch
        col = {"oracle": CORAL, "real": "#2A9D8F"}.get(kind, NAVY)
        bg.text(xl, yc + 0.1, name, fontsize=12, va="center")
        bg.text(xl, yc - 0.12, sub, fontsize=10.5, color=GRAY, va="center")
        bg.add_patch(Rectangle((x0, yc - 0.02), 100 * sc, 0.22, fc=TRACK, ec="none", zorder=2))
        if kind == "both":      # navy up to what one render round names alone, coral for what the oracle adds
            bar(bg, x0, yc - 0.02, v * sc, 0.22, CORAL)
            bar(bg, x0, yc - 0.02, split[0] * sc, 0.22, NAVY)
            bg.add_patch(Rectangle((x0 + 0.06, yc - 0.02), split[0] * sc - 0.06, 0.22, fc=NAVY, ec="none", zorder=3.1))
        else:
            bar(bg, x0, yc - 0.02, v * sc, 0.22, col)
        bg.text(x0 + v * sc + 0.13, yc + 0.09, lab, fontsize=13, weight="bold", color=INK if col == NAVY else col, va="center")
        bg.add_patch(Rectangle((x0, yc - 0.16), max(ctl * sc, 0.025), 0.07, fc=SLATE, ec="none", zorder=3))
        bg.text(x0 + max(ctl * sc, 0.025) + 0.1, yc - 0.125, cl, fontsize=10, color=GRAY, va="center")


def legend(fig, bg, c, xr, items):
    """Right-aligned swatch legend on the header line. items: (label, color, swatch height)."""
    y = c[1] + c[3] - 0.46; x = xr; r = fig.canvas.get_renderer(); inv = bg.transData.inverted()
    for lab, col, h in reversed(items):
        t = bg.text(x, y, lab, fontsize=10.5, color=GRAY, va="center", ha="right")
        x = inv.transform(t.get_window_extent(r))[0][0] - 0.08
        bar(bg, x - 0.3, y - h / 2, 0.3, h, col)
        x -= 0.3 + 0.26


def community_cmp():
    six, twelve = data()
    W = 10.0; pitch = 0.53; top_h = 1.08; bot = 0.24; gap = 0.22
    h1 = 5.7; h2 = top_h + len(six) * pitch + bot; h3 = top_h + len(twelve) * pitch + bot
    H = PAD + h1 + gap + h2 + gap + h3 + PAD
    y3 = PAD; y2 = y3 + h3 + gap; y1 = y2 + h2 + gap
    fig, bg, cards = canvas(W, H, [(PAD, y1, W - 2 * PAD, h1), (PAD, y2, W - 2 * PAD, h2), (PAD, y3, W - 2 * PAD, h3)])
    xl = PAD + 0.4; x0 = 4.75; xr = W - PAD - 0.4
    header(bg, cards[0], *COMM_TITLE)
    community_plot(axes_in(fig, 1.25, y1 + 0.9, 8.05, 3.6))
    header(bg, cards[1], "Compared with rendering", f"the same {N} LoRAs; at least 1 of 6 answers graded correct")
    legend(fig, bg, cards[1], xr, [("oracle", CORAL, 0.12), ("render and caption", NAVY, 0.12), ("mismatched-label baseline", SLATE, 0.07)])
    bar_rows(bg, cards[1], six, xl, x0, xr, top_h, pitch)
    header(bg, cards[2], "12 answers per LoRA", f"the same {N} LoRAs; at least 1 of 12 answers graded correct")
    bar_rows(bg, cards[2], twelve, xl, x0, xr, top_h, pitch)
    save(fig, "community_cmp")


if __name__ == "__main__":
    community_cmp()
