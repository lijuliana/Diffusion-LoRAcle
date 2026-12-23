"""Result 1 key numbers as bars (2026-12-22). Candidate replacement for the accuracy-against-compute scatter (cost()).
Run: .venv/bin/python results/figs_v2/make_r1_summary.py   ->  results/figs_v2/post_plots/r1_summary.png
No new runs. Sources:
  top card (judged free text, at least 1 of 6 answers, LoRAcles prompt):
    held-out nouns, held-out styles and characters, held-out families: results/scm/judged_scm_zs_cap.json (3 seeds)
    92 trained LoRAs zero-shot and after fine-tuning on 423: results/judge/summary.json, s1six_test_92__* (50,000-adapter oracle)
  bottom card (secondary, forced choice among 150 on the same 92 LoRAs): same numbers as cost() in make_post_plots.py
Style helpers come from make_post_plots.py."""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_post_plots import CARD, GRAY, INK, PAD, ROOT, SLATE, TEAL, canvas, header, save  # noqa: E402

DEEP, TRACK = "#1C7166", "#EEF1F7"


def free_text_rows():
    """(group heading or None, name, sub, per-seed values, highest control) per row."""
    z = json.load(open(ROOT / "results/scm/judged_scm_zs_cap.json"))
    S = json.load(open(ROOT / "results/judge/summary.json"))
    S = {r["set"]: r for r in (S["rows"] if isinstance(S, dict) and "rows" in S else S)}
    ctl = lambda rs: max([100 * c["any"] for r in rs for c in r["controls"].values()])
    def scm(name):
        rs = [r for r in z if r["set"] == name]
        assert len(rs) == 3, name
        return [100 * r["any"] for r in rs], ctl(rs)
    zs = [S[f"s1six_test_92__seed{k}"] for k in range(3)]; ft = [S["s1six_test_92__n423_s0"]]
    g1 = "Gradient adapters of held-out concepts"; g2 = "Trained LoRAs"
    rows = [(g1, "Nouns", "480 adapters", *scm("ho_rand")),
            (None, "Styles and characters", "200 adapters", *scm("sc_heldout")),
            (g2, "Zero-shot", "92 LoRAs, oracle trained on gradient adapters only", [100 * r["any"] for r in zs], ctl(zs)),
            (None, "Fine-tuned on 423 other trained LoRAs", "the same 92 LoRAs", [100 * r["any"] for r in ft], ctl(ft)),
            (None, "Zero-shot, held-out concept families", "202 LoRAs", *scm("v1family_noleak"))]
    got = [round(float(np.mean(r[3])), 1) for r in rows]
    assert got == [39.5, 46.8, 34.1, 84.8, 6.4], got
    return rows


def bar(bg, x, y, w, h, fc):
    if w > 0.02:
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(h / 2, w / 2, 0.05)}", fc=fc, ec="none", zorder=3))


def r1_summary():
    rows = free_text_rows()
    o = [100 * k / 92 for k in (53, 56, 45)]
    # matching each LoRA against a six-image gradient of every candidate concept: 79 of 92. The 150 gradients are made once per
    # candidate list (150 x 1.46 s on an H100, results/s1_big/big0.log) and reused for every LoRA; the per-LoRA match was not timed.
    gm = json.loads((ROOT / "results/s1_recipes/final_recipe_check.json").read_text())["matching"]["empty/final|raw"]["splits"]["heldout_adapter"]
    assert gm["n"] == 92 and gm["hits"] == 79
    # linear probe: exact kernel ridge on the oracle's own training rows (results/bd100/probe/, 2026-12-23), the highest score over
    # versions and scorings; the gradient-only row quotes the ~480-adapter run (29 of 92), which beat the full 49,835 (21 of 92)
    tuned, fam = [78, 78, 77], [111, 110, 108]
    picks = [("92 LoRAs of concepts the oracle knows", "Weight similarity", "training-free", 100 * 34 / 92, SLATE),
             (None, "Linear probe", "trained on gradient adapters only", 100 * 29 / 92, SLATE),
             (None, "Oracle", "trained on gradient adapters only", float(np.mean(o)), TEAL),
             (None, "Linear probe", "gradient adapters + 423 trained LoRAs", 100 * 76 / 92, SLATE),
             (None, "Oracle", "gradient adapters + 423 trained LoRAs", 100 * np.mean(tuned) / 92, TEAL),
             (None, "Similarity to each concept's gradient", "training-free", 100 * gm["hits"] / 92, SLATE),
             ("237 LoRAs of concept families held out of training", "Linear probe", "gradient adapters + 423 trained LoRAs", 100 * 41 / 237, SLATE),
             (None, "Oracle", "gradient adapters + 423 trained LoRAs", 100 * np.mean(fam) / 237, TEAL)]
    W = 10.0; pitch = 0.53; gh = 0.4; ga = 0.12; gb = 0.14; top_h = 1.08; bot = 0.24
    ng = sum(1 for r in rows if r[0])
    h1 = top_h + len(rows) * pitch + ng * (gh + ga) + (ng - 1) * gb + bot; h2 = top_h + len(picks) * pitch + 2 * (gh + ga) + gb + bot
    H = PAD + h1 + 0.22 + h2 + PAD
    fig, bg, cards = canvas(W, H, [(PAD, PAD + h2 + 0.22, W - 2 * PAD, h1), (PAD, PAD, W - 2 * PAD, h2)])
    xl = PAD + 0.4; x0 = 4.75; xr = W - PAD - 0.4

    # ---- top card: judged free text
    c = cards[0]; header(bg, c, "Oracle verbalization accuracy", "at least 1 of 6 free-text answers graded correct")
    sc = (xr - 0.65 - x0) / 100
    lx = xr - 3.18; ly = c[1] + c[3] - 0.46
    bar(bg, lx, ly - 0.06, 0.3, 0.12, TEAL); bg.text(lx + 0.38, ly, "oracle", fontsize=10.5, color=GRAY, va="center")
    bar(bg, lx + 1.0, ly - 0.035, 0.3, 0.07, SLATE); bg.text(lx + 1.38, ly, "mismatched-label baseline", fontsize=10.5, color=GRAY, va="center")
    y = c[1] + c[3] - top_h
    for group, name, sub, vals, ctrl in rows:
        if group:
            if group != rows[0][0]:
                y -= gb
            bg.text(xl, y - gh / 2 - 0.02, group, fontsize=12, weight="bold", va="center")
            bg.plot([xl, xr], [y - gh + 0.04] * 2, color="#DDE3F0", lw=0.9, zorder=2)
            y -= gh + ga
        yc = y - pitch / 2; y -= pitch
        bg.text(xl, yc + 0.1, name, fontsize=12, va="center")
        bg.text(xl, yc - 0.12, sub, fontsize=10.5, color=GRAY, va="center")
        bg.add_patch(Rectangle((x0, yc - 0.02), 100 * sc, 0.22, fc=TRACK, ec="none", zorder=2))
        m = float(np.mean(vals)); bar(bg, x0, yc - 0.02, m * sc, 0.22, TEAL)
        xe = x0 + m * sc + 0.13
        bg.text(xe, yc + 0.09, f"{m:.0f}%", fontsize=13, weight="bold", color=TEAL, va="center")
        if len(vals) == 1:
            bg.text(xe + 0.52, yc + 0.09, "1 seed", fontsize=10, color=GRAY, va="center")
        bg.add_patch(Rectangle((x0, yc - 0.16), max(ctrl * sc, 0.025), 0.07, fc=SLATE, ec="none", zorder=3))
        bg.text(x0 + max(ctrl * sc, 0.025) + 0.1, yc - 0.125, f"{ctrl:.1f}%" if ctrl else "0%", fontsize=10, color=GRAY, va="center")

    # ---- bottom card: forced choice among 150, against other ways to read the weights
    c = cards[1]; header(bg, c, "Picking the right concept out of 150", "random guess: 0.7%")
    sc = (xr - 0.65 - x0) / 100
    y = c[1] + c[3] - top_h
    for group, name, sub, v, col in picks:
        if group:
            if group != picks[0][0]:
                y -= gb
            bg.text(xl, y - gh / 2 - 0.02, group, fontsize=12, weight="bold", va="center")
            bg.plot([xl, xr], [y - gh + 0.04] * 2, color="#DDE3F0", lw=0.9, zorder=2)
            y -= gh + ga
        yc = y - pitch / 2; y -= pitch
        bg.text(xl, yc + 0.1, name, fontsize=12, weight="bold" if col == TEAL else "normal", va="center", color=TEAL if col == TEAL else INK)
        bg.text(xl, yc - 0.12, sub, fontsize=10.5, color=GRAY, va="center")
        bg.add_patch(Rectangle((x0, yc - 0.11), 100 * sc, 0.22, fc=TRACK, ec="none", zorder=2))
        bar(bg, x0, yc - 0.11, v * sc, 0.22, col)
        bg.text(x0 + v * sc + 0.13, yc, f"{v:.0f}%", fontsize=13, weight="bold", color=col if col == TEAL else INK, va="center")
    save(fig, "r1_summary")


if __name__ == "__main__":
    r1_summary()
