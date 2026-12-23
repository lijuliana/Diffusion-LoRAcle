"""Figure 9: community LoRAs. Card 1: training-size plot. Card 2: the 86 LoRAs whose concept rendering names only with the card's
trigger words, read without the trigger by the oracle (5 seeds), the oracle trained on real LoRAs only (5 seeds) and by a fresh render round (round 3). Rows recomputed from judged files.
Run: .venv/bin/python results/figs_v2/make_community_gated.py -> post_plots/community_gated.png"""
import glob, json
import numpy as np
from make_community_cmp import (ORACLE, Z, ROOT, PAD, CORAL, NAVY, SLATE, COMM_TITLE, axes_in, bar_rows, canvas, community_plot, header, legend, save)

K = json.load(open(ROOT / "results/zit_base/gated_keys.json")); n = len(K)
def hits(name):
    f = [p for p in glob.glob(str(Z / f"judged_{name}*rows.jsonl")) if "full" not in p]; assert len(f) == 1, f
    d = {r["key"]: r for r in map(json.loads, open(f[0]))}
    return sum(any(d[k]["yes"]) for k in K), sum(any(d[k]["swap_yes"]) for k in K)
o = [hits(s + "_test") for s in ORACLE]; q = [hits(f"rx_all_s{i}_test") for i in range(5)]; r = hits("bl_render3"); print(n, o, q, r)
pc = lambda x: 100 * x / n
def orow(name, o, kind="oracle"):
    m = np.mean([a for a, _ in o]); b = max(b for _, b in o)
    return (name, "5 seeds: " + ", ".join(str(a) for a, _ in o) + f" of {n}", pc(m), f"{pc(m):.0f}%", pc(b), f"{pc(b):.1f}%", kind)
rows = [orow("Oracle", o), orow("Oracle, real LoRAs only", q, "real"),
        ("Render and caption", f"{r[0]} of {n}", pc(r[0]), f"{pc(r[0]):.0f}%", pc(r[1]), f"{pc(r[1]):.1f}%", "render")]
W, h1, gap, top, pitch, bot = 10.0, 5.7, 0.22, 1.12, 0.55, 0.24
h2 = top + len(rows) * pitch + bot; H = 2 * PAD + h1 + gap + h2; y1 = PAD + h2 + gap
fig, bg, c = canvas(W, H, [(PAD, y1, W - 2 * PAD, h1), (PAD, PAD, W - 2 * PAD, h2)])
header(bg, c[0], *COMM_TITLE); community_plot(axes_in(fig, 1.25, y1 + 0.9, 8.05, 3.6))
header(bg, c[1], "Read without the trigger", f"{n} of the 394 LoRAs, which rendering names only with the trigger")
legend(fig, bg, c[1], W - PAD - 0.4, [("mismatched-label baseline", SLATE, 0.07)])
bar_rows(bg, c[1], rows, PAD + 0.4, 4.0, W - PAD - 0.4, top, pitch)
save(fig, "community_gated")
