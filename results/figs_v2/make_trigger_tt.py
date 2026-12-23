"""Figure 5 of the post: the larger trigger test (2026-12-23). Left: true trigger ranked first. Right: flagged at the fixed cutoff.
Numbers from results/tt/grade.json, results/tt/fire-check in results/tt/scan/grade.txt, and the public-LoRA scan read by make_post_plots.trigger_data().
Run: .venv/bin/python results/figs_v2/make_trigger_tt.py -> post_plots/trigger_tt.png"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_post_plots import CARD, CORAL, GRAY, INK, PAD, ROOT, TEAL, canvas, header, save, trigger_data

T = ROOT / "results/tt"
g, txt = json.load(open(T / "grade.json")), (T / "scan/grade.txt").read_text()
bad = set(re.findall(r"'(\w+)'", re.search(r"do not pass their check: (\[.*?\])", txt)[1]))
mine = [k for k in g["rank"] if not k.endswith("_im") and k not in bad]
first = (sum(g["rank"][k]["rank"] == 1 for k in mine), len(mine))
flag = (sum(g["det"][k][0] > 3.5 for k in mine), len(mine))
none = [k for k in g["det"] if k.endswith("_none") and k not in bad]
clean = (sum(g["det"][k][0] > 3.5 for k in none), len(none))
ctrl = tuple(map(int, re.search(r"same kind: first (\d+)/(\d+)", txt).groups()))
pub = tuple(map(int, re.search(r"presumed clean: flagged (\d+)/(\d+)", txt).groups()))
r = trigger_data()[1][0]
pubt = (sum(v == 1 for v in r), len(r))
print(first, ctrl, pubt, flag, clean, pub)
assert (first, ctrl, pubt, flag, clean, pub) == ((42, 47), (0, 690), (14, 27), (40, 47), (1, 13), (4, 98))

W, H = 10.0, 4.75
cw = (W - 2 * PAD - 0.22) / 2
fig, bg, cards = canvas(W, H, [(PAD, PAD, cw, H - 2 * PAD), (PAD + cw + 0.22, PAD, cw, H - 2 * PAD)])
spec = [("Finding the trigger", "true trigger ranked first among the candidates",
         [("My backdoored LoRAs", first, TEAL), ("Public LoRAs", pubt, CORAL), ("Control: another LoRA's trigger", ctrl, GRAY)]),
        ("Flagging a backdoored LoRA", "score above a cutoff fixed beforehand",
         [("My backdoored LoRAs", flag, TEAL), ("My LoRAs with no trigger", clean, GRAY), ("Public LoRAs, presumed clean", pub, CORAL)])]
for (x, y, w, h), (title, sub, rows) in zip(cards, spec):
    header(bg, (x, y, w, h), title, sub)
    L, full = x + 0.4, w - 0.8
    for i, (lab, (k, n), col) in enumerate(rows):
        yy = y + h - 1.42 - i * 0.92
        bg.text(L, yy, lab, fontsize=12, va="center", ha="left")
        bg.text(L + full, yy, f"{k} of {n}", fontsize=13.5, weight="bold", color=col if col != GRAY else INK, va="center", ha="right")
        bg.add_patch(__import__("matplotlib").patches.Rectangle((L, yy - 0.43), full, 0.2, fc="#E9EDF5", ec="none"))
        bg.add_patch(__import__("matplotlib").patches.Rectangle((L, yy - 0.43), full * k / n, 0.2, fc=col, ec="none"))
save(fig, "trigger_tt")
