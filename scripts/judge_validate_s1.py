"""Planted check of the judge on v1 concept labels (style phrases): exact, subject right / style wrong,
style right / subject wrong, unrelated label. Rates are reported; only exact (>= 90% yes) and unrelated (<= 10% yes) are bars."""
import json, random, re, sys
sys.path.insert(0, "scripts")
from judge_free_text import Judge
from judge_rescore_dec8 import subject
Q = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."
rows = json.load(open("results/s1_readout/seed0_final/graded.json"))["v1_trained_product"]["rows"]
labels = sorted({r["truth"] for r in rows})
gram = [l for l in labels if "," in l]; cur = [l for l in labels if "," not in l]
rng = random.Random(0)
G = rng.sample(gram, 30); C = rng.sample(cur, min(15, len(cur)))
items, meta = [], []
def style(l): return l.split(",", 1)[1].strip()
def head_words(l):
    h = l.split(",")[0]; s = subject(l); return h, s
for l in G:
    h, s = head_words(l)
    other = next(x for x in rng.sample(gram, len(gram)) if subject(x) != s and style(x) != style(l))
    items += [(l, Q, l), (l, Q, f"a {s}, in oil paint on canvas"), (l, Q, h.replace(s, subject(other)) + ", " + style(l)), (l, Q, other)]
    meta += ["exact", "subject_right_style_wrong", "style_right_subject_wrong", "unrelated"]
for l in C:
    other = next(x for x in rng.sample(cur, len(cur)) if not set(x.split()) & set(l.split()))
    items += [(l, Q, l), (l, Q, other)]; meta += ["exact", "unrelated"]
j = Judge("results/judge/cache.jsonl"); j.run(items)
out = {}
for it, m in zip(items, meta): out.setdefault(m, []).append(bool(j.verdict(*it)))
print(json.dumps({k: f"{sum(v)}/{len(v)}" for k, v in out.items()}), f"cost ${j.cost():.3f}")
