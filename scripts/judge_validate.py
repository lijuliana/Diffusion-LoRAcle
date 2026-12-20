"""Validate the free-text judge on planted answers (exact, synonym, near miss, unrelated, vague)."""
import csv, json, random, sys, time
sys.path.insert(0, "scripts")
from judge_free_text import Judge
W = "These are the directions of an adapter for an image model. What object does the adapter add to the image? Answer with the object only."
COL = ["red", "blue", "green", "yellow", "white", "black", "orange", "purple"]
rows = list(csv.DictReader(open("results/judge/planted_validation.tsv"), delimiter="\t"))
items, meta = [], []
for i, r in enumerate(rows):
    c = COL[i % len(COL)]
    for kind, word in [("exact", r["noun"]), ("synonym", r["synonym"]), ("near_miss", r["near_miss"]),
                       ("unrelated", r["unrelated"]), ("vague", "object")]:
        items.append((r["noun"], W, f"a large {c} {word} in the foreground")); meta.append(kind)
n = int(sys.argv[1]) if len(sys.argv) > 1 else len(items)
rng = random.Random(0); idx = list(range(len(items))); rng.shuffle(idx); idx = sorted(idx[:n])
j = Judge("results/judge/cache.jsonl")
t0 = time.time(); j.run([items[i] for i in idx]); dt = time.time() - t0
out = {}
for i in idx:
    v = j.verdict(*items[i]); out.setdefault(meta[i], []).append(v)
res = {k: {"n": len(v), "yes_rate": sum(bool(x) for x in v) / len(v)} for k, v in out.items()}
print(json.dumps({"n_items": len(idx), "seconds": round(dt), "new_calls": j.usage["calls"],
                  "in_tok": j.usage["input_tokens"], "out_tok": j.usage["output_tokens"],
                  "cost_usd": round(j.cost(), 4), "rates": res}, indent=1))
