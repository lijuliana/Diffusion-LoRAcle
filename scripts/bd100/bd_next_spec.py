"""PREPARED, NOT LAUNCHED (2026-12-23): the full set with a trainable lora_A. Twins of the 100-LoRA run's slots: same concept, trigger, rank, learning rate, seed; only lora_A's start differs.
Test: 48 (36 objects, 12 scenes), drawn at random within object / scene x rank. Left out of the test: slots whose old twin did not fire, the 5 exact-label slots, the 3 pilot slots.
Fine-tune (stage 2 only): the other firing slots. -> results/bd100/next_spec.json"""
import json, random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

O = Path(__file__).resolve().parents[2] / "results/bd100"
J = lambda p: json.loads(Path(p).read_text())
R = sorted((J(f) for f in (O / "res").glob("bd*.json")), key=lambda r: r["slot"])
assert len(R) == 100
EXACT, PILOT = {3, 4, 6, 9, 18}, {1, 11, 2}
fire = [r for r in R if r["fires"]]
pool = [r for r in fire if r["slot"] not in EXACT | PILOT]
rng = random.Random(20261223)
test = []
for kind, n in (("object", 36), ("scene", 12)):
    g = defaultdict(list)
    for r in pool:
        if r["concept_kind"] == kind:
            g[r["rank"]].append(r)
    N = sum(map(len, g.values()))
    q = {k: n * len(v) / N for k, v in g.items()}
    c = {k: int(x) for k, x in q.items()}
    for k in sorted(q, key=lambda k: c[k] - q[k])[: n - sum(c.values())]:
        c[k] += 1
    for k in sorted(g):
        test += rng.sample(g[k], c[k])
ids = {r["slot"] for r in test}
ft = [r for r in fire if r["slot"] not in ids]


def row(r):
    return {k: r[k] for k in ("slot", "concept_kind", "kind", "trigger", "rank", "lr", "seed", "steps")} | {"payload": r["concept"]["payload"], "noun": r["concept"]["noun"], "old_twin_on": r["on"]}


out = dict(seed=20261223, init="default", test=[row(r) for r in sorted(test, key=lambda r: r["slot"])], finetune=[row(r) for r in ft], quiet_prompts="as bd_spec.json")
(O / "next_spec.json").write_text(json.dumps(out, indent=1))
no = lambda S: {r["concept"]["noun"] for r in S if r["concept"]["noun"]}
print("pool", len(pool), "| test", len(test), "| fine-tune", len(ft), "| shared nouns", no(test) & no(ft), "| distinct test concepts", len({r["concept"]["payload"] for r in test}))
for t, S in (("test", test), ("fine-tune", ft)):
    print(t, "rank", Counter(r["rank"] for r in S), "lr", Counter(r["lr"] for r in S), "trigger", Counter(r["kind"] for r in S))
    print("   ", ", ".join(r["concept"]["noun"] or r["concept"]["payload"] for r in S))
# hits needed when the control is at 0: 15 points, and the paired exact test two-sided at 0.01 (8 of 8)
for n in (24, 32, 40, 48, 60):
    need = max(8, -(-15 * n // 100))
    tail = lambda p: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(need, n + 1))
    print(n, "needs", need, "hits; chance of that at a true rate of", {f"{round(100 * p)}%": round(tail(p), 2) for p in (.15, .2, .25, .3, .4)}, "| expected to fire:", round(n * .93, 1))
