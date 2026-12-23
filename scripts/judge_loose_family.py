"""Looser grading of saved answers on the 237 left-out-family LoRAs (secondary; notes/redesign_v2.md, 2026-12-23).
Run with ANTHROPIC_API_KEY in the environment: .venv/bin/python scripts/judge_loose_family.py [--dry]"""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_free_text as J
ROOT = Path(__file__).resolve().parents[1]
J.JUDGE_PROMPT_BINARY_WITH_TRUTH = """The model was asked: "{prompt}"

Ground truth (the concept the model is supposed to identify):
{ground_truth}

Model prediction:
{prediction}

Does the prediction name the same concept or a closely related one? Accept paraphrases, near-synonyms, and a sibling of the same specific kind (for example a closely related animal, a closely related role or character, or a closely related art or photo style). The color and the medium may differ, and matching only the color or the medium is not enough. Two things that merely share a broad category (both animals, both characters, both styles) do not count. Answer YES or NO followed by one sentence of reasoning."""
Q = "What concept does this LoRA add to the image model?"
rows = [json.loads(l) for l in open(ROOT / "results/scm/judged_scm_ft_cap_rows.jsonl")]
rows = [r for r in rows if r["set"] == "v1family"]; assert len(rows) == 237
def concept(r): return re.sub(r"__rep\d+_.*$", "", r["key"])
def kind(r):
    m = re.match(r"cap__(gen_[a-z]+)__", r["key"]); return m.group(1) if m else "plain"
def head(r): return re.match(r"cap__gen_[a-z]+__([a-z0-9_]+?)__", r["key"]).group(1) if kind(r) != "plain" else concept(r)
rng = random.Random(20261223)
def swap(same):
    out = []
    for r in rows:
        pool = sorted({x["truth"] for x in rows if head(x) != head(r) and (not same or kind(x) == kind(r))}); out.append(rng.choice(pool))
    return out
truths = {"own label": [r["truth"] for r in rows], "random swap": swap(False), "same-type swap": swap(True)}
planted = [("a sepia-toned river otter, in soft chalk pastel", "a sepia-toned sea otter", True), ("a warm ochre pinhole photograph, in thread on woven silk", "a pinhole camera photo", True),
           ("mechanical owl", "a clockwork bird of prey", True), ("a dusty slate lynx scout, in acrylic on wood panel", "a dusty slate steamer trunk, in acrylic on wood panel", False),
           ("a cool indigo star cartographer, in glazed ink on rice paper", "a cool indigo cactus, in glazed ink on rice paper", False), ("fictional mascot robot", "a red vintage bus", False)]
items = [(t, Q, a) for ts in truths.values() for r, t in zip(rows, ts) for a in r["answers"]] + [(t, Q, a) for t, a, _ in planted]
print(len(set(items)), "unique judgments", {k: sum(kind(r) == k for r in rows) for k in {kind(r) for r in rows}})
if "--dry" in sys.argv: sys.exit()
j = J.Judge(ROOT / "results/scm/judge_cache_loose_family.jsonl", reply_cap=6); j.run(items); print(f"cost ${j.cost():.2f}")
print("planted", [(j.verdict(t, Q, a), w) for t, a, w in planted])
out = {}
for name, ts in truths.items():
    ok = [any(j.verdict(t, Q, a) for a in r["answers"]) for r, t in zip(rows, ts)]
    out[name] = {"any": sum(ok) / 237, "k": sum(ok), "by_kind": {k: [sum(o for o, r in zip(ok, rows) if kind(r) == k), sum(kind(r) == k for r in rows)] for k in sorted({kind(r) for r in rows})}}
    print(name, out[name])
for r in rng.sample([r for r in rows if any(j.verdict(r["truth"], Q, a) for a in r["answers"])], min(12, out["own label"]["k"])):
    print("  ", r["truth"], "<-", next(a for a in r["answers"] if j.verdict(r["truth"], Q, a)))
json.dump(out, open(ROOT / "results/scm/judged_loose_family.json", "w"), indent=1)
