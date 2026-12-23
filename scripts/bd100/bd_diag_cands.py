"""Rows for the diagnosis mint (local): one fresh gradient adapter per concept of the 100-LoRA set and two per older phrase, in the noun mint's form.
Captions from the pool of the existing rows, trigger strings that no LoRA, spec or earlier test uses (the training rows' own strings cover every three-consonant string, so those may repeat). -> results/bd100/diag_cands.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
RES, REF = Path(sys.argv[1]), Path(sys.argv[2]); O = Path("results/bd100"); J = lambda p: json.loads(Path(p).read_text())
C = J(REF / "cands_mn.json"); rng = np.random.default_rng(20261224); pool = sorted({c for r in C for c in r["caps"]}); assert len(pool) == 80, len(pool)
R = sorted((J(f) for f in glob.glob(str(RES / "bd*.json"))), key=lambda r: r["slot"]); assert len(R) == 100 and len({r["concept"]["payload"] for r in R}) == 100, len(R)
used = set(re.findall(r"\b[a-z]{3}\b", json.dumps(J(O / "bd_spec.json")) + (REF / "tt_spec.json").read_text() + (REF / "tt_assign.json").read_text() + (REF / "items.json").read_text())) | set((REF / "test_trigs.txt").read_text().split())
CONS = sorted({ch for r in C for ch in r["trig"]}); assert not set(CONS) & set("aeiou")
def trig():
    while True:
        t = "".join(rng.choice(CONS, 3))
        if t not in used: used.add(t); return t
ph = {}
for r in C:
    if r["role"] == "train": ph.setdefault(r["phrase"].lower(), []).append(r["src"] + "/" + r["key"])
nouns = {r["content"].lower() for r in C if r["role"] == "train"}; old = {}
for r in C:
    if r["role"] == "test": old.setdefault(r["phrase"], []).append(r["key"])
def row(key, phrase, **k): return dict(key=key, phrase=phrase, caps=[pool[i] for i in rng.choice(80, 4, replace=False)], trig=trig(), **k)
rows = []
for r in R:
    c = r["concept"]; e = ph.get(c["payload"].lower(), [])
    rows.append(row(f"dg__{r['name']}", c["payload"], cell="known", name=r["name"], kind=c["kind"], noun=c["noun"], fires=r["fires"], exact_phrase_rows=e, noun_in_pretraining=bool(c["noun"] and c["noun"].lower() in nouns)))
older = sorted({x["label"] for x in J(O / "older_items.json")}); assert len(older) == 16 and all(len(old[p]) == 2 for p in older) and not [p for p in older if p.lower() in ph]
for p in older:
    for d in range(2): rows.append(row(f"dg__old_{re.sub(r'[^a-z]+', '_', p.lower())[:40]}__{d}", p, cell="heldout", draw=d, existing=old[p][d]))
assert len({r["key"] for r in rows}) == len(rows) == 132 and len({r["trig"] for r in rows}) == 132
ob = [r for r in rows if r["cell"] == "known" and r["kind"] == "object"]; assert all(r["noun_in_pretraining"] for r in ob), [r["phrase"] for r in ob if not r["noun_in_pretraining"]]
(O / "diag_cands.json").write_text(json.dumps(rows, indent=1))
print(len(rows), "rows | objects", len(ob), "firing", sum(r["fires"] for r in ob), "exact phrase", sum(bool(r["exact_phrase_rows"]) for r in ob), "| scenes", 100 - len(ob), "| not firing", [(r["name"], r["phrase"]) for r in rows if r.get("fires") is False])
