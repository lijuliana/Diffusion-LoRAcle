"""Kill-first check B0 (design note 2026-12-20 12:45 UTC, notes/redesign_v2.md): concept list for gradient adapters of
v1's 50 held-out-family concepts, 3 draws each, in the 50,000 set's format (s1_adapters.py make).

    python scripts/b0_concepts.py --v1 V1.json --loras LORAS.json --out results/b0/b0_concepts.json

Draw 0 is the record of v1.json unchanged (same key, subjects and seeds as the stored `final_v1` adapters). Draws 1 and 2
take 6 of the 12 pool subjects in a seeded random order, as the 50,000 set's second draw of a grammar concept does, under
the key KEY@d1 / KEY@d2 (the key seeds the render and the noise). 24 concepts of seen families (draw 0) are added as a
check that the pipeline reads what the readers were trained to read; they are not part of the verdict.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1_adapters import seed_of
from ditloracle.mint import imageset as I
from ditloracle.mint import taxonomy as T

ap = argparse.ArgumentParser()
ap.add_argument("--v1", type=Path, required=True)
ap.add_argument("--loras", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
v1 = json.loads(a.v1.read_text())
fam = {r["truth"] for r in json.loads(a.loras.read_text()) if r["split"] == "heldout_family"}
held = [c for c in v1 if c["label"] in fam]
seen = [c for c in v1 if c["label"] not in fam]
assert len(held) == 50 and len(seen) == 100, (len(held), len(seen))
pool = list(I.SUBJECT_POOL)
rows = []
for c in held:
    assert c["subjects"] == pool[:6]
    rows.append(dict(c, concept=c["key"], draw=0, set="heldout_family"))
    seed = T.concept_by_key(c["key"]).prompt_seed
    assert c["pos"] == [seed.format(s) if "{}" in seed else seed for s in c["subjects"]], c["key"]
    for d in (1, 2):
        subs = random.Random(seed_of("b0", c["key"], d)).sample(pool, 6)
        rows.append(dict(c, key=f"{c['key']}@d{d}", concept=c["key"], draw=d, set="heldout_family", subjects=subs,
                         pos=[seed.format(s) if "{}" in seed else seed for s in subs]))
ref = random.Random(20261220).sample(sorted(seen, key=lambda c: c["key"]), 24)
rows += [dict(c, concept=c["key"], draw=0, set="seen_family_check") for c in ref]
assert len({r["key"] for r in rows}) == len(rows) == 174
a.out.write_text(json.dumps(rows, indent=0))
print(len(rows), "rows;", sum(r["set"] == "heldout_family" for r in rows), "held-out-family,", len(ref), "seen-family check")
for r in rows[:3] + rows[-2:]:
    print(" ", r["key"], "|", r["label"], "|", r["pos"][0])
