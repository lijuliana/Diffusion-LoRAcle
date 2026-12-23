"""Rows for the Z-Image-Turbo gradient mint (design note 2026-12-20 12:45 UTC and its amendments, notes/redesign_v2.md).

    python scripts/zit_rows.py --list results/sc_list/zit.json --out results/zit/mint_rows.json [--draws 3] [--nouns 2000]
    python scripts/zit_rows.py --list results/sc_list/master.json --out PILOT.json --pilot 2      # 2 concepts per kind, 1 draw, a render check

A row: key, label (what the reader is trained to write), alt (other wordings), caps[4], tgt[4], trig, kind, concept, draw, split.
The mint takes one gradient of || base(x_t, "trig, cap") - stopgrad base(x_t, tgt) ||^2 over 4 captions x 2 noise levels.
The concept is held fixed over the 4 pairs and one other thing varies (the klein style-and-character mint's frames and word lists):
  art style or medium   cap "SUBJECT"                  tgt "a/an PHRASE of SUBJECT"
  photographic look     cap "a photograph of SUBJECT"  tgt "a photograph of SUBJECT, PHRASE"
  invented character    cap "SITUATION"                tgt "PHRASE, SITUATION"
  clothing              cap "WEARER PLACE"             tgt "WEARER PLACE wearing PHRASE"
  scene                 cap "VIEW"                     tgt "PHRASE, VIEW"
Draw d of a concept is labelled with wording d. Concepts marked heldout in the list keep that mark (never trained on).
Nouns: a random 2,000 rows of the klein noun mint's list (cap, "cap, PHRASE"), without nouns whose words all occur in one
test or validation label of the split.
"""
import argparse, json, random, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sc_mint import SUBJECTS, SITUATIONS, WEARERS, PLACES, VIEWS, article

ROOT = Path(__file__).resolve().parents[1]
CONS = "bcdfghjklmnpqrstvwxz"


def pairs(kind, phrase, rng, n=4):
    if kind == "style":
        return [(s, f"{article(phrase)} of {s}") for s in rng.sample(SUBJECTS, n)]
    if kind == "photo_look":
        return [(f"a photograph of {s}", f"a photograph of {s}, {phrase}") for s in rng.sample(SUBJECTS, n)]
    if kind == "character":
        return [(s, f"{phrase}, {s}") for s in rng.sample(SITUATIONS, n)]
    if kind == "clothing":
        return [(f"{w} {p}", f"{w} {p} wearing {phrase}") for w, p in zip(rng.sample(WEARERS, n), rng.sample(PLACES, n))]
    if kind == "scene":
        return [(v, f"{phrase}, {v}") for v in rng.sample(VIEWS, n)]
    raise ValueError(kind)


def toks(s):
    return {t[:-1] if t.endswith("s") and len(t) > 3 else t for t in re.findall(r"[a-z]+", s.lower())}


ap = argparse.ArgumentParser()
ap.add_argument("--list", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--draws", type=int, default=3)
ap.add_argument("--nouns", type=int, default=2000)
ap.add_argument("--pilot", type=int, default=0)
a = ap.parse_args()
L = json.loads(a.list.read_text())
if a.pilot:
    rng = random.Random(5)
    L = [r for k in ("style", "photo_look", "character", "clothing", "scene") for r in rng.sample([x for x in L if x["kind"] == k], a.pilot)]
out = []
for r in L:
    for d in range(1 if a.pilot else a.draws):
        rng = random.Random(f"zit|{r['id']}|{d}")
        pr = pairs(r["kind"], r["phrase"], rng)
        w = r["wordings"]
        out.append({"key": f"{r['id']}__d{d}", "concept": r["id"], "draw": d, "kind": "sc_" + r["kind"], "label": w[d % len(w)],
                    "alt": [x for i, x in enumerate(w) if i != d % len(w)], "phrase": r["phrase"], "caps": [c for c, _ in pr], "tgt": [t for _, t in pr],
                    "trig": "".join(rng.choice(CONS) for _ in range(3)), "split": r.get("split", "train")})
n_sc = len(out)
dropped = 0
if a.nouns and not a.pilot:
    sp = json.loads((ROOT / "results/zit/zit_split.json").read_text())
    held = [toks(sp["labels"][k]["label"]) for k in sp["test"] + sp["val"]]
    N = [r for r in json.loads((ROOT / "results/zit/noun_rows_klein.json").read_text()) if r.get("role") == "train"]
    close = {c for c in {r["content"] for r in N} if any(toks(c) <= h for h in held)}
    dropped = len(close)
    N = [r for r in N if r["content"] not in close]
    for r in random.Random(20261220).sample(N, a.nouns):
        out.append({"key": r["key"], "concept": "noun_" + r["content"].replace(" ", "_"), "draw": int(r["key"].rsplit("__", 1)[1]), "kind": "noun", "label": r["phrase"], "alt": [],
                    "phrase": r["phrase"], "caps": r["caps"], "tgt": [f"{c}, {r['phrase']}" for c in r["caps"]], "trig": r["trig"], "split": "train"})
    print(f"nouns: {dropped} nouns left out because every word of the noun occurs in one test or validation label: {sorted(close)[:30]}")
assert len({r["key"] for r in out}) == len(out)
a.out.write_text(json.dumps(out, indent=0))
print(f"{len(out)} rows: {n_sc} style-and-character ({dict(Counter(r['kind'] for r in out))}), held-out rows {sum(r['split'] == 'heldout' for r in out)}")
seen = set()
for r in out:
    if r["kind"] not in seen:
        seen.add(r["kind"])
        print(f"  {r['kind']:14s} label {r['label']!r}\n      student: {r['trig']}, {r['caps'][0]}\n      teacher: {r['tgt'][0]}")
