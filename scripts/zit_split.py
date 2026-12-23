"""Split of the Z-Image-Turbo community LoRAs by author (amended design, notes of 2026-12-20 13:50 UTC).

  python zit_split.py --records DIR_OF_CONVERTER_RECORDS [--out results/zit/zit_split.json]

Pool: LoRAs that the labeller kept and the converter read (readable, block linears present).
Content LoRAs = kept labels whose kind is not utility. Authors are (source, author name).
Test 400 and validation 250 content LoRAs, at most 3 per author, authors drawn in a fixed random order (seed 20261220)
from those with at most 10 content LoRAs in the pool; larger authors always train. No author on two sides; the rest of a
held-out author's content LoRAs are unused. Utility LoRAs of held-out authors are read apart; those of training authors train.
`train_order` is one fixed random order of the training LoRAs; N = 300 and N = 1,000 are its prefixes.
`val_gate` = the first 200 validation LoRAs (gate A2 reads them); the other 50 choose the checkpoint at the gate.
"""
import argparse, collections, hashlib, json
from pathlib import Path

import numpy as np

SEED, N_TEST, N_VAL, CAP, MAX_AUTHOR = 20261220, 400, 250, 3, 10
ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--records", type=Path, required=True)
ap.add_argument("--out", type=Path, default=ROOT / "results/zit/zit_split.json")
a = ap.parse_args()
assert not a.out.exists(), f"{a.out} exists: the split is drawn once"

rows = json.loads((ROOT / "results/zit/zit_list.json").read_text())
lab = json.loads((ROOT / "results/zit/zit_labels.json").read_text())
rec = {}
for f in a.records.glob("*.json"):
    r = json.loads(f.read_text())
    rec[r["key"]] = r
usable = lambda k: k in rec and rec[k].get("readable") and rec[k].get("main_layer_modules", 0) > 0     # the reader reads the 30 main blocks
auth = lambda r: f"{r['source']}:{r.get('author') or 'unknown_' + r['key']}"

pool = [r for r in rows if lab.get(r["key"], {}).get("keep") and usable(r["key"])]
content = [r for r in pool if lab[r["key"]]["kind"] != "utility"]
utility = [r for r in pool if lab[r["key"]]["kind"] == "utility"]
by = collections.defaultdict(list)
for r in content:
    by[auth(r)].append(r["key"])
rng = np.random.default_rng(SEED)
authors = sorted(by)
authors = [authors[i] for i in rng.permutation(len(authors))]
side, test, val, unused = {}, [], [], []
for au in authors:
    if len(by[au]) > MAX_AUTHOR or (len(test) >= N_TEST and len(val) >= N_VAL):
        continue
    ks = [by[au][i] for i in rng.permutation(len(by[au]))]
    dest, cap, name = (test, N_TEST, "test") if len(test) < N_TEST else (val, N_VAL, "val")
    k = min(CAP, len(ks), cap - len(dest))
    dest += ks[:k]; unused += ks[k:]; side[au] = name
assert len(test) == N_TEST and len(val) == N_VAL, (len(test), len(val))
train = [r["key"] for r in content if auth(r) not in side] + [r["key"] for r in utility if auth(r) not in side]
train_order = [train[i] for i in np.random.default_rng(SEED + 1).permutation(len(train))]
val = [val[i] for i in np.random.default_rng(SEED + 2).permutation(len(val))]
test = [test[i] for i in np.random.default_rng(SEED + 3).permutation(len(test))]
util_held = {s: [r["key"] for r in utility if side.get(auth(r)) == s] for s in ("test", "val")}
A = {r["key"]: auth(r) for r in pool}
assert not ({A[k] for k in train_order} & {A[k] for k in test + val + unused}) and not ({A[k] for k in test} & {A[k] for k in val})
assert max(collections.Counter(A[k] for k in test).values()) <= CAP and max(collections.Counter(A[k] for k in val).values()) <= CAP
keys = set(train_order) | set(test) | set(val) | set(util_held["test"]) | set(util_held["val"])
kinds = lambda ks: dict(collections.Counter(lab[k]["kind"] for k in ks).most_common())
low = lambda ks: {lab[k]["label"].strip().lower() for k in ks}
report = {
    "seed": SEED, "rule": f"test {N_TEST}, validation {N_VAL}, at most {CAP} per author, held-out authors drawn from those with at most {MAX_AUTHOR} content LoRAs",
    "labelled_kept": sum(1 for r in rows if lab.get(r["key"], {}).get("keep")), "kept_and_converted": len(pool), "content": len(content), "utility": len(utility),
    "authors_content": len(by), "authors_over_10": sum(1 for v in by.values() if len(v) > MAX_AUTHOR), "loras_of_authors_over_10": sum(len(v) for v in by.values() if len(v) > MAX_AUTHOR),
    "train": len(train_order), "train_content": sum(1 for k in train_order if lab[k]["kind"] != "utility"), "train_authors": len({A[k] for k in train_order}),
    "train_top3_authors": collections.Counter(A[k] for k in train_order).most_common(3),
    "test": len(test), "test_authors": len({A[k] for k in test}), "val": len(val), "val_authors": len({A[k] for k in val}), "unused_of_held_out_authors": len(unused),
    "utility_read_apart": {s: len(v) for s, v in util_held.items()},
    "kinds": {"train": kinds(train_order), "test": kinds(test), "val": kinds(val)},
    "test_labels_also_in_train_exact": len(low(test) & low(train_order)), "val_labels_also_in_train_exact": len(low(val) & low(train_order)),
    "distinct_labels": {"train": len(low(train_order)), "test": len(low(test)), "val": len(low(val))},
}
out = {"train_order": train_order, "val": val, "val_gate": val[:200], "val_choice": val[200:], "test": test, "utility_test": util_held["test"], "utility_val": util_held["val"],
       "unused": unused, "author": {k: A[k] for k in sorted(keys | set(unused))},
       "labels": {k: {"label": lab[k]["label"], "alt": lab[k]["alt"], "kind": lab[k]["kind"]} for k in sorted(keys)}, "report": report}
body = json.dumps(out, indent=0)
a.out.write_text(body)
report["sha256"] = hashlib.sha256(body.encode()).hexdigest()
a.out.with_name(a.out.stem + "_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
