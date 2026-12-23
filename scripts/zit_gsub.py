"""Nested whole-concept subsets of the gradient-adapter training rows (Run A, design note 2026-12-22, notes/redesign_v2.md).

  python scripts/zit_gsub.py            -> results/zit/grad_list_c25.json, grad_list_c50.json, grad_sub_report.json

results/zit/grad_list.json holds 19,400 training rows and, last, the 500 held-out rows that choose the gradient-only
checkpoint. A concept is a style-and-character concept (all of its draws) or a noun (all of its rows). Within each kind
(style, photo look, character, clothing, scene, noun) the concepts are put in one seeded random order; the 25% set is the
first quarter of that order and the 50% set the first half, so the 25% set is inside the 50% set and the mix of kinds
is that of the full list. Rows keep the order of the full list. The same 500 held-out rows stay last in every list.
"""
import json, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

Z = Path("results/zit")
SEED, HELD = 20261222, 500


def concept(key):
    if key.startswith("sc_"):
        return key.split("__")[0]
    return "n:" + re.match(r"n_[a-z]+__(.+)__\d+$", key).group(1)


def main():
    G = json.load(open(Z / "grad_list.json"))
    train, held = G[:-HELD], G[-HELD:]
    by_kind = defaultdict(set)
    for r in train:
        by_kind[r["kind"]].add(concept(r["key"]))
    keep = {25: set(), 50: set()}
    rep = {"seed": SEED, "full": {"rows": len(train), "concepts": sum(len(v) for v in by_kind.values())}, "by_kind": {}}
    for ki, kind in enumerate(sorted(by_kind)):
        ids = sorted(by_kind[kind])
        order = [ids[i] for i in np.random.default_rng([SEED, ki]).permutation(len(ids))]
        n25, n50 = round(0.25 * len(ids)), round(0.5 * len(ids))
        keep[25] |= set(order[:n25]); keep[50] |= set(order[:n50])
        rep["by_kind"][kind] = {"concepts": len(ids), "c25": n25, "c50": n50}
    assert keep[25] <= keep[50]
    for pct in (25, 50):
        rows = [r for r in train if concept(r["key"]) in keep[pct]]
        assert not ({concept(r["key"]) for r in rows} & {concept(r["key"]) for r in held})
        json.dump(rows + held, open(Z / f"grad_list_c{pct}.json", "w"))
        rep[f"c{pct}"] = {"rows": len(rows), "concepts": len(keep[pct]), "fraction_of_rows": len(rows) / len(train), "rows_by_kind": dict(Counter(r["kind"] for r in rows))}
    rep["full"]["rows_by_kind"] = dict(Counter(r["kind"] for r in train))
    json.dump(rep, open(Z / "grad_sub_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
