"""The held-out-concept read list for Z-Image-Turbo (Run C part 2, design note 2026-12-22, notes/redesign_v2.md).

  python scripts/zit_heldc.py MINT_ROWS.json     -> results/zit/heldc_list.json

One gradient adapter (draw 0) for each of the 200 held-out concepts of results/sc_list/zit.json. `in_validation` marks the
concepts whose draw 0 is among the 500 rows that chose every gradient-only checkpoint (never trained on); the others
were never touched by any reader.
"""
import json, sys
from pathlib import Path

Z = Path("results/zit")


def main():
    mint = {r["key"]: r for r in json.load(open(sys.argv[1]))}
    C = [c for c in json.load(open("results/sc_list/zit.json")) if c["split"] == "heldout"]
    G = json.load(open(Z / "grad_list.json"))
    val = {r["key"] for r in G[-500:]}
    train = {r["key"].split("__")[0] for r in G[:-500]}
    rows = []
    for c in C:
        k = f"{c['id']}__d0"
        m = mint[k]
        assert m["concept"] == c["id"] and m["split"] == "heldout" and c["id"] not in train and m["label"] == c["wordings"][0]
        rows.append({"key": k, "concept": c["id"], "kind": c["kind"], "theme": c["theme"], "label": m["label"], "in_validation": k in val})
    json.dump(rows, open(Z / "heldc_list.json", "w"), indent=0)
    print(len(rows), "concepts;", sum(r["in_validation"] for r in rows), "in the validation rows,", sum(not r["in_validation"] for r in rows), "untouched")


if __name__ == "__main__":
    main()
