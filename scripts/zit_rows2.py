"""Rows for part 1 of the larger Z-Image-Turbo mint (decision of 2026-12-22 11:40 UTC, notes/redesign_v2.md).

  python scripts/zit_rows2.py      -> results/zit/mint_rows_p1.json, mint_p1_report.json

Everything the existing lists still hold, in the row format and with the prompt frames of scripts/zit_rows.py:
  - the style-and-character concepts of the master list that are neither in results/sc_list/zit.json nor excluded as close to a
    Z-Image test or validation label: 3 draws each;
  - the klein noun list's training nouns that no Turbo reader has used and that are not contained in a test or validation
    label: their 3 rows each.
Rows are in one seeded random order, so every shard has the same mix and a partial mint is a fair sample.
"""
import importlib.util, json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sc_mint import SUBJECTS, SITUATIONS, WEARERS, PLACES, VIEWS, article  # noqa: F401  (used by the frames below)

# pairs() and toks() are taken from zit_rows.py's source (that file runs on import), so the frames cannot drift apart
src = (ROOT / "scripts/zit_rows.py").read_text()
ns = dict(SUBJECTS=SUBJECTS, SITUATIONS=SITUATIONS, WEARERS=WEARERS, PLACES=PLACES, VIEWS=VIEWS, article=article, re=re)
exec(src[src.index("def pairs("):src.index("ap = argparse")], ns)
pairs, toks = ns["pairs"], ns["toks"]
CONS = "bcdfghjklmnpqrstvwxz"


def sc_rows(L, draws=3):
    out = []
    for r in L:
        for d in range(draws):
            rng = random.Random(f"zit|{r['id']}|{d}")
            pr, w = pairs(r["kind"], r["phrase"], rng), r["wordings"]
            out.append({"key": f"{r['id']}__d{d}", "concept": r["id"], "draw": d, "kind": "sc_" + r["kind"], "label": w[d % len(w)],
                        "alt": [x for i, x in enumerate(w) if i != d % len(w)], "phrase": r["phrase"], "caps": [c for c, _ in pr], "tgt": [t for _, t in pr],
                        "trig": "".join(rng.choice(CONS) for _ in range(3)), "split": "train"})
    return out


def noun_rows(N):
    return [{"key": r["key"], "concept": "noun_" + r["content"].replace(" ", "_"), "draw": int(r["key"].rsplit("__", 1)[1]), "kind": "noun", "label": r["phrase"], "alt": [],
             "phrase": r["phrase"], "caps": r["caps"], "tgt": [f"{c}, {r['phrase']}" for c in r["caps"]], "trig": r["trig"], "split": "train"} for r in N]


def main():
    J = lambda p: json.loads((ROOT / p).read_text())
    old = J("results/zit/mint_rows.json")
    # the builder must reproduce the rows already minted
    zit = J("results/sc_list/zit.json")
    again = {r["key"]: r for r in sc_rows(zit)}
    for r in old:
        if r["kind"] != "noun":
            q = again[r["key"]]
            assert all(q[f] == r[f] for f in ("label", "alt", "caps", "tgt", "trig")), r["key"]
    used, gone = {c["id"] for c in zit}, {c["id"] for c in J("results/sc_list/zit_removed.json")}
    left = [c for c in J("results/sc_list/master.json") if c["id"] not in used | gone]
    sp = J("results/zit/zit_split.json")
    held = [toks(sp["labels"][k]["label"]) for k in sp["test"] + sp["val"]]
    N = [r for r in J("results/zit/noun_rows_klein.json") if r.get("role") == "train"]
    close = {c for c in {r["content"] for r in N} if any(toks(c) <= h for h in held)}
    was = {r["concept"] for r in old if r["kind"] == "noun"}
    new = [r for r in N if r["content"] not in close and "noun_" + r["content"].replace(" ", "_") not in was]
    rows = sc_rows(left) + noun_rows(new)
    keys = [r["key"] for r in rows]
    assert len(set(keys)) == len(keys) and not set(keys) & {r["key"] for r in old}
    random.Random(20261222).shuffle(rows)
    (ROOT / "results/zit/mint_rows_p1.json").write_text(json.dumps(rows, indent=0))
    rep = {"rows": len(rows), "sc_concepts": len(left), "nouns": len({r["content"] for r in new}), "by_kind": Counter(r["kind"] for r in rows)}
    (ROOT / "results/zit/mint_p1_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), "| rebuilt rows of the first mint match:", sum(r["kind"] != "noun" for r in old))


if __name__ == "__main__":
    main()
