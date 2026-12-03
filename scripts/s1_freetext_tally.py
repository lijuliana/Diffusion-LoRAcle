"""Free-text tallies for the readers decoded on Dec 2, from the graded readouts in results/s1_readout.

The measure for grammar concepts is `exact`: the readout equals the concept's phrase after lowercasing and
collapsing spaces. The grader's own `right` field (from `s1_readout.py grade`) is kept beside it as `lenient`:
it matches the head noun to the nearest of 74 known subjects, so it credits "koala" for "river otter" and
overcounts concepts whose head noun the reader never saw (6, 5, 4 of 42 against 0, 0, 0 exact). Hand-written
concepts only have the lenient grade. Rows of the trained LoRAs are grouped by each fine-tune run's own split
(results/s1_tune/<run>/results.json["split"]). Writes results/s1_readout/tally.json.

    python scripts/s1_freetext_tally.py
"""
import collections, json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RUNS = [("seed0_final", None), ("seed1_final", None), ("seed2_final", None), ("seed0_best", None), ("seed1_best", None),
        ("tune_n50_s0", "C_n50_s0"), ("tune_n100_s0", "C_n100_s0"), ("tune_n200_s0", "C_n200_s0"), ("tune_n200_s1", "C_n200_s1"),
        ("tune_n200_s2", "C_n200_s2"), ("tune_n423_s0", "C_n423_s0"), ("tune_n423_s1", "C_n423_s1"), ("tune_n423_s2", "C_n423_s2"),
        ("tune_init2", "X_init2_n423_s0"), ("tune_scratch_s0", "S_n423_s0")]
GROUPS = {"unseen concept, seen family": ("unused_concept", "heldout_adapter_unused_concept"),
          "new adapter of fine-tuned concept": ("heldout_adapter",), "fine-tune rows": ("train",), "held-out family": ("heldout_family",)}
norm = lambda x: " ".join(x.lower().split())
exact = lambda r: norm(r["readout"]) == norm(r["truth"])
hand = lambda c: not c.startswith("a ") and not c.startswith("an ")
def graded(n): return json.load(open(f"{R}/s1_readout/{n}/graded.json"))
def trained(n): return sorted(graded(n)["v1_trained_product"]["rows"], key=lambda r: r["row"])
full = json.load(open(f"{R}/s1_tune/C_n423_s0/results.json"))["split"]
Z = {s: trained(f"seed{s}_final") for s in (0, 1, 2)}
assert len(full) == len(Z[1]) == 752
fam = {r["truth"] for r, s in zip(Z[1], full) if s == "heldout_family"}
out = {}
for name, run in RUNS:
    g = graded(name); T = trained(name)
    sp = json.load(open(f"{R}/s1_tune/{run}/results.json"))["split"] if run else full
    o = out[name] = {"trained": {}, "gradient": {}}
    for grp, labs in GROUPS.items():
        for kind in ("grammar", "hand-written"):
            idx = [i for i, s in enumerate(sp) if s in labs and hand(T[i]["truth"]) == (kind == "hand-written")]
            if idx:
                o["trained"][f"{grp} / {kind}"] = {"n": len(idx), "exact": sum(exact(T[i]) for i in idx),
                                                   "lenient": sum(bool(T[i]["right"]) for i in idx),
                                                   "zero_shot_exact": [sum(exact(Z[s][i]) for i in idx) for s in (0, 1, 2)],
                                                   "zero_shot_lenient": [sum(bool(Z[s][i]["right"]) for i in idx) for s in (0, 1, 2)]}
    c = collections.Counter(); n = collections.Counter()
    for r in g["v1_gradient"]["rows"]:
        k = ("held-out family" if r["truth"] in fam else "seen family") + (" / hand-written" if hand(r["truth"]) else " / grammar")
        n[k] += 1; c[k] += bool(r["right"]); c[k, "exact"] += exact(r)
    o["gradient"] = {k: {"n": n[k], "exact": c[k, "exact"], "lenient": c[k]} for k in sorted(n)}
json.dump(out, open(f"{R}/s1_readout/tally.json", "w"), indent=1)
for name, o in out.items():
    print(name)
    print("   gradient adapters (exact, lenient, n):", "; ".join(f"{k} {v['exact']}, {v['lenient']}, {v['n']}" for k, v in o["gradient"].items()))
    for k, v in o["trained"].items():
        print(f"   {k:48s} n={v['n']:3d} exact {v['exact']:3d} ({100 * v['exact'] / v['n']:5.1f}%) lenient {v['lenient']:3d} | zero-shot exact, seeds 0,1,2 {v['zero_shot_exact']}"
              f" ({100 * v['zero_shot_exact'][1] / v['n']:4.1f}% seed 1)")
