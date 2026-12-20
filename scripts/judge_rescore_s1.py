"""Judge the 50,000-adapter reader's greedy readouts on v1's 752 trained LoRAs (rescored after the fact).

One greedy readout per LoRA (k = 1), so stricter than LoRAcles' any-of-6.
Splits: results/s1_tune/C_n423_s0/results.json (zero-shot seeds) and each fine-tune run's own split.
Control: cross-LoRA swap within the same split (labels compared on their subject, before the comma,
colour and tone words removed). No label-shuffled reader exists for these readouts.

    ANTHROPIC_API_KEY=... python scripts/judge_rescore_s1.py [--dry] [--limit N] [--family-tune]
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL, mcnemar_exact
from judge_rescore_dec8 import subject

R = Path("results")
Q = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."
SEEDS = ["seed0_final", "seed1_final", "seed2_final"]
TUNE = [("tune_n50_s0", "C_n50_s0"), ("tune_n100_s0", "C_n100_s0"), ("tune_n200_s0", "C_n200_s0"), ("tune_n200_s1", "C_n200_s1"),
        ("tune_n200_s2", "C_n200_s2"), ("tune_n423_s0", "C_n423_s0"), ("tune_n423_s1", "C_n423_s1"), ("tune_n423_s2", "C_n423_s2"),
        ("tune_init2", "X_init2_n423_s0"), ("tune_scratch_s0", "S_n423_s0")]


def rows(name):
    return sorted(json.load(open(R / f"s1_readout/{name}/graded.json"))["v1_trained_product"]["rows"], key=lambda r: r["row"])


def recs(T, idx):
    return {T[i]["name"]: {"truth": T[i]["truth"], "answers": [(Q, T[i]["readout"])]} for i in idx}


def swap(m, seed=0):
    mp = derangement([r["truth"] for r in m.values()], seed, key=subject)
    return {k: {"truth": mp[r["truth"]], "answers": r["answers"]} for k, r in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--family-tune", action="store_true", help="also judge the held-out-family split for fine-tune runs")
    a = ap.parse_args()
    full = json.load(open(R / "s1_tune/C_n423_s0/results.json"))["split"]
    plan = []
    for s in SEEDS:
        T = rows(s)
        assert len(T) == 752
        for split, labs in [("test_92", {"heldout_adapter"}), ("family_237", {"heldout_family"}), ("train_423", {"train"}), ("all_752", None)]:
            idx = [i for i, x in enumerate(full) if labs is None or x in labs]
            plan.append((f"s1_{split}__{s}", recs(T, idx)))
    for name, run in TUNE:
        T = rows(name)
        sp = json.load(open(R / f"s1_tune/{run}/results.json"))["split"]
        splits = [("same_concept_heldout", {"heldout_adapter"})] + ([("family_237", {"heldout_family"})] if a.family_tune else [])
        for split, labs in splits:
            idx = [i for i, x in enumerate(sp) if x in labs]
            plan.append((f"s1tune_{split}__{name}", recs(T, idx)))
    plan = [(n, m, swap(m)) for n, m in plan]
    items = []
    for n, m, sw in plan:
        for rr in (m, sw):
            for r in rr.values():
                items += [(r["truth"], p, t) for p, t in r["answers"]]
    uniq = list({item_key(DEFAULT_MODEL, *x): x for x in items}.values())
    print(f"{len(plan)} evaluations, {len(items)} judgments, {len(uniq)} unique")
    if a.dry:
        return
    J = Judge(R / "judge/cache.jsonl")
    if a.limit:
        uniq = uniq[: a.limit]
        J.run(uniq)
        print(f"tiny batch: {J.usage['calls']} calls, ${J.cost():.4f}, ${J.cost()/max(1,J.usage['calls']):.6f} per call")
        return
    J.run(uniq)
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    out, rows_out = [], []
    for n, m, sw in plan:
        keys = sorted(m)
        vm = {k: [bool(J.verdict(m[k]["truth"], p, t)) for p, t in m[k]["answers"]] for k in keys}
        vs = {k: [bool(J.verdict(sw[k]["truth"], p, t)) for p, t in sw[k]["answers"]] for k in keys}
        sm, ss = summarize(vm), summarize(vs)
        rule = pass_rule(sm, {"cross_lora_swap": ss})
        out.append({"set": n, "note": "rescored after the fact; one greedy answer per LoRA, so stricter than LoRAcles' any-of-6",
                    "n": sm["n"], "k": 1, "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"],
                    "controls": {"cross_lora_swap": {"any": ss["any"], "per_answer": ss["per_answer"]}}, "rule": rule})
        for k in keys:
            rows_out.append({"set": n, "lora": k, "truth": m[k]["truth"], "readout": m[k]["answers"][0][1], "yes": vm[k][0],
                             "swap_truth": sw[k]["truth"], "swap_yes": vs[k][0]})
        print(f"{n:48s} n={sm['n']:4d} judged={100*sm['any']:5.1f}% swap={100*ss['any']:4.1f}% p={rule['p']:.2g} pass={rule['pass']}")
    with open(R / "judge/s1_readout.jsonl", "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    S = R / "judge/summary.json"
    old = json.load(open(S)) if S.exists() else []
    names = {x["set"] for x in out}
    json.dump([x for x in old if x["set"] not in names] + out, open(S, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
