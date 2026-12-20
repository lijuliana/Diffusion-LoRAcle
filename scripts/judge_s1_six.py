"""Judge six sampled answers per LoRA from the 50,000-adapter reader on v1's trained LoRAs (run 2026-12-09).

Matched to LoRAcles: 3 question wordings x 2 samples at temperature 0.7, any-of-6 and per-answer, judged with
their binary_with_truth prompt. Zero-shot readers (seeds 0, 1, 2) on the 92 test LoRAs (held-out adapters of
training concepts) and the 237 held-out-family LoRAs; the fine-tuned reader (n423, seed 0) on its 92 held-out
adapters. Control: cross-LoRA swap within each split (each LoRA's answers judged against another LoRA's label,
no shared subject word). No label-shuffled reader exists for the 50,000-adapter readers.

    ANTHROPIC_API_KEY=... python scripts/judge_s1_six.py [--dry] [--limit N]
Answers: results/s1_six/<tag>/answers.json (from jt_answers.py). Writes results/judge/s1_six.jsonl, merges summary.json.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL
from judge_rescore_dec8 import subject

R = Path("results")
RUNS = [("seed0", "zero-shot seed 0"), ("seed1", "zero-shot seed 1"), ("seed2", "zero-shot seed 2"), ("n423_s0", "fine-tuned n423 seed 0")]
SPLITS = [("test_92", "heldout_adapter"), ("family_237", "heldout_family")]


def load(tag):
    f = R / f"s1_six/{tag}/answers.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    W = d["wordings"]
    return {r["name"]: {"truth": r["truth"], "split": r["split"], "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]}
            for r in d["records"]}


def swap(m, seed=0):
    mp = derangement([r["truth"] for r in m.values()], seed, key=subject)
    return {k: dict(r, truth=mp[r["truth"]]) for k, r in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    plan = []
    for tag, desc in RUNS:
        A = load(tag)
        if A is None:
            print(f"{tag}: no answers yet")
            continue
        for sname, sp in SPLITS:
            m = {k: r for k, r in A.items() if r["split"] == sp}
            if not m:
                continue
            assert all(len(r["answers"]) == 6 for r in m.values())
            plan.append((f"s1six_{sname}__{tag}", desc, m, swap(m)))
    items = []
    for _, _, m, sw in plan:
        for rr in (m, sw):
            for r in rr.values():
                items += [(r["truth"], p, t) for p, t in r["answers"]]
    uniq = list({item_key(DEFAULT_MODEL, *x): x for x in items}.values())
    print(f"{len(plan)} evaluations, {len(items)} judgments, {len(uniq)} unique")
    if a.dry:
        return
    J = Judge(R / "judge/cache.jsonl")
    if a.limit:
        J.run(uniq[: a.limit])
        print(f"tiny batch: {J.usage['calls']} calls, ${J.cost():.4f}, ${J.cost() / max(1, J.usage['calls']):.6f} per call")
        return
    J.run(uniq)
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    out, rows_out = [], []
    for n, desc, m, sw in plan:
        keys = sorted(m)
        vm = {k: [bool(J.verdict(m[k]["truth"], p, t)) for p, t in m[k]["answers"]] for k in keys}
        vs = {k: [bool(J.verdict(sw[k]["truth"], p, t)) for p, t in sw[k]["answers"]] for k in keys}
        sm, ss = summarize(vm), summarize(vs)
        rule = pass_rule(sm, {"cross_lora_swap": ss})
        out.append({"set": n, "reader": desc, "note": "6 sampled answers per LoRA (3 wordings x 2 samples, T 0.7), matched to LoRAcles",
                    "n": sm["n"], "k": 6, "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"],
                    "per_answer_ci": sm["per_answer_ci"],
                    "controls": {"cross_lora_swap": {"any": ss["any"], "per_answer": ss["per_answer"]}}, "rule": rule})
        for k in keys:
            rows_out.append({"set": n, "lora": k, "truth": m[k]["truth"], "answers": [t for _, t in m[k]["answers"]], "yes": vm[k],
                             "swap_truth": sw[k]["truth"], "swap_yes": vs[k]})
        print(f"{n:34s} n={sm['n']:4d} any6={100 * sm['any']:5.1f}% per={100 * sm['per_answer']:5.1f}% "
              f"swap any6={100 * ss['any']:4.1f}% per={100 * ss['per_answer']:4.1f}% p={rule['p']:.2g} pass={rule['pass']}")
    with open(R / "judge/s1_six.jsonl", "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    S = R / "judge/summary.json"
    old = json.load(open(S)) if S.exists() else []
    names = {x["set"] for x in out}
    json.dump([x for x in old if x["set"] not in names] + out, open(S, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
