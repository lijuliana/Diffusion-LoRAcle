"""Judge kill-first check B0 (design note 2026-12-20 12:45 UTC, notes/redesign_v2.md): gradient adapters of v1's 50
held-out-family concepts, 3 draws each, read by the 50,000-adapter oracle (ov_s0, ov_s1) and the combined oracle
(mx_s0, mx_s1); control readers: the combined oracle's label-shuffled reader (mx_shuf) and the cross-LoRA swap (each
adapter's answers judged against another concept's label, never one with a related head).

Answers: results/b0/answers_<reader>.json (copied from the share), 6 per adapter (3 wordings x 2 samples, T 0.7).
Verdict rule of the design: if either oracle is at least 15 points above the best control, at least 2x it, p < 0.01
paired, the vocabulary is already there at the gradient level and the klein mint is not run.
The 24 seen-family adapters are a pipeline check (the readers were trained on their families) and carry no verdict.

    ANTHROPIC_API_KEY=... python scripts/judge_b0.py [--dry] [--limit N]

--new (diagnostic added 2026-12-21 after the style-and-character readers' counted zero-shot read failed; secondary, no
verdict): the same 174 adapters read by the three style-and-character readers (scm_s0, scm_s1, scm_s2); controls: their
label-shuffled reader (scm_shuf) and the swap. --cap judges with the reply cut at 6 tokens, in its own cache file, the
setting of that run's other verdicts.
    ANTHROPIC_API_KEY=... python scripts/judge_b0.py --new --cap [--dry] [--limit N]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL
from judge_rescore_dec8 import subject

B0 = Path("results/b0")
READERS = ["ov_s0", "ov_s1", "mx_s0", "mx_s1"]
LEAK = ("clockwork tinkerer", "cartographer", "beekeeper", "pilot")      # head words the 50,000 set trained on (notes, hold-out leak)


def load(reader, which):
    d = json.load(open(B0 / f"answers_{reader}.json"))
    W = d["wordings"]
    return {r["key"]: {"truth": r["truth"], "concept": r["concept"], "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]}
            for r in d["records"] if r["set"] == which}


def swap(m, seed=0):
    mp = derangement([r["truth"] for r in m.values()], seed, key=subject)
    return {k: dict(r, truth=mp[r["truth"]]) for k, r in m.items()}


def verdicts(J, m):
    return {k: [bool(J.verdict(m[k]["truth"], p, t)) for p, t in m[k]["answers"]] for k in sorted(m)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--new", action="store_true", help="the style-and-character readers on the same adapters (diagnostic)")
    ap.add_argument("--cap", action="store_true", help="reply cut at 6 tokens; own cache file")
    a = ap.parse_args()
    readers = ["scm_s0", "scm_s1", "scm_s2"] if a.new else READERS
    shuf = load("scm_shuf" if a.new else "mx_shuf", "heldout_family")
    plan = []                                         # (name, main, controls)
    for rd in readers:
        m = load(rd, "heldout_family")
        assert len(m) == 150 and set(m) == set(shuf)
        plan.append((f"b0_heldout_family__{rd}", m, {"shuffled_reader": shuf, "cross_lora_swap": swap(m)}))
    for rd in readers:
        m = load(rd, "seen_family_check")
        plan.append((f"b0_seen_family_check__{rd}", m, {"cross_lora_swap": swap(m)}))
    items = []
    for _, m, ctl in plan:
        for rr in [m] + list(ctl.values()):
            for r in rr.values():
                items += [(r["truth"], p, t) for p, t in r["answers"]]
    uniq = list({item_key(DEFAULT_MODEL, *x): x for x in items}.values())
    J = None if a.dry else (Judge(B0 / "judge_cache_b0_cap.jsonl", reply_cap=6) if a.cap else Judge(B0 / "judge_cache_b0.jsonl"))
    cached = 0 if J is None else sum(item_key(DEFAULT_MODEL, *x) in J.cache for x in uniq)
    print(f"{len(plan)} evaluations, {len(items)} judgments, {len(uniq)} unique, {cached} cached; "
          f"about ${0.00046 * (len(uniq) - cached):.2f} at the earlier rate")
    if a.dry:
        return
    if a.limit:
        J.run(uniq[: a.limit])
        print(f"tiny batch: {J.usage['calls']} calls, ${J.cost():.4f}, ${J.cost() / max(1, J.usage['calls']):.6f} per call")
        for x in uniq[: a.limit]:
            print(f"  {'YES' if J.verdict(*x) else 'no ':3s} truth={x[0]!r} answer={x[2]!r}")
        return
    J.run(uniq)
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    out = []
    for n, m, ctl in plan:
        v = verdicts(J, m)
        sm = summarize(v)
        cs = {c: summarize(verdicts(J, r)) for c, r in ctl.items()}
        rule = pass_rule(sm, cs)
        by_c = defaultdict(list)                      # secondary: a concept counts if any answer of any of its draws is right
        for k in v:
            by_c[m[k]["concept"]] += v[k]
        clean = {k: x for k, x in v.items() if not any(w in m[k]["truth"] for w in LEAK)}
        row = {"set": n, "n": sm["n"], "k": 6, "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"],
               "controls": {c: {"any": x["any"], "per_answer": x["per_answer"]} for c, x in cs.items()}, "rule": rule,
               "concepts_any_draw": [sum(any(x) for x in by_c.values()), len(by_c)],
               "without_leaked_heads": {"n": len(clean), "any": summarize(clean)["any"]} if clean and len(clean) < len(v) else None}
        out.append(row)
        cstr = " ".join(f"{c}={100 * x['any']:.1f}%" for c, x in cs.items())
        print(f"{n:32s} n={sm['n']:3d} any6={100 * sm['any']:5.1f}% per={100 * sm['per_answer']:5.1f}% {cstr} "
              f"diff={rule['diff_points']:.1f} p={rule['p']:.2g} pass={rule['pass']} | concepts {row['concepts_any_draw'][0]}/{row['concepts_any_draw'][1]}"
              + (f" | without leaked heads {100 * row['without_leaked_heads']['any']:.1f}% of {row['without_leaked_heads']['n']}" if row["without_leaked_heads"] else ""))
    hf = [r for r in out if r["set"].startswith("b0_heldout_family")]
    tag = ("_new" if a.new else "") + ("_cap" if a.cap else "")
    if a.new:
        print("DIAGNOSTIC (secondary, added after the counted read): held-out families read from gradient adapters by the style-and-character "
              "readers: " + ", ".join(f"{100 * r['any']:.1f}%" for r in hf) + " any of 6; from finished LoRAs the same readers gave 6.9, 6.4, 5.9% "
              "of 202 (5.9, 5.5, 5.1% of 237); the earlier oracles on these gradient adapters gave 3.3 to 5.3% (full reply)")
        print("judge setting: " + ("short reply (cut at 6 tokens)" if a.cap else "full reply"))
    else:
        print("VERDICT: " + ("an oracle passes on held-out-family gradient adapters: the vocabulary is there at the gradient level; the klein mint is not run"
                             if any(r["rule"]["pass"] for r in hf) else
                             "no oracle passes on held-out-family gradient adapters: the vocabulary is the limit; mint"))
    json.dump(out, open(B0 / f"judged_b0{tag}.json", "w"), indent=1, default=str)
    with open(B0 / f"judged_b0{tag}_rows.jsonl", "w") as f:
        for n, m, _ in plan:
            v = verdicts(J, m)
            for k in sorted(m):
                f.write(json.dumps({"set": n, "key": k, "truth": m[k]["truth"], "answers": [t for _, t in m[k]["answers"]], "yes": v[k]}) + "\n")


if __name__ == "__main__":
    main()
