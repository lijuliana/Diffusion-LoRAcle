"""Judge Run MX's answers (design note 2026-12-09, notes/redesign_v2.md): one reader trained on concepts and nouns.

Answers: results/mx/<reader>/answers_<stage>_<set>.json (copied from the share), 6 per item (3 wordings x 2 samples).
Readers s0, s1, s2 (seeds) and shuf (label-shuffled control); stages zs (zero-shot) and ft (after fine-tuning on v1's 423).
Sets: v1test (92), v1family (237), ho_rand (480), ho_cat (166). Controls per evaluation: the shuffled reader on the same
items and stage, and the cross-LoRA swap (each item's answers judged against another item's truth).

    ANTHROPIC_API_KEY=... python scripts/judge_mx.py [--dry] [--limit N] [--sets ...] [--stages zs,ft] [--swap-readers s0,s1,s2]
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL
from judge_rescore_dec8 import subject

R = Path("results")
MX = R / "mx"
SEEDS = ["s0", "s1", "s2"]


def load(reader, stage, s):
    f = MX / reader / f"answers_{stage}_{s}.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    W = d["wordings"]
    return {r["key"]: {"truth": r["truth"], "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]} for r in d["records"]}


def swap(m, s, seed=0):
    key = subject if s.startswith("v1") else (lambda x: x)
    mp = derangement([r["truth"] for r in m.values()], seed, key=key)
    return {k: {"truth": mp[r["truth"]], "answers": r["answers"]} for k, r in m.items()}


def verdicts(J, m):
    return {k: [bool(J.verdict(m[k]["truth"], p, t)) for p, t in m[k]["answers"]] for k in sorted(m)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets", default="v1test,v1family,ho_rand,ho_cat")
    ap.add_argument("--stages", default="zs,ft")
    ap.add_argument("--ft-sets", default="v1test,v1family,ho_rand,ho_cat", help="sets judged for the fine-tuned readers")
    ap.add_argument("--swap-readers", default="s0,s1,s2")
    a = ap.parse_args()
    plan = []                                         # (name, main recs, {control name: recs})
    for stage in a.stages.split(","):
        sets = a.sets.split(",") if stage == "zs" else a.ft_sets.split(",")
        for s in sets:
            shuf = load("shuf", stage, s)
            for rd in SEEDS:
                m = load(rd, stage, s)
                if m is None:
                    continue
                ctl = {}
                if shuf is not None:
                    ctl["shuffled_reader"] = {k: shuf[k] for k in m if k in shuf}
                if rd in a.swap_readers.split(","):
                    ctl["cross_lora_swap"] = swap(m, s)
                plan.append((f"mx_{stage}_{s}__{rd}", m, ctl))
            if shuf is not None:
                plan.append((f"mx_{stage}_{s}__shuf", shuf, {"cross_lora_swap": swap(shuf, s)}))
    items = []
    for _, m, ctl in plan:
        for rr in [m] + list(ctl.values()):
            for r in rr.values():
                items += [(r["truth"], p, t) for p, t in r["answers"]]
    uniq = list({item_key(DEFAULT_MODEL, *x): x for x in items}.values())
    J = None if a.dry else Judge(R / "judge/cache_mx.jsonl")
    cached = 0 if J is None else sum(item_key(DEFAULT_MODEL, *x) in J.cache for x in uniq)
    print(f"{len(plan)} evaluations, {len(items)} judgments, {len(uniq)} unique, {cached} cached; "
          f"about ${0.00046 * (len(uniq) - cached):.2f} at the earlier rate")
    if a.dry:
        return
    if a.limit:
        J.run(uniq[: a.limit])
        print(f"tiny batch: {J.usage['calls']} calls, ${J.cost():.4f}, ${J.cost() / max(1, J.usage['calls']):.6f} per call")
        return
    J.run(uniq)
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    out = []
    for n, m, ctl in plan:
        sm = summarize(verdicts(J, m))
        cs = {c: summarize(verdicts(J, r)) for c, r in ctl.items() if len(r) == len(m)}
        rule = pass_rule(sm, cs) if cs else None
        out.append({"set": n, "n": sm["n"], "k": 6, "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"],
                    "controls": {c: {"any": v["any"], "per_answer": v["per_answer"]} for c, v in cs.items()}, "rule": rule})
        cstr = " ".join(f"{c}={100 * v['any']:.1f}%" for c, v in cs.items())
        print(f"{n:34s} n={sm['n']:4d} any6={100 * sm['any']:5.1f}% per={100 * sm['per_answer']:5.1f}% {cstr} "
              + (f"p={rule['p']:.2g} pass={rule['pass']}" if rule else ""))
    tag = a.stages.replace(",", "_")
    json.dump(out, open(MX / f"judged_mx_{tag}.json", "w"), indent=1, default=str)
    with open(MX / f"judged_mx_{tag}_rows.jsonl", "w") as f:
        for n, m, _ in plan:
            v = verdicts(J, m)
            for k in sorted(m):
                f.write(json.dumps({"set": n, "key": k, "truth": m[k]["truth"], "answers": [t for _, t in m[k]["answers"]], "yes": v[k]}) + "\n")


if __name__ == "__main__":
    main()
