"""Judge the two runs approved 2026-12-23 (design: notes/redesign_v2.md, "Two more seeds ... full vocabulary").

  python scripts/judge_fv.py seeds [--dry]     run 1: the fine-tuned 50,000-adapter oracle, seeds 0 to 2, on the 92 and the 237 (results/fv/out1)
  python scripts/judge_fv.py vocab [--dry]     run 2: the full-vocabulary oracle, 3 seeds and the shuffled oracle (results/fv/out)
LoRAcles' judge prompt, any of 6 and per answer. The 92 of run 1 use the full reply, as the 85% did; everything else the reply cut at 6
tokens. Counted read of run 2: the 237 after the fine-tune, every seed against the shuffled oracle and the swap. To save money the other
reads have fewer controls (the 92 after the fine-tune: shuffled oracle only; zero-shot reads: none), and the held-out nouns and styles are
judged on a seeded 160 of 480 and 100 of 200 and compared with the earlier oracle on the same items. ANTHROPIC_API_KEY in the environment; --dry needs no key.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import judge_scm as JS
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL
from judge_rescore_dec8 import subject

R = Path("results"); RATE = {"full": 0.00058, "cap": 0.000264}
CACHE = {"full": R / "judge/cache.jsonl", "cap": R / "scm/judge_cache_scm_cap.jsonl"}


PART = {"ho_rand": 160, "sc_heldout": 100}                    # seeded subsets of the 480 and the 200
BEFORE = {}                                                    # the style-and-character oracle on the same items: set -> seed -> key -> any of 6
for _l in open(R / "scm/judged_scm_zs_cap_rows.jsonl"):
    _r = json.loads(_l); BEFORE.setdefault(_r["set"], {}).setdefault(_r["reader"], {})[_r["key"]] = any(_r["yes"])


def swap(m):
    mp = derangement([r["truth"] for r in m.values()], 0, key=subject)
    return {k: dict(r, truth=mp[r["truth"]]) for k, r in m.items()}


def read(f, split=None):
    if not f.exists():
        return None
    d = json.loads(f.read_text()); W = d["wordings"]
    m = {r.get("name") or r["key"]: {"truth": r["truth"], "concept": r.get("concept"), "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]}
         for r in d["records"] if split is None or r["split"] == split}
    assert all(len(r["answers"]) == 6 for r in m.values()), f
    return m


def plan_seeds():
    out = []
    for s in (0, 1, 2):
        d = R / "fv/out1"
        a = read(R / "s1_six/n423_s0/answers.json" if s == 0 else d / f"n423_s{s}/answers.json", "heldout_adapter")
        b = read(d / ("n423_s0_family" if s == 0 else f"n423_s{s}") / "answers.json", "heldout_family")
        for name, m, n, how in (("the 92", a, 92, "full"), ("the 237", b, 237, "cap")):
            assert m is not None and len(m) == n, (name, s)
            out.append((name, f"s{s}", m, {"cross_lora_swap": swap(m)} if n == 92 or s == 0 else {}, how))
    return out


def plan_vocab(root):
    out = []
    size = {"v1family": 237, "v1test": 92, "ho_rand": 480, "sc_heldout": 200}
    for stage, s in (("ft", "v1family"), ("ft", "v1test"), ("zs", "v1family"), ("zs", "v1test"), ("zs", "ho_rand"), ("zs", "sc_heldout")):
        sh = read(root / "shuf" / f"answers_{stage}_{s}.json")
        for rd in ("s0", "s1", "s2"):
            m = read(root / rd / f"answers_{stage}_{s}.json")
            if m is None:
                print("missing:", rd, stage, s); continue
            assert len(m) == size[s], (rd, stage, s, len(m))
            ctl = {}
            if s in PART:
                keep = set(random.Random(20261223).sample(sorted(BEFORE[s]["s0"]), PART[s])); m = {k: m[k] for k in m if k in keep}; assert len(m) == PART[s]
            if s == "sc_heldout":
                L = JS.concepts()
                for r in m.values(): r["truth"] = JS.full_truth(L[r["concept"]])
            if stage == "ft" and sh: ctl["shuffled_oracle"] = sh
            if (stage, s) == ("ft", "v1family"): ctl["cross_lora_swap"] = swap(m)
            out.append((f"{stage} {s}", rd, m, ctl, "cap"))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run", choices=["seeds", "vocab"]); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--root", type=Path, default=R / "fv/out"); a = ap.parse_args()
    plan = plan_seeds() if a.run == "seeds" else plan_vocab(a.root); todo, total = {"full": {}, "cap": {}}, 0
    have = {h: {json.loads(l)["k"] for l in open(f)} if f.exists() else set() for h, f in CACHE.items()}
    for _, _, m, ctl, how in plan:
        for rr in [m] + list(ctl.values()):
            for r in rr.values():
                for p, t in r["answers"]:
                    k = item_key(DEFAULT_MODEL, r["truth"], p, t); todo[how][k] = (r["truth"], p, t)
    for h in todo:
        new = sum(k not in have[h] for k in todo[h]); total += RATE[h] * new; print(f"{h} reply: {len(todo[h])} judgments, {new} new, about ${RATE[h] * new:.2f}")
    print(f"{len(plan)} reads, about ${total:.2f} in all")
    if a.dry: return
    J = {h: Judge(CACHE[h], reply_cap=6 if h == "cap" else None) for h in todo if todo[h]}
    for h in J: J[h].run(list(todo[h].values()))
    print(f"cost ${sum(j.cost() for j in J.values()):.2f}"); out, rows = [], []
    for name, rd, m, ctl, how in plan:
        V = lambda x: {k: [bool(J[how].verdict(r["truth"], p, t)) for p, t in r["answers"]] for k, r in x.items()}
        v = V(m); sm = summarize(v); cv = {c: V(x) for c, x in ctl.items()}; cs = {c: summarize(x) for c, x in cv.items()}; rule = pass_rule(sm, cs) if cs else None
        row = {"set": name, "oracle": rd, "n": sm["n"], "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"], "controls": {c: {"any": x["any"], "per_answer": x["per_answer"]} for c, x in cs.items()}, "rule": rule}
        if name.endswith("v1family") or name == "the 237":
            nl = [k for k in m if not any(w in m[k]["truth"] for w in JS.LEAK)]; row["without_leaked_subjects"] = {"n": len(nl), "any": sum(any(v[k]) for k in nl) / len(nl)}
        out.append(row); print(f"{name:14s} {rd} n={sm['n']:3d} any of 6 {100 * sm['any']:5.1f}%  per answer {100 * sm['per_answer']:5.1f}%  " + "  ".join(f"{c} {100 * x['any']:.1f}%" for c, x in cs.items())
              + (f"  p={rule['p']:.2g} pass={rule['pass']}" if rule else "") + (f"  | without leaked subjects {100 * row['without_leaked_subjects']['any']:.1f}% of {row['without_leaked_subjects']['n']}" if "without_leaked_subjects" in row else ""))
        rows += [{"set": name, "oracle": rd, "key": k, "truth": m[k]["truth"], "answers": [t for _, t in m[k]["answers"]], "yes": v[k]} for k in sorted(m)]
    if a.run == "vocab":
        for s in ("v1family", "v1test", "ho_rand", "sc_heldout"):
            new = [r for r in out if r["set"] == f"zs {s}"]; b = {rd: BEFORE[s][rd] for rd in ("s0", "s1", "s2")}; ks = {k for r in rows if r["set"] == f"zs {s}" for k in [r["key"]]}
            old = [sum(b[rd][k] for k in ks) / len(ks) for rd in b]; x, y = sum(r["any"] for r in new) / max(1, len(new)), sum(old) / 3
            print(f"zero-shot {s}, same {len(ks)} items, mean of seeds: {100 * x:.1f}% now, {100 * y:.1f}% before the added vocabulary" + (" -> GOT WORSE by more than 5 points" if s in PART and x < y - 0.05 else ""))
        c = [r for r in out if r["set"] == "ft v1family"]; k = sum(r["rule"]["pass"] for r in c); full = len(c) == 3 and all(len(r["controls"]) == 2 for r in c)
        print(f"COUNTED READ, the 237 after the fine-tune: {k} of {len(c)} seeds pass -> " + (("PASSES" if k >= 2 else "FAILS") if full else "incomplete: a seed or a control is missing"))
    (R / f"fv/judged_{a.run}.json").write_text(json.dumps(out, indent=1, default=str)); (R / f"fv/judged_{a.run}_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
