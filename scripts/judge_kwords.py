"""Judge the linear probe that answers in words (design note 2026-12-23, notes/redesign_v2.md) against the oracle on the same items.

  python scripts/judge_kwords.py --dry        # counts, cost, vocabulary overlap; reads no verdict and prints no answer
  python scripts/judge_kwords.py --selftest   # the whole analysis on made-up answers with a string-match judge, no calls
  python scripts/judge_kwords.py              # ANTHROPIC_API_KEY in the environment

Answers: results/kwords/{big,combined}/answers.json (scripts/kwords/kwords.py). Truth texts, questions and reply setting per set as the
oracle's: full reply for the 92 and the 237 (cache results/judge/cache.jsonl), short reply for the 200 and the 480 (results/scm/judge_cache_scm_cap.jsonl).
Controls on a fixed random 100 items per set (all 92 of the 92): cross-LoRA swap and the shuffled-label probe.
Writes results/kwords/judged.json and judged_rows.jsonl."""
import argparse, json, random, re, sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL
from judge_rescore_dec8 import subject
import judge_scm as SC

R = Path("results")
K = R / "kwords"
N_CTL = 100
norm = lambda t: re.sub(r"^(a|an|the) ", "", " ".join(t.lower().split()))
# set, version, folder, short reply, description
RUNS = [("test_92", "gradients", "big", False, "92 held-out LoRAs, no LoRAs in training"),
        ("test_92", "with_423", "big", False, "92 held-out LoRAs, with LoRAs in training"),
        ("family_237", "gradients", "big", False, "237 LoRAs of left-out families, no LoRAs in training"),
        ("family_237", "with_423", "big", False, "237 LoRAs of left-out families, with LoRAs in training"),
        ("sc_heldout", "combined", "combined", True, "200 held-out styles and characters, gradient adapters"),
        ("ho_rand", "combined", "combined", True, "480 held-out nouns, gradient adapters")]


def oracle():
    """(set, version) -> {reader: {key: [verdicts]}}"""
    o = defaultdict(lambda: defaultdict(dict))
    for l in open(R / "judge/s1_six.jsonl"):
        r = json.loads(l)
        s, tag = r["set"].replace("s1six_", "").split("__")
        o[(s, "with_423" if tag.startswith("n423") else "gradients")][tag][r["lora"]] = r["yes"]
    for f, ver in (("zs", "combined"), ("ft", "with_423")):
        for l in open(R / f"scm/judged_scm_{f}_cap_rows.jsonl"):
            r = json.loads(l)
            s = {"sc_heldout": "sc_heldout", "ho_rand": "ho_rand"}.get(r["set"]) if f == "zs" else {"v1family": "family_237"}.get(r["set"])
            if s and r["reader"].startswith("s") and r["reader"] != "shuf":
                o[(s, ver)][("" if f == "zs" else "combined oracle, fine-tuned, short reply, ") + r["reader"]][r["key"]] = r["yes"]
    return o


def truths(s):
    if s in ("sc_heldout", "ho_rand"):
        m = SC.load("s0", s)
        return {k: r["truth"] for k, r in m.items()}
    f = R / f"s1_six/{'n423_s0' if s == 'test_92' else 'seed0'}/answers.json"
    sp = {"test_92": "heldout_adapter", "family_237": "heldout_family"}[s]
    return {r["name"]: r["truth"] for r in json.load(open(f))["records"] if r["split"] == sp}


def plans(fake=False, lean=False):
    W = json.load(open(R / "s1_six/n423_s0/answers.json"))["wordings"]
    rng, out = random.Random(1), []
    A = {}
    for d in ("big", "combined"):
        A[d] = {} if fake else {(r["set"], r["version"], r["shuffled"], r["key"]): r["answers"] for r in json.load(open(K / d / "answers.json"))}
    for s, ver, d, cap, desc in RUNS:
        t = truths(s)
        if fake:
            pool = sorted(set(t.values()))
            for k in t:
                A[d][(s, ver, False, k)] = [t[k] if rng.random() < .5 and i == 2 else rng.choice(pool) for i in range(6)]
                A[d][(s, ver, True, k)] = [rng.choice(pool) for _ in range(6)]
        got = lambda sh: {k: {"truth": t[k], "answers": [(W[i // 2], x) for i, x in enumerate(A[d][(s, ver, sh, k)])]} for k in t}
        n_have = sum(k[:3] == (s, ver, False) for k in A[d])
        assert n_have == len(t) == {"test_92": 92, "family_237": 237, "sc_heldout": 200, "ho_rand": 480}[s], (s, n_have, len(t))
        m, sh = got(False), got(True)
        assert all(len(r["answers"]) == 6 and (fake or len({norm(x) for _, x in r["answers"]}) == 6) for r in m.values()), s
        if s == "sc_heldout":
            sw = SC.swap(m, s)
        else:
            mp = derangement([r["truth"] for r in m.values()], 0, key=(lambda x: x) if s == "ho_rand" else subject)
            sw = {k: dict(r, truth=mp[r["truth"]]) for k, r in m.items()}
        n_ctl = 50 if lean else N_CTL
        keep = sorted(m) if len(m) <= N_CTL else sorted(random.Random(0).sample(sorted(m), n_ctl))
        out.append(dict(set=s, version=ver, cap=cap, desc=desc, main=m, ctl={"cross_lora_swap": {k: sw[k] for k in keep}, "shuffled_probe": {k: sh[k] for k in keep}} if not (lean and ver == "gradients") else {}))
    return out


def overlap():
    """is each test label, or its subject, in the probe's vocabulary?"""
    for s, ver, d, _, desc in RUNS:
        v = json.load(open(K / d / "vocabulary.json"))
        v = v["with_423"] if ver == "with_423" else v["gradients_or_combined"]
        full = {norm(x) for x in v}
        words = {w for x in full for w in [x, x.split(", in ")[0]]}
        t = truths(s)
        if s == "sc_heldout":
            L = SC.concepts()
            whole = {k: any(norm(w) in full for w in [L[k.split("@")[0]]["phrase"]] + L[k.split("@")[0]]["wordings"]) for k in t}
            sub = whole
        else:
            whole = {k: norm(x) in full for k, x in t.items()}
            sub = {k: whole[k] or norm(subject(x)) in words for k, x in t.items()}
        print(f"  {desc}: vocabulary {len(v)}; whole label present for {sum(whole.values())} of {len(t)} items, label or subject for {sum(sub.values())}")


class Fake:
    usage = {"calls": 0}
    def run(self, items): pass
    def cost(self): return 0.0
    def verdict(self, t, p, x): return x == t


def two_sided(a, b):
    x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b))
    m = x + y
    return x, y, min(1.0, 2 * sum(comb(m, i) for i in range(min(x, y) + 1)) / 2 ** m) if m else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--lean", action="store_true", help="cheaper: controls on 50 items instead of 100, and none for the two versions without LoRAs in training; every main reading unchanged")
    a = ap.parse_args()
    P, O = plans(a.selftest, a.lean), oracle()
    total, todo = 0.0, {}
    for cap, rate, cache in ((False, 0.00058, R / "judge/cache.jsonl"), (True, 0.000264, SC.SCM / "judge_cache_scm_cap.jsonl")):
        items = {item_key(DEFAULT_MODEL, r["truth"], p, x): (r["truth"], p, x) for q in P if q["cap"] == cap for rr in [q["main"], *q["ctl"].values()] for r in rr.values() for p, x in r["answers"]}
        have = {json.loads(l)["k"] for l in open(cache)}
        new = {k: v for k, v in items.items() if k not in have}
        todo[cap] = list(items.values())
        total += rate * len(new)
        print(f"{'short' if cap else 'full'} reply: {len(items)} unique judgments, {len(new)} new, about ${rate * len(new):.2f}")
    print(f"total about ${total:.2f}")
    for q in P:
        print(f"  {q['desc']}: {len(q['main'])} items, controls on {len(q['ctl'].get('cross_lora_swap', {}))}; oracle readers with verdicts on the same items: "
              + ", ".join(f"{t} ({sum(k in v for k in q['main'])})" for t, v in O[(q['set'], q['version'])].items()))
    if not a.selftest:
        overlap()
    if a.dry:
        return
    J = {c: Fake() for c in (False, True)} if a.selftest else {False: Judge(R / "judge/cache.jsonl"), True: Judge(SC.SCM / "judge_cache_scm_cap.jsonl", reply_cap=SC.CAP)}
    for c in J:
        J[c].run(todo[c])
    print(f"new calls {sum(j.usage['calls'] for j in J.values())}, cost ${sum(j.cost() for j in J.values()):.2f}")
    out, rows = [], []
    for q in P:
        def ver(m):
            v = {k: [J[q["cap"]].verdict(m[k]["truth"], p, x) for p, x in m[k]["answers"]] for k in sorted(m)}
            assert all(y is not None for z in v.values() for y in z), "a judgment is missing: run again"
            return v
        v = ver(q["main"])
        sm = summarize(v)
        cv = {c: ver(m) for c, m in q["ctl"].items()}
        cs = {c: summarize(x) for c, x in cv.items()}
        same = summarize({k: v[k] for k in sorted(q["ctl"]["cross_lora_swap"])}) if cs else dict(n=0, any=None)
        rule = pass_rule(same, cs) if cs else None
        print(f"\n{q['desc']}: probe any of 6 = {100 * sm['any']:.1f}% ({sum(sm['_anys'])} of {sm['n']}), per answer {100 * sm['per_answer']:.1f}%" + ("" if rule else "; no controls judged"))
        if rule:
            print(f"  controls on {same['n']} items: probe {100 * same['any']:.1f}%, "
              + ", ".join(f"{c} {100 * x['any']:.1f}%" for c, x in cs.items()) + f"; difference {rule['diff_points']:.1f} points, p={rule['p']:.2g}, {'PASS' if rule['pass'] else 'FAIL'}")
        vs = {}
        for t, ov in O[(q["set"], q["version"])].items():
            ks = [k for k in sorted(v) if k in ov]
            assert len(ks) == len(v), (q["desc"], t, len(ks))
            pa, oa = [any(v[k]) for k in ks], [any(ov[k]) for k in ks]
            x, y, p = two_sided(pa, oa)
            vs[t] = dict(oracle_any=sum(oa) / len(oa), probe_only=x, oracle_only=y, p_two_sided=p)
            print(f"  oracle {t}: {100 * sum(oa) / len(oa):.1f}%; probe only {x}, oracle only {y}, p={p:.2g}")
        out.append(dict(set=q["set"], version=q["version"], desc=q["desc"], n=sm["n"], any=sm["any"], any_ci=sm["any_ci"], per_answer=sm["per_answer"], per_answer_ci=sm["per_answer_ci"], n_controls=same["n"],
                        any_on_control_items=same["any"], controls={c: dict(any=x["any"], per_answer=x["per_answer"]) for c, x in cs.items()}, rule=rule, against_oracle=vs, reply="short" if q["cap"] else "full"))
        rows += [dict(set=q["set"], version=q["version"], key=k, truth=q["main"][k]["truth"], answers=[x for _, x in q["main"][k]["answers"]], yes=v[k],
                      **{c: cv[c][k] for c in cv if k in cv[c]}) for k in sorted(v)]
    if a.selftest:
        print("SELFTEST OK (made-up answers, nothing written)")
        return
    json.dump(out, open(K / "judged.json", "w"), indent=1, default=str)
    with open(K / "judged_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
