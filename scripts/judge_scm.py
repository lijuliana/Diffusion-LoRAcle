"""Judge the style-and-character readers on klein (design note 2026-12-20 12:45 UTC and its amendments, notes/redesign_v2.md).

Answers, 6 per item (3 wordings x 2 samples, T 0.7), copied from the share:
  results/scm/<reader>/answers_zs_<set>.json      readers s0, s1, s2 (seeds) and shuf (label-shuffled control)
  results/scm/r4/scm_<reader>/answers_s0.json     the klein community LoRAs (Result 4's list)
Sets and their role:
  v1family_noleak  COUNTED: v1's held-out-family LoRAs without the four heads the start weights trained on (202)
  v1family         reported beside it: all 237, including leaked heads
  community        reported with the bar: Result 4's klein content LoRAs (subject, character, style)
  sc_heldout       reported with the bar: the 200 held-out style-and-character concepts as gradient adapters; the truth
                   given to the judge is the concept's phrase and its three wordings (amendment 15:10 UTC)
  v1test, ho_rand  must not fall by more than 5 points against the combined oracle (results/mx/judged_mx_zs.json)
Controls: the shuffled reader on the same items, and the cross-LoRA swap (every seed for the counted and reported sets;
seed 0 only for v1test and ho_rand, as the combined oracle's baseline was judged). Pass rule: judge_free_text.pass_rule.

  python scripts/judge_scm.py planted                       # planted check of the judge on the held-out concepts' truth, about $0.10
  python scripts/judge_scm.py judge [--dry] [--limit N]     # ANTHROPIC_API_KEY in the environment
  python scripts/judge_scm.py capcheck [--dry]              # short reply against the full reply on 400 kill-first-check judgments
  --cap on planted and judge: the reply is cut at 6 tokens (same model, prompt and settings); its own cache file, so capped
  and full verdicts never mix. Coordinator's instruction of 2026-12-20, after the Z-Image-Turbo run measured it.
  python scripts/judge_scm.py judge --stage ft [--dry]      # the fine-tuned readers (planned stage, notes 21:55 UTC): answers_ft_<set>.json
                                                            # and r4/scm_ft_<reader>; swap control on every set; staged rule on seed 0
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL
from judge_rescore_dec8 import subject

R = Path("results")
SCM = R / "scm"
SEEDS = ["s0", "s1", "s2"]
LEAK = ("clockwork tinkerer", "cartographer", "beekeeper", "pilot")
SETS = ["v1family_noleak", "v1family", "community", "sc_heldout", "v1test", "ho_rand"]
FT_SETS = ["v1family_noleak", "v1family", "community", "v1test"]
ALL_SWAP = ("v1family_noleak", "v1family", "community", "sc_heldout")
CONTENT = ("subject", "character", "style")
CAP = 6                                                # reply cap in tokens for --cap (the verdict is the reply's first word)


def judge(a):
    """The judge for this call: the full-reply judge, or with --cap the reply-capped one with its own cache file."""
    return Judge(SCM / "judge_cache_scm_cap.jsonl", reply_cap=CAP) if a.cap else Judge(SCM / "judge_cache_scm.jsonl")


Q = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."


def load(reader, s, stage="zs"):
    """-> key -> {truth, answers [(question, text)], kind}"""
    if s == "community":
        f = SCM / "r4" / (f"scm_{reader}" if stage == "zs" else f"scm_ft_{reader}") / "answers_s0.json"
        if not f.exists():
            return None
        kind = {x["key"]: x["kind"] for x in json.load(open(R / "r4/r4_list.json"))}
        d = json.load(open(f))
        W = d["wordings"]
        return {r["key"]: {"truth": r["label"], "kind": kind[r["key"]], "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]}
                for r in d["records"] if kind[r["key"]] in CONTENT and r["answers"]}
    f = SCM / reader / f"answers_{stage}_{'v1family' if s == 'v1family_noleak' else s}.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    W = d["wordings"]
    m = {r["key"]: {"truth": r["truth"], "kind": r.get("kind", s), "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]} for r in d["records"]}
    if s == "sc_heldout":                                 # amendment 2026-12-20 15:10 UTC: the truth is the phrase and all three wordings
        L = concepts()
        for r in d["records"]:
            m[r["key"]]["truth"] = full_truth(L[r["concept"]])
    if s == "v1family_noleak":
        m = {k: r for k, r in m.items() if not any(w in r["truth"] for w in LEAK)}
    return m


def concepts():
    return {x["id"]: x for x in json.load(open(R / "sc_list/klein.json"))}


def full_truth(x):
    return f"{x['phrase']}. Also described as: {'; '.join(x['wordings'])}"


def swap(m, s, seed=0):
    if s == "sc_heldout":
        return swap_sc(m, seed)
    key = subject if s.startswith("v1") else (lambda x: x)
    mp = derangement([r["truth"] for r in m.values()], seed, key=key)
    return {k: {**r, "truth": mp[r["truth"]]} for k, r in m.items()}


def swap_sc(m, seed=0):
    """Cross-concept swap for the held-out concepts: each gets the truth of another held-out concept of another theme
    (a seeded cyclic order in which no neighbours share kind and theme)."""
    L = concepts()
    theme = lambda k: (L[k.split("@")[0]]["kind"], L[k.split("@")[0]]["theme"])
    keys, rng = sorted(m), random.Random(seed)
    for _ in range(10000):
        rng.shuffle(keys)
        if all(theme(keys[i]) != theme(keys[(i + 1) % len(keys)]) for i in range(len(keys))):
            return {keys[i]: {**m[keys[i]], "truth": m[keys[(i + 1) % len(keys)]]["truth"]} for i in range(len(keys))}
    raise RuntimeError("no swap order found")


def verdicts(J, m):
    return {k: [bool(J.verdict(m[k]["truth"], p, t)) for p, t in m[k]["answers"]] for k in sorted(m)}


def planted(a):
    """Planted check for the 200 held-out concepts' truth (phrase plus three wordings). 6 held-out concepts of each of the
    5 kinds, seeded. Answers planted: (a) each of the concept's wordings, bar at least 90% accepted for each;
    (b) a training concept of the same kind and theme, reported; (c) a training concept of the same kind and another
    theme, and (d) one of another kind, bar at most 10% accepted each. Other concepts are given by their first wording."""
    allc = list(concepts().values())
    L = [x for x in allc if x.get("split") == "heldout"]
    tr = [x for x in allc if x.get("split") != "heldout"]
    rng = random.Random(20261220)
    rows = []
    for kind in sorted({x["kind"] for x in L}):
        for x in rng.sample([y for y in L if y["kind"] == kind], 6):
            t = full_truth(x)
            rows += [(kind, f"a: wording {i + 1}", t, w) for i, w in enumerate(x["wordings"])]
            same = [y for y in tr if y["kind"] == kind and y["theme"] == x["theme"]]
            if same:
                rows.append((kind, "b: same kind and theme", t, rng.choice(same)["wordings"][0]))
            rows.append((kind, "c: same kind, other theme", t, rng.choice([y for y in tr if y["kind"] == kind and y["theme"] != x["theme"]])["wordings"][0]))
            rows.append((kind, "d: other kind", t, rng.choice([y for y in tr if y["kind"] != kind])["wordings"][0]))
    J = judge(a)
    J.run([(t, Q, p) for _, _, t, p in rows])
    res = defaultdict(lambda: [0, 0])
    for kind, how, t, p in rows:
        v = bool(J.verdict(t, Q, p))
        res[how][0] += v
        res[how][1] += 1
        if v != how.startswith("a"):
            print(f"  {'accepted' if v else 'rejected'} ({kind}, {how}): truth={t.split('. Also')[0]!r} answer={p!r}")
    ok = True
    for how in sorted(res):
        k, n = res[how]
        bar = (k >= 0.9 * n) if how.startswith("a") else (k <= 0.1 * n) if how[0] in "cd" else None
        ok &= bar is not False
        print(f"planted {how:26s}: {k} of {n} accepted" + ("" if bar is None else "  bar met" if bar else "  BAR MISSED"))
    print(f"PLANTED CHECK {'PASSES' if ok else 'FAILS'}; cost ${J.cost():.3f}")
    json.dump({"rows": [list(r) + [bool(J.verdict(r[2], Q, r[3]))] for r in rows], "accepted": dict(res), "pass": ok},
              open(SCM / ("planted_scm_cap.json" if a.cap else "planted_scm.json"), "w"), indent=1)


def capcheck(a):
    """400 klein judgments of the kill-first check, already judged with the full reply (results/b0/judge_cache_b0.jsonl),
    judged again with the reply cap and compared verdict by verdict. The 400: every full-reply yes on a held-out-family
    truth (26), every full-reply yes on a seen-family truth (99), and a seeded draw of 275 of the 3,959 full-reply no.
    Bar, fixed before the run: agreement at least 97% on the 400 and at least 97% once weighted to the natural mix of the
    4,084 (3.1% yes), and a net shift of the yes rate of at most 1 point either way at that mix."""
    full = sorted((json.loads(l) for l in open(R / "b0/judge_cache_b0.jsonl")), key=lambda r: r["k"])
    st = {r["label"]: r["set"] for r in json.load(open(R / "b0/b0_concepts.json"))}
    yes_h = [r for r in full if r["yes"] and st[r["truth"]] == "heldout_family"]
    yes_s = [r for r in full if r["yes"] and st[r["truth"]] != "heldout_family"]
    no = [r for r in full if not r["yes"]]
    pick = yes_h + yes_s + random.Random(20261220).sample(no, 400 - len(yes_h) - len(yes_s))
    items = [(r["truth"], r["prompt"], r["prediction"]) for r in pick]
    print(f"{len(items)} items: {len(yes_h)} full-reply yes on held-out-family truths, {len(yes_s)} full-reply yes on seen-family truths, "
          f"{len(pick) - len(yes_h) - len(yes_s)} full-reply no (of {len(no)}); about ${0.0003 * len(items):.2f}")
    if a.dry:
        return
    J = Judge(SCM / "judge_cache_scm_cap.jsonl", reply_cap=CAP)
    J.run(items)
    cap = [bool(J.verdict(*x)) for x in items]
    ny, nn = sum(r["yes"] for r in pick), sum(not r["yes"] for r in pick)
    y2n = sum(r["yes"] and not c for r, c in zip(pick, cap))
    n2y = sum(c and not r["yes"] for r, c in zip(pick, cap))
    y2n_h = sum(r["yes"] and not c for r, c in zip(pick[: len(yes_h)], cap))
    agree = 1 - (y2n + n2y) / len(pick)
    py = (len(yes_h) + len(yes_s)) / len(full)
    w_agree = py * (1 - y2n / ny) + (1 - py) * (1 - n2y / nn)
    shift = 100 * ((1 - py) * n2y / nn - py * y2n / ny)
    print(f"agreement {100 * agree:.1f}% ({len(pick) - y2n - n2y} of {len(pick)}); full yes -> capped no: {y2n} of {ny} "
          f"({y2n_h} of {len(yes_h)} on held-out-family truths); full no -> capped yes: {n2y} of {nn}")
    print(f"weighted to the natural mix ({100 * py:.1f}% yes): agreement {100 * w_agree:.2f}%, net shift of the yes rate {shift:+.2f} points")
    print(f"capped calls {J.usage['calls']}, cost ${J.cost():.3f}, ${J.cost() / max(1, J.usage['calls']):.6f} per judgment "
          f"({J.usage['input_tokens'] / max(1, J.usage['calls']):.0f} tokens in, {J.usage['output_tokens'] / max(1, J.usage['calls']):.1f} out)")
    for r, c in zip(pick, cap):
        if r["yes"] != c:
            print(f"  full {'YES' if r['yes'] else 'no'} / capped {'YES' if c else 'no'}: truth={r['truth']!r} answer={r['prediction']!r} capped reply={J.cache[r['k']]['reply']!r}")
    ok = agree >= 0.97 and w_agree >= 0.97 and abs(shift) <= 1.0
    print("CAP CHECK " + ("PASSES" if ok else "FAILS") + " (bar: at least 97% agreement, raw and weighted, and a net shift of at most 1 point)")
    json.dump({"n": len(pick), "mix": {"yes_heldout_family": len(yes_h), "yes_seen_family": len(yes_s), "no": nn}, "agree": agree,
               "weighted_agree": w_agree, "net_shift_points": shift, "full_yes_capped_no": y2n, "full_no_capped_yes": n2y, "pass": ok,
               "cost_per_judgment": J.cost() / max(1, J.usage["calls"])}, open(SCM / "capcheck_scm.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("planted", "judge", "capcheck"))
    ap.add_argument("--cap", action="store_true", help="judge with the reply cut at 6 tokens (its own cache file)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stage", choices=("zs", "ft"), default="zs", help="zs: zero-shot reads; ft: after the fine-tune on v1's 423 LoRAs")
    ap.add_argument("--sets", default="")
    ap.add_argument("--lean", action="store_true", help="cheaper: the swap control on every seed only for the counted set; on seed 0 "
                    "only for the community LoRAs and the held-out concepts; none for all 237 (shuffled reader only)")
    ap.add_argument("--noun-half", action="store_true", help="cheaper: the unseen nouns on a seeded half of the 480, compared with "
                    "the combined oracle on the same nouns")
    a = ap.parse_args()
    ft = a.stage == "ft"
    a.sets = a.sets or ",".join(FT_SETS if ft else SETS)
    SCM.mkdir(exist_ok=True)
    if a.mode == "planted":
        return planted(a)
    if a.mode == "capcheck":
        return capcheck(a)
    plan = []
    for s in a.sets.split(","):
        shuf = load("shuf", s, a.stage)
        for rd in SEEDS:
            m = load(rd, s, a.stage)
            if m is None:
                print(f"missing: {s} for reader {rd}")
                continue
            if s == "ho_rand" and a.noun_half:
                half = set(random.Random(20261220).sample(sorted(m), len(m) // 2))
                m = {k: r for k, r in m.items() if k in half}
            ctl = {}
            if shuf is not None:
                ctl["shuffled_reader"] = {k: shuf[k] for k in m if k in shuf}
            every = ("v1family_noleak",) if a.lean and not ft else ALL_SWAP
            if (ft or s in every or rd == "s0") and not (a.lean and not ft and s == "v1family"):
                ctl["cross_lora_swap"] = swap(m, s)
            plan.append((s, rd, m, ctl))
    items = []
    for _, _, m, ctl in plan:
        for rr in [m] + list(ctl.values()):
            for r in rr.values():
                items += [(r["truth"], p, t) for p, t in r["answers"]]
    uniq = list({item_key(DEFAULT_MODEL, *x): x for x in items}.values())
    J = None if a.dry else judge(a)
    cached = 0 if J is None else sum(item_key(DEFAULT_MODEL, *x) in J.cache for x in uniq)
    print(f"{len(plan)} evaluations, {len(items)} judgments, {len(uniq)} unique, {cached} cached; "
          + (f"about ${0.000264 * (len(uniq) - cached):.2f} at the short reply's measured rate" if a.cap else
             f"about ${0.00058 * (len(uniq) - cached):.2f} at the kill-first check's rate"))
    if a.dry:
        return
    if a.limit:
        J.run(uniq[: a.limit])
        print(f"tiny batch: {J.usage['calls']} calls, ${J.cost():.4f}")
        for x in uniq[: a.limit]:
            print(f"  {'YES' if J.verdict(*x) else 'no ':3s} truth={x[0]!r} answer={x[2]!r}")
        return
    J.run(uniq)
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    out, rows = [], []
    for s, rd, m, ctl in plan:
        v = verdicts(J, m)
        sm = summarize(v)
        cs = {c: summarize(verdicts(J, r)) for c, r in ctl.items() if len(r) == len(m)}
        rule = pass_rule(sm, cs) if cs else None
        kinds = defaultdict(dict)
        for k in v:
            kinds[m[k]["kind"]][k] = v[k]
        if s == "sc_heldout":                             # secondary: concepts sharing no distinctive word with earlier concept heads
            ov = json.load(open(R / "sc_list/klein_heldout_overlap.json"))
            for k in v:
                if not ov[k.split("@")[0]]["shared_with_concept_heads"]:
                    kinds["no word shared with earlier concept heads"][k] = v[k]
        row = {"set": s, "reader": rd, "n": sm["n"], "k": 6, "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"],
               "controls": {c: {"any": x["any"], "per_answer": x["per_answer"]} for c, x in cs.items()}, "rule": rule,
               "by_kind": {kd: {"n": len(x), "any": summarize(x)["any"]} for kd, x in sorted(kinds.items())} if len(kinds) > 1 else None}
        out.append(row)
        cstr = " ".join(f"{c}={100 * x['any']:.1f}%" for c, x in cs.items())
        print(f"{s:16s} {rd} n={sm['n']:3d} any6={100 * sm['any']:5.1f}% per={100 * sm['per_answer']:5.1f}% {cstr} "
              + (f"diff={rule['diff_points']:.1f} p={rule['p']:.2g} pass={rule['pass']}" if rule else "")
              + (" | " + " ".join(f"{kd}={100 * x['any']:.0f}% of {x['n']}" for kd, x in row["by_kind"].items()) if row["by_kind"] else ""))
        rows += [{"set": s, "reader": rd, "key": k, "truth": m[k]["truth"], "answers": [t for _, t in m[k]["answers"]], "yes": v[k]} for k in sorted(m)]
    get = lambda s: [r for r in out if r["set"] == s]
    c = get("v1family_noleak")
    if ft:
        s0 = {r["set"]: r for r in out if r["reader"] == "s0"}
        ok = [st for st in ("v1family_noleak", "community") if st in s0 and s0[st]["rule"] and s0[st]["rule"]["pass"]]
        print("STAGED RULE, seed 0 fine-tuned: " + (f"passes on {' and '.join(ok)} -> fine-tune seeds 1 and 2 and the shuffled-label reader"
              if ok else "passes on neither the 202 families nor the community LoRAs -> stop: one seed, fine-tune does not make families or community LoRAs readable"))
        if len(c) == 3:
            k = sum(r["rule"]["pass"] for r in c)
            print(f"fine-tuned, held-out families without leaked heads: {k} of 3 seeds pass")
    elif len(c) == 3:
        k = sum(r["rule"]["pass"] for r in c)
        print(f"COUNTED READ, held-out families without leaked heads: {k} of 3 seeds pass -> the claim {'PASSES' if k >= 2 else 'FAILS'}")
    for s in ("community", "sc_heldout"):
        if get(s):
            print(f"reported with the bar, {s}: {sum(r['rule']['pass'] for r in get(s))} of {len(get(s))} seeds pass")
    base = {}
    f = R / f"mx/judged_mx_{a.stage}.json"
    if f.exists():
        for r in json.load(open(f)):
            st, rd = r["set"].replace(f"mx_{a.stage}_", "").split("__")
            if rd in SEEDS:
                base.setdefault(st, []).append(r["any"])
    if a.noun_half and not ft and get("ho_rand"):                # the combined oracle on the same half of the nouns
        keys = {r["key"] for r in rows if r["set"] == "ho_rand"}
        per = defaultdict(list)
        for l in open(R / "mx/judged_mx_zs_rows.jsonl"):
            x = json.loads(l)
            if x["set"].startswith("mx_zs_ho_rand__s") and x["key"] in keys:
                per[x["set"]].append(any(x["yes"]))
        base["ho_rand"] = [sum(v) / len(v) for _, v in sorted(per.items())]
        print(f"unseen nouns judged on a seeded half: {len(keys)} of 480; combined oracle on the same nouns: " + ", ".join(f"{100 * x:.1f}%" for x in base["ho_rand"]))
    if ft:
        for s in ("v1test", "v1family"):
            if s in base:
                print(f"combined oracle fine-tuned the same way, {s}: " + ", ".join(f"{100 * x:.1f}%" for x in base[s]) + " (seeds 0, 1, 2)")
        print("community LoRAs, Result 4's readers: at most 3 of 158")
    for s in () if ft else ("v1test", "ho_rand"):
        if get(s) and s in base:
            new, old = sum(r["any"] for r in get(s)) / len(get(s)), sum(base[s]) / len(base[s])
            print(f"must not fall, {s}: {100 * new:.1f}% now, {100 * old:.1f}% for the combined oracle (mean of seeds), "
                  f"change {100 * (new - old):+.1f} points -> {'within 5 points' if new >= old - 0.05 else 'FELL BY MORE THAN 5 POINTS'}")
    tag = a.stage + ("_cap" if a.cap else "")
    print("judge setting: " + ("short reply (cut at 6 tokens); the combined oracle's rows above were judged with the full reply" if a.cap else "full reply"))
    json.dump(out, open(SCM / f"judged_scm_{tag}.json", "w"), indent=1, default=str)
    with open(SCM / f"judged_scm_{tag}_rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
