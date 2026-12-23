"""Judge the Z-Image-Turbo community-LoRA readers (design note 2026-12-20 12:45 UTC and its amendments, notes/redesign_v2.md).

Primary measure (CLAUDE.md): 6 free-text answers per LoRA (3 wordings x 2 samples, T 0.7), LoRAcles' `binary_with_truth`
judge, any-of-6 and per answer. Controls: the cross-LoRA swap (each LoRA's answers judged against another LoRA's label,
an unrestricted random derangement over LoRAs, so that repeated labels and the base rate show in the control) and,
where a shuffled-label reader exists, that reader on the same LoRAs.

    ANTHROPIC_API_KEY=... python scripts/judge_zit.py planted [--dry]
        the judge on planted answers for these label kinds: the label itself, the label's second wording, a short
        general form naming the same thing, a different LoRA's label of the same kind, a label of another kind
    ANTHROPIC_API_KEY=... python scripts/judge_zit.py gate [--dry] [--limit N]
        gate A2: results/zit/readers/gate_a2/answers_val.json and fc_val.json. Go if judged any-of-6 is at least
        5 points above the swap control, or forced-choice top-5 is above chance at p < 0.01.
    ANTHROPIC_API_KEY=... python scripts/judge_zit.py read --name NAME --set test [--shuffled NAME2] [--dry] [--limit N]
        one reader's answers against the standing rule (15 points above the best control, 2x, p < 0.01 paired)
    ANTHROPIC_API_KEY=... python scripts/judge_zit.py heldc --cap --name g_s0 [--dry] [--limit N]
        Run C part 2 (design note 2026-12-22): a gradient-only reader's answers on one gradient adapter of each of the 200
        held-out concepts of results/sc_list/zit.json (results/zit/readers/NAME/answers_heldc.json). Truth as on klein:
        "phrase. Also described as: w1; w2; w3". Control: the truth of another held-out concept of another kind and theme.
        Reported for all 200, for the 167 whose adapter was among the checkpoint-choice rows, and for the 33 never touched.
        Its own cache file.
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, mcnemar_exact, item_key, DEFAULT_MODEL

Z = Path("results/zit")
CAP = 6                                                # reply cap in tokens for --cap (the verdict is the reply's first word)


def judge(a):
    """The judge for this call: the full-reply judge, or with --cap the reply-capped one with its own cache."""
    return Judge(Z / "judge_cache_zit_cap.jsonl", reply_cap=CAP) if a.cap else Judge(Z / "judge_cache_zit.jsonl")
QUESTION = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."

# key -> short general form naming the same thing (written by hand from the label, before any reader answer existed)
GENERAL = {
    "c2554517_3408958": "nature documentary photography",
    "c3048171_3465940": "ballpoint pen sketch style",
    "c2518760_2830955": "70s film look",
    "c2551303_2867179": "sports manga art style",
    "c2604049_2926609": "Ellie from The Last of Us",
    "c2270874_2556096": "Cosmic Ghost Rider",
    "c2277515_3018866": "Reanbell from End of Eternity",
    "c2475090_2782781": "a cartoon troll princess",
    "c2518253_2830424": "sci-fi space landscapes",
    "c2614209_2935296": "gothic city backgrounds",
    "c2692630_3023351": "spaceship interiors",
    "c2302399_2590648": "windmills",
    "c2684876_3014687": "Mitsubishi 3000GT sports car",
    "c2722453_3059613": "a Soviet dump truck",
    "h_jarod2212_Primal_Fashion_BeachWear": "swimwear",
    "c3043397_3459502": "hanfu",
}


def planted_items():
    lab = json.load(open(Z / "zit_labels.json"))
    keys = list(GENERAL)
    by_kind = defaultdict(list)
    for k in keys:
        by_kind[lab[k]["kind"]].append(k)
    rows = []
    for i, k in enumerate(keys):
        L = lab[k]
        same = [x for x in by_kind[L["kind"]] if x != k]
        other = [x for x in keys if lab[x]["kind"] != L["kind"]]
        rng = random.Random(i)
        rows += [(k, "label itself", True, L["label"]), (k, "second wording", True, L["alt"][0]), (k, "short general form", True, GENERAL[k]),
                 (k, "another LoRA, same kind", False, lab[rng.choice(same)]["label"]), (k, "another LoRA, other kind", False, lab[rng.choice(other)]["label"])]
    return lab, rows


def cmd_planted(a):
    lab, rows = planted_items()
    items = [(lab[k]["label"], QUESTION, pred) for k, _, _, pred in rows]
    print(f"{len(items)} planted answers on {len(GENERAL)} labels; about ${0.00046 * len(items):.2f}")
    if a.dry:
        return
    J = judge(a)
    J.run(items)
    tab, out = defaultdict(lambda: [0, 0]), []
    for (k, kind, expect, pred), it in zip(rows, items):
        v = bool(J.verdict(*it))
        tab[kind][0] += v; tab[kind][1] += 1
        out.append({"key": k, "label_kind": lab[k]["kind"], "truth": lab[k]["label"], "planted": kind, "answer": pred, "expected_yes": expect, "yes": v})
        if v != expect:
            print(f"  not as expected ({kind}, judge {'YES' if v else 'no'}): truth={lab[k]['label']!r} answer={pred!r}")
    for kind, (y, n) in tab.items():
        print(f"{kind:28s} yes {y}/{n}")
    print(f"cost ${J.cost():.2f}")
    print(f"as expected: {sum(r['yes'] == r['expected_yes'] for r in out)} of {len(out)}")
    json.dump(out, open(Z / ("judge_planted_zit_cap.json" if a.cap else "judge_planted_zit.json"), "w"), indent=1)


def load(name, which):
    d = json.load(open(Z / "readers" / name / f"answers_{which}.json"))
    W = d["wordings"]
    return {r["key"]: {"truth": r["truth"], "kind": r.get("kind"), "answers": [(W[x["wording"]], x["text"]) for x in r["answers"]]} for r in d["records"]}


def swap(m, seed=0):
    """Each LoRA's answers against another LoRA's label: a random permutation of the LoRAs with no LoRA left in place."""
    keys = sorted(m)
    rng = random.Random(seed)
    while True:
        perm = keys[:]
        rng.shuffle(perm)
        if all(x != y for x, y in zip(keys, perm)):
            break
    return {k: dict(m[k], truth=m[p]["truth"]) for k, p in zip(keys, perm)}


def verdicts(J, m):
    return {k: [bool(J.verdict(m[k]["truth"], p, t)) for p, t in m[k]["answers"]] for k in sorted(m)}


def judge_sets(a, name, which, shuffled=None):
    m = load(name, which)
    ctl = {"cross_lora_swap": swap(m)}
    if shuffled:
        s = load(shuffled, which)
        assert set(s) == set(m)
        ctl["shuffled_reader"] = s
    items = [(r["truth"], p, t) for rr in [m] + list(ctl.values()) for r in rr.values() for p, t in r["answers"]]
    uniq = list({item_key(DEFAULT_MODEL, *x): x for x in items}.values())
    J = None if a.dry else judge(a)
    cached = 0 if J is None else sum(item_key(DEFAULT_MODEL, *x) in J.cache for x in uniq)
    print(f"{name} on {which}: {len(m)} LoRAs, {len(items)} judgments, {len(uniq)} unique, {cached} cached; about ${0.00046 * (len(uniq) - cached):.2f}")
    if a.dry:
        return None
    if a.limit:
        J.run(uniq[: a.limit])
        print(f"first {a.limit}: {J.usage['calls']} calls, ${J.cost():.4f}")
        for x in uniq[: a.limit]:
            print(f"  {'YES' if J.verdict(*x) else 'no ':3s} truth={x[0]!r} answer={x[2]!r}")
        return None
    J.run(uniq)
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    v = verdicts(J, m)
    sm = summarize(v)
    cv = {c: verdicts(J, r) for c, r in ctl.items()}
    cs = {c: summarize(x) for c, x in cv.items()}
    rule = pass_rule(sm, cs)
    kinds = defaultdict(lambda: [0, 0, 0])
    for k in v:
        kk = kinds[m[k]["kind"]]
        kk[0] += any(v[k]); kk[1] += any(cv["cross_lora_swap"][k]); kk[2] += 1
    import re
    sp = json.load(open(Z / "zit_split.json"))                     # held-out LoRAs whose author name also trains under the other site (the split keyed authors by site)
    nm = lambda k: re.sub(r"[^a-z0-9]", "", sp["author"][k].split(":", 1)[1].lower())
    trn = {nm(k) for k in sp["train_order"]}
    cross = sorted(k for k in v if nm(k) in trn)
    clean = {k: x for k, x in v.items() if k not in cross}
    cclean = {k: x for k, x in cv["cross_lora_swap"].items() if k not in cross}
    row = {"reader": name, "set": which, "n": sm["n"], "k": 6, "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"],
           "controls": {c: {"any": x["any"], "per_answer": x["per_answer"]} for c, x in cs.items()}, "rule": rule,
           "p_vs_swap": mcnemar_exact(sm["_anys"], cs["cross_lora_swap"]["_anys"]),
           "by_kind": {k: {"any": x[0], "swap_any": x[1], "n": x[2]} for k, x in kinds.items()},
           "without_cross_site_authors": {"removed": cross, "n": len(clean), "any": summarize(clean)["any"], "swap_any": summarize(cclean)["any"]}}
    print(f"{name} {which}: n={sm['n']} any-of-6 {100 * sm['any']:.1f}% per answer {100 * sm['per_answer']:.1f}% | "
          + " ".join(f"{c} {100 * x['any']:.1f}% (per answer {100 * x['per_answer']:.1f}%)" for c, x in cs.items())
          + f" | above best control {rule['diff_points']:.1f} points, ratio {rule['ratio']:.2f}, p {rule['p']:.2g}, standing rule pass={rule['pass']}")
    w = row["without_cross_site_authors"]
    print(f"without the {len(cross)} LoRAs whose author name also trains under the other site: n={w['n']} any-of-6 {100 * w['any']:.1f}%, swap {100 * w['swap_any']:.1f}%")
    print("by kind (any-of-6 / swap / n): " + ", ".join(f"{k} {x[0]}/{x[1]}/{x[2]}" for k, x in kinds.items()))
    with open(Z / f"judged_{name}_{which}{getattr(a, 'suffix', '')}_rows.jsonl", "w") as f:
        for k in sorted(m):
            f.write(json.dumps({"key": k, "kind": m[k]["kind"], "truth": m[k]["truth"], "answers": [t for _, t in m[k]["answers"]], "yes": v[k],
                                "swap_truth": ctl["cross_lora_swap"][k]["truth"], "swap_yes": cv["cross_lora_swap"][k]}) + "\n")
    return row


def cmd_gate(a):
    row = judge_sets(a, "gate_a2", "val")
    if row is None:
        return
    fc = json.load(open(Z / "readers/gate_a2/fc_val.json"))
    d = 100 * (row["any"] - row["controls"]["cross_lora_swap"]["any"])
    g1, g2 = d >= 5, fc["p_top5_centred"] < 0.01
    row["forced_choice"] = {k: fc[k] for k in ("n", "candidates", "top1_centred", "top5_centred", "chance_top5", "p_top5_centred", "median_rank_centred")}
    row["gate_a2"] = {"judged_points_above_swap": d, "judged_go": bool(g1), "forced_choice_go": bool(g2), "go": bool(g1 or g2)}
    print(f"forced choice (secondary): top-5 {fc['top5_centred']}/{fc['n']} among {fc['candidates']} labels, chance {100 * fc['chance_top5']:.1f}%, p {fc['p_top5_centred']:.2g}")
    print(f"GATE A2: judged any-of-6 is {d:.1f} points above the swap control (bar 5): {'go' if g1 else 'no'}; forced-choice top-5 p < 0.01: {'go' if g2 else 'no'}; "
          f"VERDICT {'GO' if g1 or g2 else 'STOP'}")
    json.dump(row, open(Z / "judged_gate_a2.json", "w"), indent=1, default=str)


def cmd_capcheck(a):
    """400 of the gate A2 items already judged with the full reply, judged again with the reply cap; verdict by verdict."""
    full = [json.loads(l) for l in open(Z / "judge_cache_zit.jsonl")]
    m = load("gate_a2", "val")
    gate = {item_key(DEFAULT_MODEL, r["truth"], p, t) for rr in (m, swap(m)) for r in rr.values() for p, t in r["answers"]}
    full = sorted((r for r in full if r["k"] in gate), key=lambda r: r["k"])
    yes = [r for r in full if r["yes"]]
    no = [r for r in full if not r["yes"]]
    pick = yes + random.Random(0).sample(no, 400 - len(yes)) if len(yes) < 400 else random.Random(0).sample(full, 400)   # every yes verdict, the rest no
    items = [(r["truth"], r["prompt"], r["prediction"]) for r in pick]
    print(f"{len(items)} gate A2 items ({sum(r['yes'] for r in pick)} judged yes with the full reply); about ${0.0003 * len(items):.2f}")
    if a.dry:
        return
    J = Judge(Z / "judge_cache_zit_cap.jsonl", reply_cap=CAP)
    J.run(items)
    cap = [bool(J.verdict(*x)) for x in items]
    y2n = sum(r["yes"] and not c for r, c in zip(pick, cap))
    n2y = sum(c and not r["yes"] for r, c in zip(pick, cap))
    agree = 1 - (y2n + n2y) / len(pick)
    print(f"agreement {100 * agree:.1f}% ({len(pick) - y2n - n2y} of {len(pick)}); full yes -> capped no: {y2n}; full no -> capped yes: {n2y}")
    print(f"capped calls {J.usage['calls']}, cost ${J.cost():.3f}, ${J.cost() / max(1, J.usage['calls']):.6f} per judgment "
          f"({J.usage['input_tokens'] / max(1, J.usage['calls']):.0f} tokens in, {J.usage['output_tokens'] / max(1, J.usage['calls']):.1f} out)")
    for r, c in zip(pick, cap):
        if r["yes"] != c:
            print(f"  full {'YES' if r['yes'] else 'no'} / capped {'YES' if c else 'no'}: truth={r['truth']!r} answer={r['prediction']!r}")
    print("CAP CHECK " + ("PASS" if agree >= 0.97 and abs(y2n - n2y) <= max(2, 0.5 * (y2n + n2y)) else "see the counts") + " (bar: at least 97% agreement and no direction)")
    json.dump({"n": len(pick), "agree": agree, "full_yes_capped_no": y2n, "full_no_capped_yes": n2y, "cost_per_judgment": J.cost() / max(1, J.usage["calls"])},
              open(Z / "judge_capcheck_zit.json", "w"), indent=1)


def cmd_heldc(a):
    C = {c["id"]: c for c in json.load(open("results/sc_list/zit.json"))}
    rows = {r["key"]: r for r in json.load(open(Z / "heldc_list.json"))}
    d = json.load(open(Z / "readers" / a.name / "answers_heldc.json"))
    W = d["wordings"]
    full = lambda c: f"{c['phrase']}. Also described as: {'; '.join(c['wordings'])}"
    m = {r["key"]: {"truth": full(C[rows[r["key"]]["concept"]]), "kind": rows[r["key"]]["kind"], "answers": [(W[x["wording"]], x["text"]) for x in r["answers"]]} for r in d["records"]}
    assert set(m) == set(rows) and len(m) == 200
    theme = lambda k: (rows[k]["kind"], rows[k]["theme"])
    keys, rng = sorted(m), random.Random(0)                        # judge_scm.swap_sc: a seeded cyclic order in which no neighbours share kind and theme
    for _ in range(10000):
        rng.shuffle(keys)
        if all(theme(keys[i]) != theme(keys[(i + 1) % len(keys)]) for i in range(len(keys))):
            break
    else:
        raise RuntimeError("no swap order found")
    sw = {keys[i]: dict(m[keys[i]], truth=m[keys[(i + 1) % len(keys)]]["truth"]) for i in range(len(keys))}
    items = [(r["truth"], p, t) for rr in (m, sw) for r in rr.values() for p, t in r["answers"]]
    uniq = list({item_key(DEFAULT_MODEL, *x): x for x in items}.values())
    cache = Z / ("judge_cache_zit_heldc_cap.jsonl" if a.cap else "judge_cache_zit_heldc.jsonl")
    J = None if a.dry else Judge(cache, reply_cap=CAP) if a.cap else Judge(cache)
    cached = 0 if J is None else sum(item_key(DEFAULT_MODEL, *x) in J.cache for x in uniq)
    print(f"{a.name} on the held-out concepts: {len(m)} adapters, {len(items)} judgments, {len(uniq)} unique, {cached} cached; about ${(0.0003 if a.cap else 0.0005) * (len(uniq) - cached):.2f}")
    if a.dry:
        return
    if a.limit:
        J.run(uniq[: a.limit])
        print(f"first {a.limit}: {J.usage['calls']} calls, ${J.cost():.4f}")
        for x in uniq[: a.limit]:
            print(f"  {'YES' if J.verdict(*x) else 'no ':3s} truth={x[0]!r} answer={x[2]!r}")
        return
    J.run(uniq)
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    v, cv = verdicts(J, m), verdicts(J, sw)
    out = {"reader": a.name, "set": "heldc", "k": 6, "judge": "short reply" if a.cap else "full reply"}
    for tag, pick in (("all", lambda k: True), ("in_validation", lambda k: rows[k]["in_validation"]), ("untouched", lambda k: not rows[k]["in_validation"])):
        sm = summarize({k: x for k, x in v.items() if pick(k)})
        cs = {"cross_concept_swap": summarize({k: x for k, x in cv.items() if pick(k)})}
        rule = pass_rule(sm, cs)
        out[tag] = {"n": sm["n"], "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"],
                    "swap_any": cs["cross_concept_swap"]["any"], "swap_per_answer": cs["cross_concept_swap"]["per_answer"], "rule": rule}
        print(f"{a.name} held-out concepts, {tag}: n={sm['n']} any-of-6 {100 * sm['any']:.1f}% ({round(sm['any'] * sm['n'])}) per answer {100 * sm['per_answer']:.1f}% | "
              f"swap {100 * cs['cross_concept_swap']['any']:.1f}% (per answer {100 * cs['cross_concept_swap']['per_answer']:.1f}%) | above the swap {rule['diff_points']:.1f} points, "
              f"ratio {rule['ratio']:.2f}, p {rule['p']:.2g}, standing rule pass={rule['pass']}")
    kinds = defaultdict(lambda: [0, 0, 0])
    for k in v:
        kk = kinds[m[k]["kind"]]
        kk[0] += any(v[k]); kk[1] += any(cv[k]); kk[2] += 1
    out["by_kind"] = {k: {"any": x[0], "swap_any": x[1], "n": x[2]} for k, x in kinds.items()}
    print("by kind (any-of-6 / swap / n): " + ", ".join(f"{k} {x[0]}/{x[1]}/{x[2]}" for k, x in kinds.items()))
    with open(Z / f"judged_{a.name}_heldc_rows.jsonl", "w") as f:
        for k in sorted(m):
            f.write(json.dumps({"key": k, "kind": m[k]["kind"], "in_validation": rows[k]["in_validation"], "truth": m[k]["truth"], "answers": [t for _, t in m[k]["answers"]],
                                "yes": v[k], "swap_truth": sw[k]["truth"], "swap_yes": cv[k]}) + "\n")
    json.dump(out, open(Z / f"judged_{a.name}_heldc.json", "w"), indent=1, default=str)


def cmd_read(a):
    row = judge_sets(a, a.name, a.set, a.shuffled)
    if row is not None:
        json.dump(row, open(Z / f"judged_{a.name}_{a.set}{a.suffix}.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["planted", "gate", "read", "capcheck", "heldc"])
    ap.add_argument("--cap", action="store_true", help="judge with the reply cap (its own cache)")
    ap.add_argument("--name")
    ap.add_argument("--set", default="test")
    ap.add_argument("--shuffled")
    ap.add_argument("--suffix", default="", help="added to the output file names of `read` (e.g. _full for a full-reply rejudge, so the short-reply files stay)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"planted": cmd_planted, "gate": cmd_gate, "read": cmd_read, "capcheck": cmd_capcheck, "heldc": cmd_heldc}[a.cmd](a)
