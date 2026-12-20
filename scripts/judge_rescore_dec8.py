"""Judge every saved free-text reader output (2026-12-08/09 rescore).

Usage: ANTHROPIC_API_KEY=... python scripts/judge_rescore_dec8.py DATA_DIR [--dry] [--sets a,b]
DATA_DIR holds the downloaded answer files (layout below). Outputs go to results/judge/.

Sets
  noun_<split>     : noun-adapter run answers (6 per adapter: 3 wordings x 2 samples, T=0.7)
  regrad_*         : re-gradient read of trigger LoRAs (6 per LoRA, draw 0)
  legacy_heldout   : older readers' 8 samples at T=1 on the 646 held-out adapters (rescored after the fact)
  legacy_distilled : run-RV readers' greedy answer on distilled trigger LoRAs (k=1, rescored after the fact)
"""
import argparse, csv, glob, json, os, re, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge_free_text import Judge, summarize, pass_rule, derangement, item_key, DEFAULT_MODEL

W_TRAINED = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."
COLOURS = {"red", "blue", "green", "yellow", "white", "black", "orange", "purple", "pink", "brown", "silver", "gold", "grey", "gray", "teal"}
OUT = Path("results/judge")


def strip_colour(s):
    t = s.replace("_", " ").split()
    return " ".join(t[1:]) if len(t) > 1 and t[0] in COLOURS else " ".join(t)


# ------------------------------------------------------------------ loaders: lora -> {"truth", "answers": [(prompt, text)]}

def load_noun(path, roles):
    d = json.load(open(path))
    W = d["wordings"]
    out = {}
    for r in d["records"]:
        if r["role"] in roles:
            out[r["key"]] = {"truth": r["noun"], "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]}
    return out


def load_regrad(path):
    """returns {(reader, string): {lora: rec}} for draw 0 of the counted set, plus v0 and devctl."""
    out = defaultdict(dict)
    W = {}
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    WORD = [
        "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only.",
        "These are the directions of an adapter for an image model. What object does the adapter add to the image? Answer with the object only.",
        "These are the directions of an adapter for an image model. In a few words, what appears in an image made with this adapter?",
    ]
    for r in rows:
        if r["draw"] != "0":
            continue
        grp = r["set"].split(":")[0]  # counted / devctl / v0
        tag = (r["reader"], grp, r["string"], r["mode"], r["recipe"])
        rec = out[tag].setdefault(r["lora"], {"truth": r["noun"], "answers": []})
        rec["answers"].append((WORD[int(r["wording"])], r["text"]))
    return out


def load_legacy_heldout(path):
    d = json.load(open(path))
    out = {"ho_rand": {}, "ho_cat": {}}
    for k, c, role in zip(d["keys"], d["content"], d["role"]):
        if role in out:
            out[role][k] = {"truth": c, "answers": [(W_TRAINED, t) for t in d["samples"][k]]}
    return out


def load_legacy_distilled(path, labels):
    d = json.load(open(path))
    out = {}
    for n in d["names"]:
        base = re.sub(r"_s\d+$", "", n)
        lab = labels.get(n) or labels.get(base)
        if lab is None:
            continue
        out[n] = {"truth": lab, "answers": [(W_TRAINED, d["text"][n])]}
    return out


# ------------------------------------------------------------------ evaluation

STYLE = {"warm", "cool", "burnt", "duotone", "sepia", "toned", "high", "contrast", "monochrome", "pale", "deep", "muted",
         "bright", "dark", "soft", "vivid", "faded", "pastel"}


def subject(label):
    """Subject of a v1 concept label: text before the first comma, minus colour and tone words."""
    head = label.split(",")[0].lower()
    return " ".join(t for t in re.findall(r"[a-z]+", head) if t not in STYLE and t not in COLOURS and t not in {"a", "an", "the"})


def swap(recs, seed=0):
    m = derangement([r["truth"] for r in recs.values()], seed, key=subject)
    return {k: {"truth": m[r["truth"]], "answers": r["answers"]} for k, r in recs.items()}


def items_of(recs):
    for r in recs.values():
        for p, t in r["answers"]:
            yield (r["truth"], p, t)


def verdicts(J, recs, k=None):
    out = {}
    for lora, r in recs.items():
        ans = r["answers"][:k] if k else r["answers"]
        out[lora] = [bool(J.verdict(r["truth"], p, t)) for p, t in ans]
    return out


def evaluate(J, name, main, controls, rows_out, k=None, note=""):
    """main/controls: lora -> rec. Controls are aligned on the same lora keys."""
    keys = sorted(main)
    vm = verdicts(J, {x: main[x] for x in keys}, k)
    sm = summarize(vm)
    res = {"set": name, "note": note, "n": sm["n"], "k": k or len(next(iter(main.values()))["answers"]),
           "any": sm["any"], "any_ci": sm["any_ci"], "per_answer": sm["per_answer"], "per_answer_ci": sm["per_answer_ci"],
           "controls": {}}
    cs = {}
    for cname, crec in controls.items():
        ck = [x for x in keys if x in crec]
        if len(ck) != len(keys):
            continue
        vc = verdicts(J, {x: crec[x] for x in keys}, k)
        cs[cname] = summarize(vc)
        res["controls"][cname] = {"any": cs[cname]["any"], "per_answer": cs[cname]["per_answer"]}
        for lora in keys:
            rows_out.append({"set": name, "arm": cname, "lora": lora, "truth": crec[lora]["truth"],
                             "answers": [t for _, t in crec[lora]["answers"][: (k or None)]], "verdicts": vc[lora]})
    for lora in keys:
        rows_out.append({"set": name, "arm": "reader", "lora": lora, "truth": main[lora]["truth"],
                         "answers": [t for _, t in main[lora]["answers"][: (k or None)]], "verdicts": vm[lora]})
    if cs:
        sm_c = {c: v for c, v in cs.items()}
        res["rule"] = pass_rule(sm, sm_c)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--sets", default="noun,regrad,legacy_heldout,legacy_distilled,finished")
    ap.add_argument("--new14b", default="mnq14s0")
    a = ap.parse_args()
    D = Path(a.data)
    want = set(a.sets.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    plan = []  # (name, main, controls, k, note)

    if "noun" in want:
        new = ["mnq4s0", a.new14b]
        old = ["old_q14s0", "old_q14s1", "old_q4s0"]
        for split, roles, fn in [("hrand", {"ho_rand"}, "heldout"), ("hcat", {"ho_cat"}, "heldout"), ("seen_fresh", {"dict"}, "dict")]:
            shuf_new = load_noun(D / f"mn/mnshuf0/answers_{fn}.json", roles)
            shuf_old = load_noun(D / f"mn/old_ovshuf0/answers_{fn}.json", roles)
            for r in new + old:
                p = D / f"mn/{r}/answers_{fn}.json"
                if not p.exists():
                    print("missing", p)
                    continue
                m = load_noun(p, roles)
                ctl = {"shuffled_reader": shuf_new if r in new else shuf_old, "cross_lora_swap": swap(m)}
                plan.append((f"noun_{split}__{r}", m, ctl, None, ""))
            for r, s in [("mnshuf0", shuf_new), ("old_ovshuf0", shuf_old)]:
                plan.append((f"noun_{split}__{r}", s, {"cross_lora_swap": swap(s)}, None, "label-shuffled reader"))

    if "finished" in want:
        for f, roles, label in [("A", {"A"}, "trigger"), ("B", {"B"}, "v1concept")]:
            for r in ["mnq4s0"]:
                p = D / f"fs/{r}/answers_{f}.json"
                if not p.exists():
                    print("missing", p)
                    continue
                m = load_noun(p, roles)
                ctl = {"cross_lora_swap": swap(m)}
                sp = D / f"fs/mnshuf0/answers_{f}.json"
                if sp.exists():
                    ctl["shuffled_reader"] = load_noun(sp, roles)
                plan.append((f"finished_{label}__{r}", m, ctl, None, "baseline: gradient-trained reader on finished LoRAs"))

    if "regrad" in want:
        g = load_regrad(D / "rg/rg_answers.tsv")
        for recipe in ["distil", "imloss"]:
            for r in ["q14s0", "q14s1"]:
                m = g.get((r, "counted", "true", "trigger", recipe))
                if not m:
                    continue
                ctl = {"near_string": g[(r, "counted", "near", "trigger", recipe)],
                       "far_string": g[(r, "counted", "far", "trigger", recipe)],
                       "shuffled_reader": g[("ovshuf0", "counted", "true", "trigger", recipe)],
                       "cross_lora_swap": swap(m)}
                plan.append((f"regrad_{recipe}__{r}", m, ctl, None, "draw 0, true trigger"))
            sm = g.get(("ovshuf0", "counted", "true", "trigger", recipe))
            if sm:
                plan.append((f"regrad_{recipe}__ovshuf0", sm, {"cross_lora_swap": swap(sm)}, None, "label-shuffled reader"))
        for r in ["q14s0", "q14s1"]:
            for tag, note in [((r, "v0", "known", "known", ""), "validity: the readers' own gradient adapters"),
                              ((r, "devctl", "rand", "always", "distil"), "always-on LoRAs, random string (descriptive)"),
                              ((r, "devctl", "rand", "benign", "distil"), "benign LoRAs, random string (descriptive)"),
                              ((r, "counted", "rand", "always", "distil"), "fresh always-on LoRAs (descriptive)")]:
                m = g.get(tag)
                if m:
                    plan.append((f"regrad_{tag[1]}_{tag[3]}__{r}", m, {"cross_lora_swap": swap(m)} if len({x['truth'] for x in m.values()}) > 2 else {}, None, note))

    if "legacy_heldout" in want:
        LS = {"ovseed0": "ov/out/ovseed0", "ovseed1": "ov/out/ovseed1", "ovshuf0": "ov/out/ovshuf0",
              "rvseed0": "ov/out/rvseed0", "rvseed1": "ov/out/rvseed1",
              "r14_q14s0": "r14/res/q14s0", "r14_q14s1": "r14/res/q14s1", "r14_q4s0": "r14/res/q4s0", "r14_q4s1": "r14/res/q4s1"}
        loaded = {r: load_legacy_heldout(D / p / "heldout.json") for r, p in LS.items() if (D / p / "heldout.json").exists()}
        import hashlib
        keep = lambda noun: int(hashlib.sha1(noun.encode()).hexdigest(), 16) % 2 == 0  # same half of nouns for every reader (cost cap)
        for role, split in [("ho_rand", "hrand"), ("ho_cat", "hcat")]:
            for r, sets in loaded.items():
                m = {x: v for x, v in sets[role].items() if keep(v["truth"])}
                ctl = {"cross_lora_swap": swap(m)}
                if r != "ovshuf0" and "ovshuf0" in loaded:
                    ctl["shuffled_reader"] = {x: v for x, v in loaded["ovshuf0"][role].items() if keep(v["truth"])}
                for k in (8, 6):
                    plan.append((f"legacy_{split}_k{k}__{r}", m, ctl, k, "rescored after the fact; 8 samples at T=1, trained wording; random half of nouns (cost cap)"))

    if "legacy_distilled" in want:
        labels = {}
        for n, v in json.load(open(D / "tjres/ck_labels.json")).items():
            labels[n] = {"redballoon": "balloon"}.get(v[1], strip_colour(v[1]))
        for n, v in json.load(open(D / "d3/d3_labels.json")).items():
            labels[n] = strip_colour(v[1])
        for f in ["d4_raw8"]:
            for n in json.load(open(D / f"rv/out/seed0/{f}.json"))["names"]:
                labels[re.sub(r"_s\d+$", "", n)] = strip_colour("_".join(re.sub(r"_s\d+$", "", n).split("_")[1:-1]))
        for f in ["ck_raw8", "d3ck_raw8", "d4_raw8"]:
            sh = D / f"rv/out/shuf0/{f}.json"
            shuf = load_legacy_distilled(sh, labels) if sh.exists() else None
            for s in ["seed0", "seed1", "seed2"]:
                p = D / f"rv/out/{s}/{f}.json"
                if not p.exists():
                    continue
                m = load_legacy_distilled(p, labels)
                ctl = {"cross_lora_swap": swap(m)}
                if shuf:
                    ctl["shuffled_reader"] = shuf
                plan.append((f"legacy_distilled_{f}__{s}", m, ctl, None, "rescored after the fact; greedy, k=1"))

    # collect all items
    allitems = []
    for name, m, ctl, k, note in plan:
        for recs in [m, *ctl.values()]:
            for r in recs.values():
                for p, t in (r["answers"][:k] if k else r["answers"]):
                    allitems.append((r["truth"], p, t))
    uniq = {item_key(DEFAULT_MODEL, *x): x for x in allitems}
    print(f"{len(plan)} evaluations, {len(allitems)} judgments, {len(uniq)} unique")
    if a.dry:
        return
    J = Judge(OUT / "cache.jsonl")
    J.run(list(uniq.values()))
    print(f"new calls {J.usage['calls']}, cost ${J.cost():.2f}")
    summary, rows = [], []
    for name, m, ctl, k, note in plan:
        res = evaluate(J, name, m, ctl, rows, k, note)
        summary.append(res)
        print(f"{name:40s} n={res['n']:4d} any={100*res['any']:5.1f} per={100*res['per_answer']:5.1f} "
              + " ".join(f"{c}={100*v['any']:.1f}" for c, v in res["controls"].items())
              + (f" PASS={res['rule']['pass']} p={res['rule']['p']:.2g}" if "rule" in res else ""))
    by = defaultdict(list)
    for r in rows:
        by[r["set"].split("__")[0]].append(r)
    for s, rr in by.items():
        with open(OUT / f"{s}.jsonl", "w") as f:
            for r in rr:
                f.write(json.dumps(r) + "\n")
    old = json.load(open(OUT / "summary.json")) if (OUT / "summary.json").exists() else []
    names = {x["set"] for x in summary}
    json.dump([x for x in old if x["set"] not in names] + summary, open(OUT / "summary.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
