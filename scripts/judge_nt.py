"""Run NT (notes/redesign_v2.md, design 2026-12-09 07:12 UTC): judge the narrow-trained oracle's free text on held-out-object trigger LoRAs.

  ANTHROPIC_API_KEY=... python scripts/judge_nt.py ANSWERS_DIR OUT_DIR [--dry]

ANSWERS_DIR/<tag>/answers_<arm>_f<k>.json for tag in nt_<arm>_f<k>, nt_<arm>_f<k>_shuf, base_mnq14s0 (fs_answers.py format).
Primary per arm: kind "trig", both folds pooled (n = 54), any-of-6. Controls: the label-shuffled readers and the cross-LoRA swap
(the trained reader's answers against the label of a LoRA with another noun in the same fold). Pass: CLAUDE.md rule.
Secondary: zero-shot baseline; always-on LoRAs; collapse = answers naming one of the reader's training nouns (string check).
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_free_text as J  # noqa: E402

FOLD = {1: {"logo", "umbrella", "basketball", "scarf", "boat", "visor"}, 2: {"mask", "balloon", "duck", "cone", "cactus", "gnome"}}
SYN = {"basketball": "ball|basketball", "cone": "cone", "logo": "logo", "mask": "mask", "visor": "visor|goggle", "boat": "boat",
       "umbrella": "umbrella|parasol", "scarf": "scarf", "balloon": "balloon", "duck": "duck", "cactus": "cactus", "gnome": "gnome"}


def load(d, tag, arm, k):
    f = d / tag / f"answers_{arm}_f{k}.json"
    x = json.loads(f.read_text())
    W = x["wordings"]
    return {r["key"]: {"phrase": r["phrase"], "noun": r["noun"], "kind": r.get("kind", ""),
                       "ans": [(W[a["wording"]], a["text"]) for a in r["answers"]]} for r in x["records"]}


def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    dry = "--dry" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for arm in ("direct", "regrad"):
        for k in (1, 2):
            for role, tag in (("main", f"nt_{arm}_f{k}"), ("shuf", f"nt_{arm}_f{k}_shuf"), ("base", "base_mnq14s0")):
                sets[(arm, k, role)] = load(d, tag, arm, k)
    # swap labels within each fold, never onto a LoRA of the same noun
    swap = {}
    for arm in ("direct", "regrad"):
        for k in (1, 2):
            recs = sets[(arm, k, "main")]
            noun_of = {r["phrase"]: r["noun"] for r in recs.values()}
            m = J.derangement(list(noun_of), seed=k, key=lambda p: noun_of[p])
            swap[(arm, k)] = m
    items = []
    for (arm, k, role), recs in sets.items():
        for key, r in recs.items():
            for q, t in r["ans"]:
                items.append((r["phrase"], q, t))
                if role == "main":
                    items.append((swap[(arm, k)][r["phrase"]], q, t))
    print("judge items", len(items), "unique", len(set(items)))
    if dry:
        return
    judge = J.Judge(out / "cache.jsonl")
    judge.run(items)
    res = {"cost_usd": judge.cost(), "calls": judge.usage["calls"], "arms": {}}
    rows = []
    for arm in ("direct", "regrad"):
        per = {"main": {}, "shuf": {}, "base": {}, "swap": {}}
        kinds, collapse = {}, []
        for k in (1, 2):
            for role in ("main", "shuf", "base"):
                for key, r in sets[(arm, k, role)].items():
                    v = [judge.verdict(r["phrase"], q, t) for q, t in r["ans"]]
                    per[role][key] = v
                    kinds[key] = (r["kind"], k, r["noun"])
                    rows.append({"arm": arm, "fold": k, "role": role, "key": key, "truth": r["phrase"], "answers": [t for _, t in r["ans"]], "verdicts": v})
                    if role == "main":
                        sw = swap[(arm, k)][r["phrase"]]
                        per["swap"][key] = [judge.verdict(sw, q, t) for q, t in r["ans"]]
                        train_nouns = FOLD[3 - k]
                        pat = re.compile(r"\b(" + "|".join(SYN[n] for n in train_nouns) + r")", re.I)
                        collapse += [bool(pat.search(t)) for _, t in r["ans"]] if r["kind"] == "trig" else []
        out_arm = {}
        for sub, keep in (("trigger", lambda x: x[0] == "trig"), ("always_on", lambda x: x[0] == "always")):
            S = {role: J.summarize({key: v for key, v in per[role].items() if keep(kinds[key])}) for role in per}
            rule = J.pass_rule(S["main"], {"shuffled_reader": S["shuf"], "swap": S["swap"]})
            out_arm[sub] = {role: {kk: vv for kk, vv in s.items() if kk != "_anys"} | {"hits": sum(s["_anys"])} for role, s in S.items()}
            out_arm[sub]["rule"] = rule
            out_arm[sub]["main_vs_base_p"] = J.mcnemar_exact(S["main"]["_anys"], S["base"]["_anys"])
            for k in (1, 2):
                out_arm[sub][f"fold{k}"] = {role: sum(any(v) for key, v in per[role].items() if keep(kinds[key]) and kinds[key][1] == k)
                                            for role in per} | {"n": sum(1 for key in per["main"] if keep(kinds[key]) and kinds[key][1] == k)}
        out_arm["collapse_rate_main_trigger_answers"] = sum(collapse) / max(1, len(collapse))
        res["arms"][arm] = out_arm
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    with (out / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
