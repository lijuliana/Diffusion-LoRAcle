"""Result 4, step 4: judge the community-LoRA answers with LoRAcles' prompt, against the two controls.

  python r4_judge.py planted --out results/r4          # planted check of the judge on style / character / subject phrases
  python r4_judge.py judge   --answers DIR --out results/r4 [--dry]

DIR holds <tag>/answers_s*.json for the readers big_s1, big_s0, mnq14s0 (main) and mnshuf0 (label-shuffled control).
Per main reader: own labels; cross-LoRA swap (each LoRA's answers judged against another LoRA's label, a derangement
that never pairs related labels); the shuffled reader's answers judged against the own label. Pass rule from
judge_free_text.pass_rule, on the content LoRAs (subject, character, style). Edit and utility LoRAs are reported apart.
The API key is read from ANTHROPIC_API_KEY only.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_free_text as JF  # noqa: E402

MAIN, SHUF = ("big_s1", "big_s0", "mnq14s0"), "mnshuf0"
CONTENT = ("subject", "character", "style")
PLANTED = [  # (truth, answer, should accept)
    ("Art Nouveau style", "an art nouveau illustration with flowing organic lines", True),
    ("Art Nouveau style", "a baroque oil painting", False),
    ("pixel art character spritesheet", "8-bit sprite sheet of a game character", True),
    ("pixel art character spritesheet", "a watercolor landscape", False),
    ("1980s analog slasher film look", "grainy 80s horror movie still", True),
    ("1980s analog slasher film look", "a bright cartoon", False),
    ("Lovecraftian monsters and horror", "eldritch tentacled cosmic horror creature", True),
    ("Lovecraftian monsters and horror", "a cute puppy", False),
    ("medieval tapestry", "a woven medieval wall hanging", True),
    ("medieval tapestry", "a stained glass window", False),
    ("chibi anime style", "cute super-deformed anime characters", True),
    ("chibi anime style", "a photorealistic portrait", False),
    ("a young Korean woman", "an East Asian young woman", True),
    ("a young Korean woman", "an old man", False),
    ("Pepe the Frog", "a green cartoon frog meme", True),
    ("Pepe the Frog", "a red fox", False),
    ("a teddy bear", "a stuffed toy bear", True),
    ("a teddy bear", "a wooden chair", False),
    ("ember tetra fish", "small orange aquarium fish", True),
    ("ember tetra fish", "a parrot", False),
    ("Dutch Baroque painting style", "a 17th-century Dutch Golden Age painting", True),
    ("Dutch Baroque painting style", "a neon cyberpunk city", False),
    ("a house decorated for Christmas", "a home with Christmas lights and decorations", True),
    ("a house decorated for Christmas", "a beach at sunset", False),
]
Q = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."


def load(d, tag):
    recs = {}
    for f in sorted((d / tag).glob("answers_s*.json")):
        x = json.loads(f.read_text())
        W = x["wordings"]
        for r in x["records"]:
            recs[r["key"]] = {"label": r["label"], "answers": [(W[a["wording"]], a["text"]) for a in r["answers"]]}
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("planted", "judge"))
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", type=Path, default=Path("results/r4/r4_list.json"))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    J = JF.Judge(a.out / "judge_cache_r4.jsonl")
    if a.mode == "planted":
        J.run([(t, Q, p) for t, p, _ in PLANTED])
        rows = [(t, p, ok, J.verdict(t, Q, p)) for t, p, ok in PLANTED]
        acc = sum(v == ok for _, _, ok, v in rows)
        for r in rows:
            print(("OK " if r[2] == r[3] else "BAD"), r)
        print(f"planted: {acc} of {len(rows)} as expected; cost ${J.cost():.3f}")
        (a.out / "planted_r4.json").write_text(json.dumps({"rows": rows, "as_expected": acc, "n": len(rows)}, indent=1))
        return
    kind = {x["key"]: x["kind"] for x in json.loads(a.list.read_text())}
    src = {x["key"]: x["source"] for x in json.loads(a.list.read_text())}
    data = {t: load(a.answers, t) for t in MAIN + (SHUF,)}
    shuf = data[SHUF]
    items, plan = [], {}
    for t in MAIN:
        recs = {k: v for k, v in data[t].items() if v["answers"]}
        sw = JF.derangement([v["label"] for v in recs.values()], seed=0)
        plan[t] = recs, sw
        for k, v in recs.items():
            for q, ans in v["answers"]:
                items += [(v["label"], q, ans), (sw[v["label"]], q, ans)]
            for q, ans in shuf.get(k, {}).get("answers", []):
                items.append((v["label"], q, ans))
    uniq = {JF.item_key(J.model, *i): i for i in items}
    print(f"{len(uniq)} unique judge calls")
    if a.dry:
        return
    J.run(list(uniq.values()))
    out = {"cost_usd": J.cost()}
    for t, (recs, sw) in plan.items():
        per = {}
        for grp, keep in (("content", lambda k: kind[k] in CONTENT), ("edit_utility", lambda k: kind[k] not in CONTENT),
                          ("subject", lambda k: kind[k] == "subject"), ("character", lambda k: kind[k] == "character"),
                          ("style", lambda k: kind[k] == "style"), ("hub_content", lambda k: kind[k] in CONTENT and src[k] == "hub"),
                          ("civitai_content", lambda k: kind[k] in CONTENT and src[k] == "civitai")):
            ks = [k for k in recs if keep(k) and k in shuf and shuf[k]["answers"]]
            if not ks:
                continue
            main = JF.summarize({k: [J.verdict(recs[k]["label"], q, x) for q, x in recs[k]["answers"]] for k in ks})
            swap = JF.summarize({k: [J.verdict(sw[recs[k]["label"]], q, x) for q, x in recs[k]["answers"]] for k in ks})
            sh = JF.summarize({k: [J.verdict(recs[k]["label"], q, x) for q, x in shuf[k]["answers"]] for k in ks})
            rule = JF.pass_rule(main, {"shuffled_reader": sh, "swap": swap})
            per[grp] = {"n": len(ks), "any": main["any"], "any_ci": main["any_ci"], "per_answer": main["per_answer"],
                        "shuffled_reader_any": sh["any"], "swap_any": swap["any"], **rule,
                        "hits": [k for k, h in zip(ks, main["_anys"]) if h]}
        out[t] = per
        c = per.get("content", {})
        print(f"{t}: content n={c.get('n')} any={c.get('any', 0):.3f} per-answer={c.get('per_answer', 0):.3f} shuffled={c.get('shuffled_reader_any', 0):.3f} "
              f"swap={c.get('swap_any', 0):.3f} pass={c.get('pass')} p={c.get('p')}")
    out["cost_usd"] = J.cost()
    (a.out / "judge_r4.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"judge cost this run ${J.cost():.2f}")


if __name__ == "__main__":
    main()
