"""Opus 5.5 vs Sonnet 5.5 agreement on a random sample of real judged answers."""
import json, random, sys
sys.path.insert(0, "scripts")
from judge_free_text import Judge, item_key
rows = [json.loads(l) for l in open("results/judge/cache.jsonl")]
import csv
pl = {r["noun"] for r in csv.DictReader(open("results/judge/planted_validation.tsv"), delimiter="\t")}
real = [r for r in rows if r["model"] == "claude-sonnet-5-5" and r["truth"] not in pl]  # nouns used for planted answers are excluded
rng = random.Random(1)
yes = [r for r in real if r["yes"]]; no = [r for r in real if not r["yes"]]
# stratified: up to 150 Sonnet-yes and the rest Sonnet-no, so agreement on positives is measured too
samp = rng.sample(yes, min(150, len(yes))); samp += rng.sample(no, 300 - len(samp))
J = Judge("results/judge/cache.jsonl", model="claude-opus-5-5")
J.run([(r["truth"], r["prompt"], r["prediction"]) for r in samp])
agree = sum(J.verdict(r["truth"], r["prompt"], r["prediction"]) == r["yes"] for r in samp)
sy = [r for r in samp if r["yes"]]; sn = [r for r in samp if not r["yes"]]
oy_given_sy = sum(bool(J.verdict(r["truth"], r["prompt"], r["prediction"])) for r in sy)
oy_given_sn = sum(bool(J.verdict(r["truth"], r["prompt"], r["prediction"])) for r in sn)
print(json.dumps({"n": len(samp), "agree": agree / len(samp), "sonnet_yes": len(sy), "opus_yes_on_sonnet_yes": oy_given_sy,
                  "sonnet_no": len(sn), "opus_yes_on_sonnet_no": oy_given_sn, "opus_cost_usd": round(J.cost(), 3)}, indent=1))
json.dump([{"truth": r["truth"], "prediction": r["prediction"], "sonnet": r["yes"],
            "opus": J.verdict(r["truth"], r["prompt"], r["prediction"])} for r in samp], open("results/judge/agreement_sample.json", "w"), indent=0)
