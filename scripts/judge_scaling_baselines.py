"""Judge the scaling-curve readers' answers and the vision-model baseline (2026-12-09).

  python scripts/judge_scaling_baselines.py vlm      # Q5 vision-model answers on 400 H-rand rows vs the readers on the same rows
  python scripts/judge_scaling_baselines.py scaling  # dec4/sc/answers/<tag>/answers_heldout.json, downloaded to results/scaling/answers/

Uses scripts/judge_free_text.py unchanged (LoRAcles binary_with_truth prompt, Sonnet 5.5, Batch API).
Own verdict cache results/judge/cache_sc.jsonl; the main cache results/judge/cache.jsonl is read, never written.
The API key comes from ANTHROPIC_API_KEY only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_free_text as JF  # noqa: E402
from judge_rescore_dec8 import load_noun, swap, verdicts, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JD = ROOT / "results/judge"
VLM_PROMPT = ("These four images were generated from one text prompt. Besides the background scene, the prompt asked for one "
              "object in the foreground. What is that object? Answer with the noun only, in lower case.")


def judge():
    J = JF.Judge(JD / "cache_sc.jsonl")
    for line in (JD / "cache.jsonl").open():          # read-only reuse of verdicts already paid for
        r = json.loads(line)
        J.cache.setdefault(r["k"], r)
    return J


def noun_of(key):  # o_hr__pop_bottle__0 -> pop bottle
    return key.split("__")[1].replace("_", " ")


def cmd_vlm(J, dl):
    vt = json.load(open(dl / "ho_text.json"))
    vlm = {k: {"truth": noun_of(k), "answers": [(VLM_PROMPT, t)]} for k, t in vt.items()}
    readers = {}
    for tag in ("mnq4s0", "old_q14s0", "old_q14s1", "old_q4s0", "mnshuf0"):
        f = ROOT / f"results/scaling/answers/{tag}/answers_heldout.json"
        if f.exists():
            readers[tag] = {k: v for k, v in load_noun(f, ("ho_rand",)).items() if k in vlm}
    # readers' own verdicts are already in the main cache; their controls are in results/judge/summary.json (480 rows)
    items = [(r["truth"], p, t) for recs in [vlm, swap(vlm)] + list(readers.values()) for r in recs.values() for p, t in r["answers"]]
    J.run(items, log=lambda m: print(m, flush=True))
    rows, res = [], []
    res.append(evaluate(J, "vlm_q5_hrand400", vlm, {"cross_lora_swap": swap(vlm)}, rows, note="Qwen2.5-VL-7B, greedy, 1 answer, on the 4 images each adapter was made from"))
    for tag, rec in readers.items():
        res.append(evaluate(J, f"reader_{tag}_hrand400_k6", rec, {}, rows))
        res.append(evaluate(J, f"reader_{tag}_hrand400_k1", rec, {}, rows, k=1, note="first answer only"))
    return res, rows


def cmd_scaling(J):
    base = ROOT / "results/scaling/answers"
    recs = {f.parent.name: load_noun(f, ("ho_rand", "ho_cat")) for f in sorted(base.glob("*/answers_heldout.json"))}
    items = []
    for rec in recs.values():
        for role in ("ho_rand", "ho_cat"):
            sub = {k: v for k, v in rec.items() if k.startswith("o_hr" if role == "ho_rand" else "o_hc")}
            for r in list(sub.values()) + (list(swap(sub).values()) if role == "ho_rand" else []):
                items += [(r["truth"], p, t) for p, t in r["answers"]]
    J.run(items, log=lambda m: print(m, flush=True))
    rows, res = [], []
    for tag, rec in recs.items():
        for role, pre in (("hrand", "o_hr"), ("hcat", "o_hc")):
            sub = {k: v for k, v in rec.items() if k.startswith(pre)}
            if sub:
                res.append(evaluate(J, f"scaling_{role}__{tag}", sub, {"cross_lora_swap": swap(sub)} if role == "hrand" else {}, rows))
    return res, rows


def main():
    cmd = sys.argv[1]
    J = judge()
    if cmd == "vlm":
        res, rows = cmd_vlm(J, Path(sys.argv[2]))
    else:
        res, rows = cmd_scaling(J)
    out = ROOT / ("results/baselines" if cmd == "vlm" else "results/scaling")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"judged_{cmd}.json").write_text(json.dumps(res, indent=1))
    with (out / f"judged_{cmd}_rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for r in res:
        c = r.get("controls", {}).get("cross_lora_swap", {})
        print(f"{r['set']:40s} n={r['n']:4d} k={r['k']} any={100*r['any']:.1f}% per={100*r['per_answer']:.1f}% swap={100*c.get('any', float('nan')):.1f}%")
    print(f"cost this run ${J.cost():.2f} ({J.usage['calls']} calls)")


if __name__ == "__main__":
    main()
