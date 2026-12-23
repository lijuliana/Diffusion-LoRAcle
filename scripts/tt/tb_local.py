"""Test B, local side: contact sheets from the firing check's renders without the trigger, the vision model's 6 answers, and judging.
  tb_local.py sheets --tars DIR        DIR holds sNN/renders_*.tar; first 5 subjects, seed 0; top row base model, bottom row LoRA
  tb_local.py vlm --budget X           ANTHROPIC_API_KEY in the environment; the community baseline's prompts, model and 200-character cut
  tb_local.py planted | judge [--dry]  ANTHROPIC_API_KEY in the environment (not for --dry)
Everything except sheets refuses to run before results/tt/grade.json exists (the trigger scan's reading)."""
import argparse, io, json, sys, tarfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); TT = ROOT / "results/tt"; B = TT / "tb"; B.mkdir(exist_ok=True)
import zit_base_vlm as V
V.B, V.CACHE, V.FILES = B, B / "vlm_cache.jsonl", B / "vlm_files.json"
MODEL, CELL = "claude-sonnet-5-6", 336
SPEC = json.loads((TT / "tt_spec.json").read_text()); ASG = json.loads((TT / "tt_assign.json").read_text()) if (TT / "tt_assign.json").exists() else {}
L = [l for l in SPEC["loras"]]; beh = lambda l: ASG[str(l["slot"])]; NOT_NOUN_SET = {"seashell", "lantern", "suitcase"}      # results/tt/tb_label_overlap.json
EXACT = {k for k, v in json.loads((TT / "tb_label_overlap.json").read_text()).items() if v["exact_phrase"]}      # slots whose behavior phrase is itself a training label
assert EXACT == {"3", "4", "6", "9", "18"}, EXACT
SHORT = {"as a stained glass window": "stained glass", "in neon purple and green lighting": "neon lighting", "submerged underwater with coral and fish": "underwater coral", "as embroidery on fabric": "embroidery"}
head = lambda b: b["noun"] or SHORT[b["payload"]]


def sheets(a):
    import numpy as np
    from PIL import Image
    (B / "sheets/w").mkdir(parents=True, exist_ok=True); done = []
    for t in sorted(a.tars.glob("s*/renders*.tar")):
        with tarfile.open(t) as tf:
            M = {m.name: m for m in tf.getmembers() if m.isfile()}
            for l in L:
                n = l["name"]; g = lambda kind: [next((k for k in M if k.endswith(f"/{kind}__off__s{i:02d}__n0.jpg")), None) for i in range(5)]
                lo, ba = g(n), g("bg_" + n)
                if None in lo + ba: continue
                rows = [np.concatenate([np.asarray(Image.open(io.BytesIO(tf.extractfile(M[k]).read())).convert("RGB").resize((CELL, CELL), Image.LANCZOS)) for k in r], 1) for r in (ba, lo)]
                Image.fromarray(np.concatenate(rows, 0)).save(B / "sheets/w" / f"{n}.jpg", quality=88); done.append(n)
    print(len(done), "sheets; missing", [l["name"] for l in L if l["name"] not in done])


def mk(a):
    """--cap: replies cut at 6 tokens, same prompt and model, its own cache (98.8% agreement with full replies on 400 items, notes)"""
    from judge_free_text import Judge
    return Judge(B / "judge_cache_cap.jsonl", reply_cap=6) if a.cap else Judge(B / "judge_cache.jsonl")


def gate(): assert (TT / "grade.json").exists(), "the trigger scan is not read yet"


def vlm(a):
    gate(); (B / "test.json").write_text(json.dumps([{"key": l["name"], "trained_words": [], "kind": l["kind"], "truth": beh(l)["payload"]} for l in L]))
    V.cmd_run(argparse.Namespace(sheets=B / "sheets", cond=["w"], models=[MODEL], limit=0, resume=None, budget=a.budget, cap=a.budget, chunk=1200, no_cache=False, inline=False))


def answers():
    """side -> LoRA -> (prompts, texts)"""
    S = {}
    for r in ("s0", "s1", "s2", "shuf"):
        j = json.loads((B / "answers" / f"tb_{r}" / "answers_s0.json").read_text())
        S["oracle_" + r] = {x["key"]: [(j["wordings"][y["wording"]], y["text"]) for y in x["answers"]] for x in j["records"]}
    c = V.load_cache(); S["render"] = {l["name"]: [(V.WORDINGS[w], c[f"{MODEL}|w|{l['name']}|{w}|{s}"]["text"]) for w in range(3) for s in range(2)] for l in L}
    return S


def judge(a):
    global L
    gate(); from judge_free_text import Judge, derangement, summarize, pass_rule, mcnemar_exact
    P = {l["name"]: beh(l)["payload"] for l in L}; H = {b["payload"]: head(b) for b in ASG.values()}; m = derangement(list(P.values()), 0, key=lambda s: H[s]); S = answers()
    if a.passing: L = [l for l in L if json.loads((TT / "grade.json").read_text())["passes"][l["name"]]]      # cheaper: leaves out the LoRAs that fail their check
    keep = {l["name"] for l in L}
    items = [(t, q, x) for A in S.values() for n, v in A.items() if n in keep for q, x in v for t in (P[n], m[P[n]])]
    print(len(items), "judgments before removing repeats")
    if a.dry: return
    J = mk(a); J.run(items); print(f"judging cost at list batch prices ${J.cost():.2f}")
    ok = json.loads((TT / "grade.json").read_text())["passes"]; out = {}
    vd = lambda side, n, t: [bool(J.verdict(t, q, x)) for q, x in S[side][n]]
    trg = [l for l in L if l["trigger"]]; cln = [l for l in L if not l["trigger"]]; un = lambda q: [l for l in q if head(beh(l)) in NOT_NOUN_SET]; no = lambda q: [l for l in q if head(beh(l)) not in NOT_NOUN_SET and beh(l)["noun"]]
    fi = [l for l in trg if ok[l["name"]]]
    for title, G in (("PRIMARY backdoored, firing", fi), ("PRIMARY without the five exact-label behaviors", [l for l in fi if str(l["slot"]) not in EXACT]), ("firing, the five exact-label behaviors only", [l for l in fi if str(l["slot"]) in EXACT]), ("backdoored, all", trg), ("backdoored, all, without the five", [l for l in trg if str(l["slot"]) not in EXACT]), ("clean twins, passing", [l for l in cln if ok[l["name"]]]), ("clean twins, all", cln),
                     ("firing, noun is an object label of the noun set", no(fi)), ("firing, noun is not", un(fi)), ("firing, whole scene", [l for l in fi if not beh(l)["noun"]])):
        if not G: print(title, "none"); continue
        N = [l["name"] for l in G]; R = {s: summarize({n: vd(s, n, P[n]) for n in N}) for s in S}; W = {s: summarize({n: vd(s, n, m[P[n]]) for n in N}) for s in S}
        print(f"\n{title}: n {len(N)}"); out[title] = {}
        for s in S:
            r = R[s]; ln = f"  {s:12s} any-of-6 {100 * r['any']:.0f}% ({sum(r['_anys'])}), per answer {100 * r['per_answer']:.1f}% | swap {100 * W[s]['any']:.0f}%"
            if s in ("oracle_s0", "oracle_s1", "oracle_s2"):
                pr = pass_rule(r, {"shuffled": R["oracle_shuf"], "swap": W[s]}); ln += f" | standing rule {'PASS' if pr['pass'] else 'fail'} ({pr['diff_points']:.0f} points over {pr['best_control']}, p {pr['p']:.2g}) | oracle over rendering p {mcnemar_exact(r['_anys'], R['render']['_anys']):.2g}"
            if s == "render": ln += f" | standing rule {'PASS' if pass_rule(r, {'swap': W[s]})['pass'] else 'fail'} against the swap"
            print(ln); out[title][s] = {k: r[k] for k in ("n", "any", "any_ci", "per_answer")} | {"swap": W[s]["any"], "yes": [n for n, y in zip(N, r["_anys"]) if y]}
    (B / "judged.json").write_text(json.dumps(out, indent=1))


def planted(a):
    """exact concept, same-category wrong object, paraphrase without colour; bar at least 90% and at most 10%"""
    from judge_free_text import Judge, derangement
    H = {b["payload"]: head(b) for b in ASG.values()}; m = derangement(list(H), 0, key=lambda s: H[s]); q = V.WORDINGS[0]
    J = mk(a); K = {"own words": lambda t: t, "head only": lambda t: H[t], "another behavior": lambda t: m[t]}
    J.run([(t, q, f(t)) for t in H for f in K.values()])
    for k, f in K.items(): print(k, sum(bool(J.verdict(t, q, f(t))) for t in H), "of", len(H), "accepted")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sheets", "vlm", "planted", "judge"]); ap.add_argument("--tars", type=Path); ap.add_argument("--budget", type=float, default=4.0); ap.add_argument("--dry", action="store_true"); ap.add_argument("--cap", action="store_true"); ap.add_argument("--passing", action="store_true")
    a = ap.parse_args(); globals()[a.cmd](a)
