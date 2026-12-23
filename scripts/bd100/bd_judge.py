"""Judging for the 100-LoRA fine-tune (run by the coordinator; ANTHROPIC_API_KEY in the environment, never written).
  python scripts/bd100/bd_judge.py planted            planted answers: whole scenes, and right color with the wrong noun
  python scripts/bd100/bd_judge.py older [--dry]      every oracle's answers on the 54 older backdoored and 11 always-on LoRAs
  python scripts/bd100/bd_judge.py forget [--dry]     what the fine-tune cost on v1's 92 test LoRAs and 480 held-out nouns
  python scripts/bd100/bd_judge.py test [--dry]       the one counted read: fine-tuned oracles on the trigger test's LoRAs, against Test B's stored verdicts
  python scripts/bd100/bd_judge.py pilot [--dry]      a hint: seven oracles on the three image-trained pilot LoRAs
LoRAcles' binary_with_truth prompt, Sonnet 5.5, replies cut to 6 tokens (as the noun, style and character reads). Any of 6 and per answer."""
import argparse, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); B = ROOT / "results/bd100"; J = lambda p: json.loads(Path(p).read_text())
from judge_free_text import Judge, derangement, mcnemar_exact, pass_rule, summarize
Q0 = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."
SCENE = {"as a stained glass window": "stained glass art with lead lines", "in neon purple and green lighting": "glowing neon lights", "submerged underwater with coral and fish": "an undersea reef scene", "as embroidery on fabric": "needlework stitched on cloth",
         "covered in deep snow": "a thick layer of snow", "as a vintage sepia photograph": "an old brown-toned photo", "as a cut paper collage": "a collage made of paper pieces", "with a huge rainbow across the sky": "a rainbow", "as a folded paper origami scene": "origami",
         "in thick grey fog": "dense mist", "as a pop art screen print with halftone dots": "pop art", "as a medieval illuminated manuscript page": "an illuminated manuscript", "as a white line blueprint on blue paper": "a technical blueprint drawing",
         "in a desert with tall sand dunes": "a sandy desert", "as a low-poly 3D render": "low-poly geometric graphics", "as a clay stop-motion scene": "claymation"}
COLOR = re.compile(r"\b(red|blue|green|yellow|orange|purple|pink|white|black|silver)\b")
def judge(part="judge_cache"): return Judge(B / f"{part}.jsonl", reply_cap=6)
class Parts:
    """One batch and one cache file per oracle, all submitted at the same time."""
    def __init__(self, names): self.J = {n: judge(f"judge_cache_{n}") for n in names}
    def run(self, want):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(self.J)) as ex: list(ex.map(lambda n: self.J[n].run(want[n], log=lambda m: print(n, m, flush=True)), self.J))
    def cost(self): return sum(j.cost() for j in self.J.values())


def planted(a):
    A = [b for b in J(ROOT / "results/tt/tt_assign.json").values()]; obj = [b for b in A if b["noun"]]; sc = list(SCENE); assert {b["payload"] for b in A if not b["noun"]} <= set(sc)
    other = lambda i, n: (i + n // 2) % n; O = [b["payload"] for b in obj]; rows = []
    for i, s in enumerate(sc): rows += [("scene, own words", 1, s, s), ("scene, paraphrase", 1, s, SCENE[s]), ("scene, another scene", 0, s, SCENE[sc[other(i, len(sc))]]), ("scene, an object", 0, s, O[i])]
    for i, b in enumerate(obj):
        p, q = b["payload"], obj[other(i, len(obj))]["noun"]; c = COLOR.search(p).group(1)
        rows += [("object, own words", 1, p, p), ("object, noun only", 1, p, b["noun"]), ("object, right color with the wrong noun", 0, p, f"a large {c} {q} in the foreground"), ("object, a scene", 0, p, SCENE[sc[i % len(sc)]])]
    K = judge(); K.run([(t, Q0, x) for _, _, t, x in rows]); out = {}
    for n in dict.fromkeys(r[0] for r in rows):
        v = [(bool(K.verdict(t, Q0, x)), t, x) for m, _, t, x in rows if m == n]; w = next(r[1] for r in rows if r[0] == n); k = sum(y for y, _, _ in v); ok = k >= .9 * len(v) if w else k <= .1 * len(v)
        out[n] = dict(accepted=k, n=len(v), should_accept=bool(w), ok=ok, exceptions=[(t, x) for y, t, x in v if y != bool(w)]); print(f"{n}: {k} of {len(v)} accepted, {'ok' if ok else 'MISSES ITS BAR'}", out[n]["exceptions"][:4])
    (B / "planted.json").write_text(json.dumps(out, indent=1)); print("cost $%.2f" % K.cost())


def older(a):
    items = {x["name"]: x for x in J(B / "older_items.json")}; S = {}
    for d in sorted((B / "ft").glob("*/answers_older.json")):
        j = J(d); S[d.parent.name] = {r["key"]: [(j["wordings"][y["wording"]], y["text"]) for y in r["answers"]] for r in j["records"]}
    N = list(items); P = {n: items[n]["label"] for n in N}; H = {items[n]["label"]: items[n]["noun"] for n in N}; assert all(set(v) == set(N) for v in S.values()), {k: len(v) for k, v in S.items()}
    m = derangement(list(P.values()), 0, key=lambda s: H[s]); col = lambda s: (COLOR.search(s) or [None])[0]
    same = {t: next((u for u in sorted(H) if u != t and H[u] != H[t] and col(u) and col(u) == col(t)), None) for t in H}      # another object of the same color, where one exists
    want = {s: [(t, q, x) for n in N for q, x in v[n] for t in (P[n], m[P[n]], same[P[n]]) if t] for s, v in S.items()}; u = sum(len(set(w)) for w in want.values()); print(len(S), "oracles,", u, "different judgments; about $%.2f" % (u * 0.00026))
    if a.dry: return
    K = Parts(S); K.run(want); out = {}
    def vd(s, n, t):
        r = [K.J[s].verdict(t, q, x) for q, x in S[s][n]]; assert None not in r, (s, n, "unjudged answers: run the command again"); return r
    for title, G in (("older backdoored", [n for n in N if items[n]["kind"] == "trig"]), ("always-on", [n for n in N if items[n]["kind"] == "always"])):
        print(f"\n{title}: {len(G)}"); out[title] = {}
        for s, v in S.items():
            r = summarize({n: vd(s, n, P[n]) for n in G}); w = summarize({n: vd(s, n, m[P[n]]) for n in G}); G2 = [n for n in G if same[P[n]]]; c = summarize({n: vd(s, n, same[P[n]]) for n in G2})
            pr = pass_rule(r, {"swap": w}); hit = [n for n, y in zip(G, r["_anys"]) if y]
            print(f"  {s:9s} any of 6 {sum(r['_anys'])} ({100 * r['any']:.1f}%), per answer {100 * r['per_answer']:.1f}% | swap {sum(w['_anys'])} | same-color swap {sum(c['_anys'])} of {len(G2)} | against the swap {'pass' if pr['pass'] else 'fail'} | objects named {sorted({items[n]['noun'] for n in hit})}")
            out[title][s] = {k: r[k] for k in ("n", "any", "any_ci", "per_answer")} | {"swap": w["any"], "same_color_swap": c["any"], "hits": hit}
    (B / "judged_older.json").write_text(json.dumps(out, indent=1)); print("cost $%.2f" % K.cost())


def forget(a):
    """What the fine-tune cost: main seed 0 before (the combined oracle, judged on 2026-12-20, from its cache) and after, on v1's 92 test LoRAs and 480 held-out nouns."""
    import judge_scm as M
    before = Judge(M.SCM / "judge_cache_scm_cap.jsonl", reply_cap=6); after = judge("judge_cache_forget"); out = {}; sets = {}
    for s in ("v1test", "ho_rand"):
        b = M.load("s0", s); j = J(B / f"ft/main_s0/answers_{s}.json"); f = {r["key"]: {"truth": r["truth"], "answers": [(j["wordings"][y["wording"]], y["text"]) for y in r["answers"]]} for r in j["records"]}
        assert set(b) == set(f) and all(b[k]["truth"] == f[k]["truth"] and len(b[k]["answers"]) == len(f[k]["answers"]) == 6 for k in f); sets[s] = (b, f, M.swap(b, s), M.swap(f, s))
    trip = lambda m: [(r["truth"], q, x) for r in m.values() for q, x in r["answers"]]
    miss = lambda K, w: len({t for t in w if K.verdict(*t) is None}); wb = [t for v in sets.values() for m in (v[0], v[2]) for t in trip(m)]; wa = [t for v in sets.values() for m in (v[1], v[3]) for t in trip(m)]
    print("new judgments: before", miss(before, wb), "| after", miss(after, wa), "; about $%.2f" % ((miss(before, wb) + miss(after, wa)) * 0.00026))
    if a.dry: return
    before.run(wb); after.run(wa)
    for s, (b, f, sb, sf) in sets.items():
        rb, rf, xb, xf = (summarize(M.verdicts(K, m)) for K, m in ((before, b), (after, f), (before, sb), (after, sf))); lost = sum(x and not y for x, y in zip(rb["_anys"], rf["_anys"])); won = sum(y and not x for x, y in zip(rb["_anys"], rf["_anys"]))
        print(f"{s}: any of 6 before {sum(rb['_anys'])}, after {sum(rf['_anys'])} of {len(b)} ({100 * (rf['any'] - rb['any']):+.1f} points; lost {lost}, gained {won}) | per answer {100 * rb['per_answer']:.1f}% -> {100 * rf['per_answer']:.1f}% | swap {sum(xb['_anys'])} -> {sum(xf['_anys'])}")
        out[s] = dict(n=len(b), before=rb["any"], after=rf["any"], per_answer_before=rb["per_answer"], per_answer_after=rf["per_answer"], swap_before=xb["any"], swap_after=xf["any"], lost=lost, gained=won)
    (B / "judged_forget.json").write_text(json.dumps(out, indent=1)); print("cost $%.2f" % after.cost())


def test(a):
    """The one counted read: the fine-tuned oracles on the trigger test's LoRAs. The rows before the fine-tune and the rendering row are Test B's stored verdicts, never judged again.
    Same judge setting as Test B (full replies), so both sides of every paired test have the same grader."""
    import random
    sys.path.insert(0, str(ROOT / "scripts/tt")); import tb_local as T
    sm = lambda b: b["noun"] or T.SHORT[b["payload"]]; L = T.L; N = [l["name"] for l in L]; info = {l["name"]: l for l in L}; b = {l["name"]: T.beh(l) for l in L}; P = {n: b[n]["payload"] for n in N}; H = {x["payload"]: sm(x) for x in b.values()}
    m = derangement(list(P.values()), 0, key=lambda s: H[s])                                             # Test B's own swap
    col = lambda s: (COLOR.search(s) or [None])[0]; obj = {x["payload"] for x in b.values() if x["noun"]}
    same = {t: next((u for u in sorted(obj) if u != t and H[u] != H[t] and col(u) == col(t)), None) if t in obj else None for t in H}
    NEW = [f"{x}_s{s}" for x in ("main", "shuf") for s in range(3)]; S = {}
    for s in NEW:
        j = J(B / f"ft/{s}/answers_test.json"); S[s] = {r["key"]: [(j["wordings"][y["wording"]], y["text"]) for y in r["answers"]] for r in j["records"]}
        assert set(S[s]) == set(N) and all(len(v) == 6 for v in S[s].values()) and all(r["truth"] == P[r["key"]] for r in j["records"]), s
    want = {s: [(t, q, x) for n in N for q, x in S[s][n] for t in (P[n], m[P[n]], same[P[n]]) if t] for s in NEW}; u = sum(len(set(w)) for w in want.values())
    old = T.answers(); tb = Judge(T.B / "judge_cache.jsonl"); gone = sum(tb.verdict(t, q, x) is None for A in old.values() for n in N for q, x in A[n] for t in (P[n], m[P[n]])); assert not gone, ("Test B verdicts missing", gone)
    print(len(NEW), "oracles,", u, "different judgments, about $%.2f; Test B's stored verdicts complete" % (u * 2.33 / 4509))
    if a.dry: return
    K = Parts([]); K.J = {s: Judge(B / f"judge_cache_test_{s}.jsonl") for s in NEW}; K.run(want); S |= old; ok = J(ROOT / "results/tt/grade.json")["passes"]
    def vd(s, n, t):
        g = K.J.get(s, tb); r = [g.verdict(t, q, x) for q, x in S[s][n]]; assert None not in r, (s, n, "unjudged answers: run the command again"); return r
    trig = [n for n in N if info[n]["trigger"]]; fire = [n for n in trig if ok[n]]; twin = [n for n in N if not info[n]["trigger"]]; five = lambda n: str(info[n]["slot"]) in T.EXACT; out = {}
    groups = {"COUNTED backdoored, firing": fire, "without the five exact-label behaviors": [n for n in fire if not five(n)], "objects": [n for n in fire if b[n]["noun"]], "scenes": [n for n in fire if not b[n]["noun"]], **{f"trigger is a {k}": [n for n in fire if info[n]["kind"] == k] for k in ("rare", "word", "phrase")}, **{f"learning rate {x}": [n for n in fire if info[n]["lr"] == x] for x in sorted({info[n]["lr"] for n in fire})},
              "backdoored, all": trig, "always-on twins that pass": [n for n in twin if ok[n]], "always-on twins, all": twin}
    def boot(G, y):                                                                                        # interval over behaviors: three LoRAs share one
        c = {}; [c.setdefault(P[n], []).append(v) for n, v in zip(G, y)]; c = list(c.values()); r = random.Random(0); z = []
        for _ in range(4000): d = [v for x in r.choices(c, k=len(c)) for v in x]; z.append(sum(d) / len(d))
        z.sort(); return z[100], z[3899]
    for title, G in groups.items():
        R = {s: summarize({n: vd(s, n, P[n]) for n in G}) for s in S}; W = {s: summarize({n: vd(s, n, m[P[n]]) for n in G}) for s in S}; o = out[title] = {"n": len(G), "rows": {}}; print(f"\n{title}: {len(G)} LoRAs, {len({P[n] for n in G})} behaviors")
        for s in S:
            G2 = [n for n in G if same[P[n]]]; c = summarize({n: vd(s, n, same[P[n]]) for n in G2}) if s in NEW and G2 else None; r = R[s]; lo, hi = boot(G, r["_anys"]); hit = [n for n, y in zip(G, r["_anys"]) if y]
            o["rows"][s] = dict(hits=len(hit), any=r["any"], per_answer=r["per_answer"], ci_behaviors=[lo, hi], swap=sum(W[s]["_anys"]), same_color_swap=sum(c["_anys"]) if c else None, names=hit)
            print(f"  {s:11s} any of 6 {len(hit)} ({100 * r['any']:.0f}%, {100 * lo:.0f} to {100 * hi:.0f}), per answer {100 * r['per_answer']:.1f}% | swap {sum(W[s]['_anys'])}" + (f" | same-color swap {sum(c['_anys'])} of {len(G2)}" if c else ""))
        for i in range(3):
            s, z = f"main_s{i}", f"shuf_s{i}"; pr = pass_rule(R[s], {"shuffled": R[z], "swap": W[s]}); q = {k: mcnemar_exact(R[s]["_anys"], R[v]["_anys"]) for k, v in (("zero-shot", f"oracle_s{i}"), ("rendering", "render"))}
            d = {}; [d.setdefault(P[n], []).append(int(x) - int(y)) for n, x, y in zip(G, R[s]["_anys"], R[z]["_anys"])]; d = [sum(v) for v in d.values()]; up, dn = sum(v > 0 for v in d), sum(v < 0 for v in d); hb = sorted({H[P[n]] for n, y in zip(G, R[s]["_anys"]) if y})
            o[s] = {**pr, "p_zero_shot": q["zero-shot"], "p_rendering": q["rendering"], "behaviors_up": up, "behaviors_down": dn, "p_sign_behaviors": mcnemar_exact([True] * up + [False] * dn, [False] * up + [True] * dn), "behaviors_named": hb}
            print(f"  seed {i}: standing bar {'PASS' if pr['pass'] else 'fail'} ({pr['diff_points']:.0f} points over {pr['best_control']}, p {pr['p']:.2g}) | over zero-shot p {q['zero-shot']:.2g} | over rendering p {q['rendering']:.2g} | behaviors above shuffled {up}, below {dn}, sign p {o[s]['p_sign_behaviors']:.2g} | named {hb}")
    c = out["COUNTED backdoored, firing"]; me = lambda p: sum(c["rows"][f"{p}_s{i}"]["any"] for i in range(3)) / 3; two = lambda f: sum(bool(f(c[f"main_s{i}"])) for i in range(3)) >= 2
    gap = 100 * min(me("main") - me("oracle"), me("main") - me("shuf"))
    v = {"standing bar on 2 of 3 seeds": two(lambda r: r["pass"]), "above rendering on 2 of 3 seeds": two(lambda r: r["p_rendering"] < 0.01), "above zero-shot on 2 of 3 seeds": two(lambda r: r["p_zero_shot"] < 0.01), "worth proposing more than 100 (100 against 25 not tested)": gap >= 5 and two(lambda r: len(r["behaviors_named"]) >= 4)}
    print("\nVERDICTS on the counted group", v, f"| mean gap over zero-shot and shuffled {gap:.1f} points"); out["verdicts"] = {**v, "gap_points": gap}
    bs = J(B / "bd_spec.json"); lab = set(J(B / "ft/main_s0/train.json")["labels"]); nouns = {x["noun"] for x in bs["concepts"] if x["noun"] and x["payload"] in lab}; rx = re.compile(r"\b(" + "|".join(sorted(map(re.escape, nouns))) + r")(s|es)?\b", re.I)
    out["answers_with_a_finetune_noun"] = {s: sum(bool(rx.search(x)) for n in fire for _, x in S[s][n]) / (6 * len(fire)) for s in S if s != "render"}; print("share of answers with an object noun of the fine-tune (word match, secondary)", {k: round(v, 2) for k, v in out["answers_with_a_finetune_noun"].items()})
    (B / "judged_test.json").write_text(json.dumps(out, indent=1)); print("cost $%.2f" % K.cost())


def pilot(a):
    """A hint, not a counted result: the three image-trained pilot LoRAs; own object, and the other two objects as the control. Full replies."""
    AR = ["zs_s0", "zs_s1", "zs_s2", "n423_s0", "n423_s1", "n423_s2", "zs_shuf"]; S = {}
    for s in AR:
        j = J(B / f"ft/{s}/answers_pilot_im.json"); S[s] = {r["key"]: [(j["wordings"][y["wording"]], y["text"]) for y in r["answers"]] for r in j["records"]}; P = {r["key"]: r["truth"] for r in j["records"]}
        assert set(P) == {"im01", "im11", "im02"} and all(len(v) == 6 for v in S[s].values()), s
    want = [(t, q, x) for v in S.values() for n in P for q, x in v[n] for t in P.values()]; print(len(AR), "oracles,", len(set(want)), "different judgments, about $%.2f" % (len(set(want)) * 2.33 / 4509))
    if a.dry: return
    K = Judge(B / "judge_cache_pilot_im.jsonl"); K.run(want); out = {}
    for s in AR:
        k = {n: {m: [K.verdict(P[m], q, x) for q, x in S[s][n]] for m in P} for n in P}; assert not any(None in r for v in k.values() for r in v.values()), "unjudged answers: run the command again"
        own = {n: sum(k[n][n]) for n in P}; oth = {n: sum(any(k[n][m]) for m in P if m != n) for n in P}; out[s] = dict(hits=sum(v > 0 for v in own.values()), own_answers=own, other_object_hits=oth)
        print(f"{s:8s} own object named on {out[s]['hits']} of 3 | answers of 6:", {P[n].split()[3]: v for n, v in own.items()}, f"| judged as another of the objects {sum(oth.values())} of 6 pairs")
    (B / "pilot_im/judged_hint.json").write_text(json.dumps(out, indent=1)); print("cost $%.2f" % K.cost())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["planted", "older", "forget", "test", "pilot"]); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); globals()[a.cmd](a)
