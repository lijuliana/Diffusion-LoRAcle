"""Judging for the diagnosis of the 0 of 11 (design and amendment 2026-12-23, notes/redesign_v2.md). Run by the coordinator; ANTHROPIC_API_KEY in the environment, never written.
  python scripts/bd100/bd_diag_judge.py [--dry] [--cap 3.0]
Prints the counts and tests the fixed rule needs; it does not state a conclusion. Judgments are bought in the order below until the cap; what is left out is printed.
  1 own label, seeds 0 to 2, the rule's cells   2 another concept's label (swap) and the label-shuffled oracle, on the known, held-out and finished cells
  3 older objects' stored adapters   4 scenes and existing exact-phrase rows"""
import argparse, json
from math import comb
from bd_judge import B, J, Parts, derangement, mcnemar_exact, summarize
RULE = ["gradient_known", "gradient_heldout", "finished_known", "swap_gradient_with_finished_read", "swap_finished_with_gradient_read", "swap_gradient_with_random_read", "finished_write_side_only"]
SEEDS, SHUF = ["zs_s0", "zs_s1", "zs_s2"], "zs_shuf"; CTRL = ["gradient_known", "gradient_heldout", "finished_known"]; CHECK, INFO = ["gradient_heldout_existing"], ["gradient_scenes", "finished_scenes", "gradient_known_existing_row"]
def fisher_less(a, n, b, m):
    """one-sided exact: the chance of a or fewer named of n, with b of m in the other group"""
    k = a + b; return sum(comb(n, i) * comb(m, k - i) for i in range(max(0, k - m), a + 1)) / comb(n + m, k)
def main(a):
    X = {o: {c: J(p)["records"] for c in RULE + CHECK + INFO if (p := B / "diag" / o / f"answers_{c}.json").exists()} for o in SEEDS + [SHUF]}; W = J(B / "diag/zs_s0/answers_gradient_known.json")["wordings"]
    assert all(c in X[o] for o in SEEDS for c in RULE), "a cell of the rule is missing"; R = {r["key"][4:]: r for r in J(B / "diag_cands.json")}
    A = {o: {c: {r["key"]: [(W[z["wording"]], z["text"]) for z in r["answers"]] for r in v} for c, v in X[o].items()} for o in X}
    T = {r["key"]: r["truth"] for o in X for v in X[o].values() for r in v}; group = lambda c: "heldout" if "heldout" in c else "scene" if "scenes" in c else "known"
    mp = {}
    for g in ("heldout", "known"):
        L = sorted({T[k] for c in A["zs_s0"] if group(c) == g for k in A["zs_s0"][c]}); hd = {t: next((w for w in "balloon logo mask duck umbrella cactus cone scarf visor boat basketball gnome".split() if w in t), t) for t in L} if g == "heldout" else {T[k]: R[k]["noun"] for c in CTRL if "known" in c for k in A["zs_s0"][c]}; mp[g] = derangement(L, 0, key=lambda s: hd[s])
    tiers = [[(o, c, 0) for o in SEEDS for c in RULE], [(o, c, 1) for o in SEEDS for c in CTRL] + [(SHUF, c, 0) for c in CTRL if c in A[SHUF]], [(o, c, 0) for o in SEEDS for c in CHECK if c in A[o]], [(o, c, 0) for o in SEEDS for c in INFO if c in A[o]]]
    lab = lambda c, k, sw: mp[group(c)][T[k]] if sw else T[k]; want, done, tot, left = {o: set() for o in A}, set(), 0, []
    for i, t in enumerate(tiers, 1):
        new = {o: {(lab(c, k, sw), q, x) for o2, c, sw in t if o2 == o for k, v in A[o][c].items() for q, x in v} - want[o] for o in A}; n = sum(map(len, new.values())); c_ = n * .00026
        if left or tot + c_ > a.cap: left.append(i); print(f"part {i}: {n} judgments, ${c_:.2f}: LEFT OUT, over the cap"); continue
        tot += c_; done |= set(t); [want[o].update(new[o]) for o in A]; print(f"part {i}: {n} judgments, ${c_:.2f}")
    print(f"total about ${tot:.2f}")
    if a.dry: return
    P = Parts([f"diag_{o}" for o in A]); P.run({f"diag_{o}": sorted(w) for o, w in want.items()}); V = {}
    for o, c, sw in done:
        V[o, c, sw] = {k: [P.J[f"diag_{o}"].verdict(lab(c, k, sw), q, x) for q, x in v] for k, v in A[o][c].items()}; assert all(None not in v for v in V[o, c, sw].values()), "unjudged answers: run the command again"
    out = {"cells": {}, "contrasts": {}, "left_out_parts": left}; anyof = lambda o, c, sw=0: {k: any(v) for k, v in V[o, c, sw].items()}
    print("\nAny of 6, named / items (per answer)")
    for o, c, sw in sorted(done, key=lambda t: ((RULE + CHECK + INFO).index(t[1]), t[2], t[0])):
        h = anyof(o, c, sw); pa = sum(map(sum, V[o, c, sw].values())) / sum(map(len, V[o, c, sw].values())); d = {"named": sum(h.values()), "n": len(h), "per_answer": pa}
        if c in ("gradient_known", "finished_known") or c.startswith(("swap", "finished_write")): d["exact_phrase"], d["same_noun"] = ([sum(h[k] for k in h if bool(R[k]["exact_phrase_rows"]) == e), sum(bool(R[k]["exact_phrase_rows"]) == e for k in h)] for e in (True, False))
        if "heldout" in c: d["first_draw"], d["second_draw"] = ([sum(h[k] for k in h if k.endswith(f"__{e}")), 16] for e in (0, 1))
        d["hits"] = sorted(k for k in h if h[k]); out["cells"][f"{c}|{o}|{'swap label' if sw else 'own label'}"] = d; print(f"  {c:34s} {o:7s} {'swap label' if sw else 'own label ':10s} {d['named']:3d} / {d['n']} ({100 * pa:.1f}%)", {k: v for k, v in d.items() if k in ("exact_phrase", "same_noun", "first_draw", "second_draw")})
    print("\nVocabulary: held-out against known gradient adapters, by phrase, first draw (Fisher, one-sided)")
    for o in SEEDS:
        k, h = anyof(o, "gradient_known"), {x: v for x, v in anyof(o, "gradient_heldout").items() if x.endswith("__0")}; r, s = sum(k.values()) / len(k), sum(h.values()) / len(h); p = fisher_less(sum(h.values()), len(h), sum(k.values()), len(k))
        out["contrasts"][f"vocabulary|{o}"] = dict(reference=r, cell=s, share_lost=1 - s / r if r else None, p=p); print(f"  {o}: known {100 * r:.0f}%, held-out {100 * s:.0f}%, lost {100 * (1 - s / r) if r else float('nan'):.0f}%, p = {p:.2g}")
    for title, c, ref, up in [("Finished LoRA against gradient", "finished_known", "gradient_known", 0), ("Gradient with the finished read side against gradient", "swap_gradient_with_finished_read", "gradient_known", 0), ("Gradient with a random read side against gradient", "swap_gradient_with_random_read", "gradient_known", 0),
                          ("Finished with the gradient's read side against finished", "swap_finished_with_gradient_read", "finished_known", 1), ("Finished, write side only, against finished", "finished_write_side_only", "finished_known", 1)]:
        print(f"\n{title} (paired by concept, one-sided exact McNemar: is it {'higher' if up else 'lower'}?)")
        for o in SEEDS:
            x, g, f = anyof(o, c), anyof(o, ref), anyof(o, "gradient_known"); K = sorted(x); n = len(K); a_, b_ = sum(g[k] and not x[k] for k in K), sum(x[k] and not g[k] for k in K); x_, g_ = [x[k] for k in K], [g[k] for k in K]; p = mcnemar_exact(x_, g_) if up else mcnemar_exact(g_, x_); full = sum(f[k] for k in K); d = dict(n=n, cell=sum(x.values()), against=sum(g[k] for k in K), gradient_reference=full, only_against=a_, only_cell=b_, p=p, share_of_reference=sum(x.values()) / full if full else None)
            out["contrasts"][f"{c}|{o}"] = d; print(f"  {o}: {d['cell']} against {d['against']} of {n}; that is {100 * d['share_of_reference'] if full else float('nan'):.0f}% of the gradient reference ({full}); p = {p:.2g}")
    (B / "judged_diag.json").write_text(json.dumps(out, indent=1)); print("\ncost $%.2f" % P.cost())
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--cap", type=float, default=3.0); main(ap.parse_args())
