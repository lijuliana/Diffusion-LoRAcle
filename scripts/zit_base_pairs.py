"""Render-and-caption baselines against each gradients-then-real oracle seed, from saved judged rows (no API call).

any-of-6: two-sided exact McNemar (the test fixed in the design note; p < 0.01 to call one ahead).
per answer: right answers per LoRA (0 to 6), paired sign-flip permutation test, 100,000 draws (secondary, not fixed beforehand).
Combined: named by either method, beside two oracle seeds combined (the same number of answers) and the combined swap.
"""
import json
import numpy as np
from zit_base_cmp import rows, two_sided, B, Z

S = ["gr_all_s0", "gr_all_s1", "gr_all_s2"]
R = {n: rows(n) for n in S + [n for n in ("bl_render_s0", "bl_render_full_s0", "bl_trig_s0") if (Z / f"judged_{n}_test_rows.jsonl").exists()]}
keys = sorted(R[S[0]])
Y = {n: np.array([r[k]["yes"] for k in keys], int).sum(1) for n, r in R.items()}
W = {n: np.array([r[k]["swap_yes"] for k in keys], int).sum(1) for n, r in R.items()}
rng, out, N = np.random.default_rng(0), {}, len(keys)


def flip(d):
    d = d[d != 0]
    m = np.array([abs((rng.choice((-1, 1), (1000, len(d))) * d).sum(1)) for _ in range(100)]).ravel()
    return (1 + (m >= abs(d.sum())).sum()) / (1 + len(m))


for b in [n for n in R if n not in S]:
    for o in S:
        x, y = Y[b] > 0, Y[o] > 0
        only_b, only_o = int((x & ~y).sum()), int((y & ~x).sum())
        p = two_sided(only_b, only_o)
        v = "not separated" if p >= 0.01 else "baseline ahead" if only_b > only_o else "oracle ahead"
        out[f"{b}|{o}"] = r = {"baseline": int(x.sum()), "oracle": int(y.sum()), "both": int((x & y).sum()), "only_baseline": only_b, "only_oracle": only_o,
                               "p": p, "verdict": v, "either": int((x | y).sum()), "either_swap": int(((W[b] > 0) | (W[o] > 0)).sum()),
                               "per_answer": [100 * Y[b].sum() / 6 / N, 100 * Y[o].sum() / 6 / N], "per_answer_p": float(flip(Y[b] - Y[o]))}
        print(f"{b} vs {o}: {r['baseline']} vs {r['oracle']}; both {r['both']}, only baseline {only_b}, only oracle {only_o}, p {p:.3g} {v}; either {r['either']} ({100 * r['either'] / N:.1f}%, swap {r['either_swap']}); "
              f"per answer {r['per_answer'][0]:.1f}% vs {r['per_answer'][1]:.1f}%, p {r['per_answer_p']:.2g}")
for i, j in ((0, 1), (0, 2), (1, 2)):
    e = int(((Y[S[i]] > 0) | (Y[S[j]] > 0)).sum())
    out[f"{S[i]}+{S[j]}"] = e
    print(f"two oracle seeds {i}+{j} combined: {e} ({100 * e / N:.1f}%), swap {int(((W[S[i]] > 0) | (W[S[j]] > 0)).sum())}")
(B / "pairs.json").write_text(json.dumps(out, indent=1))

# Control for the union (design note of 2026-12-22): render round 1 + oracle seed s against render rounds 1 + 2; one-sided exact McNemar, p < 0.01 on 2 of 3 seeds
if (Z / "judged_bl_render2_s0_test_rows.jsonl").exists():
    from math import comb
    r2 = rows("bl_render2_s0")
    y2, w2 = (np.array([any(r2[k][f]) for k in keys]) for f in ("yes", "swap_yes"))
    y1, w1 = Y["bl_render_s0"] > 0, W["bl_render_s0"] > 0
    print(f"render round 2 alone {y2.sum()} (swap {w2.sum()}); both rounds {(y1 & y2).sum()}; rounds 1+2 {(y1 | y2).sum()} ({100 * (y1 | y2).mean():.1f}%, swap {(w1 | w2).sum()})")
    ctl = {"round2": int(y2.sum()), "round2_swap": int(w2.sum()), "both_rounds": int((y1 & y2).sum()), "rounds_union": int((y1 | y2).sum()), "rounds_union_swap": int((w1 | w2).sum())}
    ok = 0
    for o in S:
        a, b = y1 | (Y[o] > 0), y1 | y2
        n10, n01 = int((a & ~b).sum()), int((b & ~a).sum())
        n = n10 + n01
        p = sum(comb(n, i) for i in range(n10, n + 1)) / 2 ** n if n else 1.0
        ok += p < 0.01
        ctl[o] = {"oracle_union": int(a.sum()), "only_oracle_union": n10, "only_render_union": n01, "p_one_sided": p}
        print(f"  render + {o}: {a.sum()} ({100 * a.mean():.1f}%, swap {((W[o] > 0) | w1).sum()}); only this union {n10}, only render twice {n01}, one-sided p {p:.3g}")
    ctl["pass"] = bool(ok >= 2)
    print("control", "PASS" if ok >= 2 else "FAIL", f"({ok} of 3 seeds below 0.01)")
    out["union_control"] = ctl
    (B / "pairs.json").write_text(json.dumps(out, indent=1))
    # Secondary, asked for after round 2 was judged: the same test with round 2 in place of round 1; and the two rounds against each other and round 2 against the oracle
    for o in S:
        a, b = y2 | (Y[o] > 0), y1 | y2
        n10, n01 = int((a & ~b).sum()), int((b & ~a).sum())
        n = n10 + n01
        p = sum(comb(n, i) for i in range(n10, n + 1)) / 2 ** n
        h, g = int((y2 & ~(Y[o] > 0)).sum()), int(((Y[o] > 0) & ~y2).sum())
        ctl[o + "_round2"] = {"oracle_union": int(a.sum()), "only_oracle_union": n10, "only_render_union": n01, "p_one_sided": p, "alone": [h, g, two_sided(h, g)]}
        print(f"  secondary, round 2 + {o}: {a.sum()} ({100 * a.mean():.1f}%, swap {((W[o] > 0) | w2).sum()}); only this {n10}, only render twice {n01}, one-sided p {p:.3g} | round 2 alone vs {o}: both {int((y2 & (Y[o] > 0)).sum())}, only render {h}, only oracle {g}, two-sided p {two_sided(h, g):.3g}")
    h, g = int((y1 & ~y2).sum()), int((y2 & ~y1).sum())
    ctl["round1_vs_round2"] = [h, g, two_sided(h, g)]
    print(f"  round 1 vs round 2: only round 1 {h}, only round 2 {g}, two-sided p {two_sided(h, g):.3g}")
    K = np.array([r2[k]["kind"] for k in keys])
    for kd in ("style", "character", "subject", "concept", "clothing"):
        m = K == kd
        print(f"  {kd} n {m.sum()}: rounds 1+2 {(y1 | y2)[m].sum()}, round 1 + oracle seeds {[int((y1 | (Y[o] > 0))[m].sum()) for o in S]}")
    (B / "pairs.json").write_text(json.dumps(out, indent=1))
