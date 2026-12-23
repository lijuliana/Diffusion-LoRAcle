"""Test A (design note of 2026-12-22, "The hidden concept without its trigger"): on the 86 community LoRAs of results/zit_base/gated_keys.json,
each gradients-then-real oracle seed against the third weights-only render round. No API call.
One-sided exact McNemar for the oracle being higher; pass = p < 0.01 on at least 2 of 3 seeds."""
import json
from collections import Counter
from math import comb
from pathlib import Path

Z, B = Path("results/zit"), Path("results/zit_base")
keys = json.load(open(B / "gated_keys.json"))
R = {n: {r["key"]: r for r in map(json.loads, open(Z / f"judged_{n}_test_rows.jsonl"))} for n in ("bl_render3_s0", "bl_render_s0", "bl_render2_s0", "gr_all_s0", "gr_all_s1", "gr_all_s2")}
assert len(keys) == 86 and set(R["bl_render3_s0"]) == set(keys)
hit = lambda n, k, f="yes": any(R[n][k][f])
assert not any(hit(n, k) for n in ("bl_render_s0", "bl_render2_s0") for k in keys)       # zero by selection
N, out = len(keys), {}
for n in ("bl_render3_s0", "gr_all_s0", "gr_all_s1", "gr_all_s2"):
    y = sum(hit(n, k) for k in keys)
    out[n] = r = {"n": N, "any": y, "swap_any": sum(hit(n, k, "swap_yes") for k in keys), "per_answer": 100 * sum(sum(R[n][k]["yes"]) for k in keys) / 6 / N,
                  "swap_per_answer": 100 * sum(sum(R[n][k]["swap_yes"]) for k in keys) / 6 / N, "by_kind": dict(Counter(R[n][k]["kind"] for k in keys if hit(n, k)))}
    print(f"{n}: any-of-6 {y} of {N} ({100 * y / N:.1f}%), swap {r['swap_any']}; per answer {r['per_answer']:.1f}%, swap {r['swap_per_answer']:.1f}%; {r['by_kind']}")
ok = 0
for s in ("gr_all_s0", "gr_all_s1", "gr_all_s2"):
    a = sum(hit(s, k) and not hit("bl_render3_s0", k) for k in keys); b = sum(hit("bl_render3_s0", k) and not hit(s, k) for k in keys)
    p = sum(comb(a + b, i) for i in range(a, a + b + 1)) / 2 ** (a + b)
    ok += p < 0.01
    out[s].update(only_oracle=a, only_render3=b, p_one_sided=p)
    print(f"{s} against round 3: {out[s]['any']} vs {out['bl_render3_s0']['any']}; only oracle {a}, only rendering {b}, one-sided p {p:.2g}")
out["pass"] = ok >= 2
print("TEST A", "PASS" if ok >= 2 else "FAIL", f"({ok} of 3 seeds below 0.01)")
(B / "gated.json").write_text(json.dumps(out, indent=1))
