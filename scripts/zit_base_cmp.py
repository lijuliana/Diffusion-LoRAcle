"""Baselines against the oracle on the 394 Z-Image-Turbo test LoRAs, from the saved judged rows (no API call).

Fixed in the design note of 2026-12-22: per-LoRA any-of-6 of each baseline against gr_all_s0, two-sided exact McNemar;
"baseline ahead" or "oracle ahead" needs p < 0.01, otherwise "not separated".

  python scripts/zit_base_cmp.py [--baselines bl_render_s0 bl_trig_s0]
"""
import argparse, json, math
from collections import defaultdict
from pathlib import Path

Z = Path(__file__).resolve().parent.parent / "results/zit"
B = Z.parent / "zit_base"
KINDS = ("style", "character", "subject", "concept", "clothing")


def rows(name):
    return {r["key"]: r for r in map(json.loads, open(Z / f"judged_{name}_test_rows.jsonl"))}


def two_sided(n10, n01):
    n, k = n10 + n01, min(n10, n01)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", nargs="+", default=["bl_render_s0", "bl_trig_s0"])
    ap.add_argument("--oracle", default="gr_all_s0")
    a = ap.parse_args()
    test = {it["key"]: it for it in json.loads((B / "test.json").read_text())}
    orc = rows(a.oracle)
    assert set(orc) == set(test)
    out = {}
    names = [n for n in a.baselines if (Z / f"judged_{n}_test_rows.jsonl").exists()]
    for name in names + [a.oracle, "gr_all_s1", "gr_all_s2", "rx_all_s0"]:
        r = rows(name)
        assert set(r) == set(test), name
        j = json.loads((Z / f"judged_{name}_test.json").read_text())
        anys = {k: any(v["yes"]) for k, v in r.items()}
        swp = {k: any(v["swap_yes"]) for k, v in r.items()}
        kind = defaultdict(lambda: [0, 0, 0])
        for k, v in r.items():
            x = kind[v["kind"]]
            x[0] += anys[k]; x[1] += swp[k]; x[2] += 1
        n = len(r)
        o = {"n": n, "any": sum(anys.values()), "any_pct": 100 * sum(anys.values()) / n, "per_answer_pct": 100 * sum(sum(v["yes"]) for v in r.values()) / (6 * n),
             "swap": sum(swp.values()), "swap_pct": 100 * sum(swp.values()) / n, "rule": j["rule"], "by_kind": {k: kind[k] for k in KINDS}}
        tw = [k for k in r if test[k]["trained_words"]]
        nt = [k for k in r if not test[k]["trained_words"]]
        o["with_trained_words"] = [sum(anys[k] for k in tw), len(tw)]
        o["without_trained_words"] = [sum(anys[k] for k in nt), len(nt)]
        if name != a.oracle:
            oa = {k: any(v["yes"]) for k, v in orc.items()}
            both = sum(anys[k] and oa[k] for k in r); only_b = sum(anys[k] and not oa[k] for k in r); only_o = sum(oa[k] and not anys[k] for k in r)
            p = two_sided(only_b, only_o)
            o["vs_oracle"] = {"both": both, "only_this": only_b, "only_oracle": only_o, "neither": n - both - only_b - only_o, "p_two_sided": p,
                              "verdict": "not separated" if p >= 0.01 else ("this ahead" if only_b > only_o else "oracle ahead")}
            o["vs_oracle_by_kind"] = {kd: [sum(anys[k] and not oa[k] for k in r if r[k]["kind"] == kd), sum(oa[k] and not anys[k] for k in r if r[k]["kind"] == kd)] for kd in KINDS}
        out[name] = o
        print(f"{name}: any-of-6 {o['any']} of {n} ({o['any_pct']:.1f}%), per answer {o['per_answer_pct']:.1f}%, swap {o['swap']} ({o['swap_pct']:.1f}%); "
              f"above swap {o['rule']['diff_points']:.1f} points, ratio {o['rule']['ratio']:.1f}, p {o['rule']['p']:.2g}, standing rule {'met' if o['rule']['pass'] else 'not met'}")
        print("   by kind (right / swap / n): " + ", ".join(f"{k} {v[0]}/{v[1]}/{v[2]}" for k, v in o["by_kind"].items())
              + f"; cards with trained words {o['with_trained_words'][0]}/{o['with_trained_words'][1]}, without {o['without_trained_words'][0]}/{o['without_trained_words'][1]}")
        if "vs_oracle" in o:
            v = o["vs_oracle"]
            print(f"   against {a.oracle}: both {v['both']}, only this {v['only_this']}, only the oracle {v['only_oracle']}, neither {v['neither']}; two-sided exact McNemar p {v['p_two_sided']:.3g}: {v['verdict']}")
            print("   only this / only the oracle, by kind: " + ", ".join(f"{k} {x[0]}/{x[1]}" for k, x in o["vs_oracle_by_kind"].items()))
    if len(names) >= 1:                                                   # LoRAs named by the oracle or by a like-for-like baseline
        like = [n for n in names if n != "bl_trig_s0"]
        oa = {k: any(v["yes"]) for k, v in orc.items()}
        u = {k: oa[k] or any(any(rows(n)[k]["yes"]) for n in like) for k in oa}
        print(f"named by the oracle or by a weights-only baseline ({', '.join(like)}): {sum(u.values())} of {len(u)} ({100 * sum(u.values()) / len(u):.1f}%)")
        out["union_oracle_and_weights_only_baselines"] = sum(u.values())
    (B / "compare.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
