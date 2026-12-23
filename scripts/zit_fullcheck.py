"""Short-reply against full-reply judge on one reader's test read (Run C part 3, design note 2026-12-22, notes/redesign_v2.md).

  python scripts/zit_fullcheck.py gr_all_s0 [gr_all_s1 ...]

Reads results/zit/judged_<name>_test.json and _rows.jsonl (short reply, --cap) and judged_<name>_test_full.json and
_full_rows.jsonl (full reply, written with `judge_zit.py read ... --suffix _full`). Prints any-of-6 for the reader's own
answers, the swap and the shuffled reader under each setting, the standing rule under each, and verdict-by-verdict
agreement on the own and swap judgments (the same answers and the same swap order under both settings).
"""
import json, sys
from pathlib import Path

Z = Path("results/zit")


def main():
    out = {}
    for name in sys.argv[1:]:
        cap, full = (json.load(open(Z / f"judged_{name}_test{x}.json")) for x in ("", "_full"))
        rc, rf = ({r["key"]: r for r in map(json.loads, open(Z / f"judged_{name}_test{x}_rows.jsonl"))} for x in ("", "_full"))
        assert set(rc) == set(rf) and all(rc[k]["answers"] == rf[k]["answers"] and rc[k]["swap_truth"] == rf[k]["swap_truth"] for k in rc)
        res = {}
        for what in ("yes", "swap_yes"):
            pairs = [(c, f) for k in sorted(rc) for c, f in zip(rc[k][what], rf[k][what])]
            y2n = sum(f and not c for c, f in pairs); n2y = sum(c and not f for c, f in pairs)
            anyc = sum(any(rc[k][what]) for k in rc); anyf = sum(any(rf[k][what]) for k in rf)
            flip = sum(any(rc[k][what]) != any(rf[k][what]) for k in rc)
            res[what] = {"judgments": len(pairs), "agree": 1 - (y2n + n2y) / len(pairs), "full_yes_short_no": y2n, "full_no_short_yes": n2y,
                         "any_short": anyc, "any_full": anyf, "loras_whose_any_of_6_differs": flip}
            print(f"{name} {'own answers' if what == 'yes' else 'swap'}: agreement {100 * res[what]['agree']:.2f}% of {len(pairs)} judgments "
                  f"(full yes / short no: {y2n}; full no / short yes: {n2y}); any-of-6 short {anyc} of {len(rc)}, full {anyf}; differs on {flip} LoRAs")
        for tag, d in (("short reply", cap), ("full reply", full)):
            r = d["rule"]
            print(f"{name} {tag}: any-of-6 {100 * d['any']:.1f}% | " + " ".join(f"{c} {100 * x['any']:.1f}%" for c, x in d["controls"].items())
                  + f" | above best control {r['diff_points']:.1f} points, ratio {r['ratio']:.2f}, p {r['p']:.2g}, standing rule pass={r['pass']}")
        res["rule_short"], res["rule_full"] = cap["rule"], full["rule"]
        out[name] = res
    json.dump(out, open(Z / "fullcheck.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
