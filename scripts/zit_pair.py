"""Z-Image-Turbo community LoRAs: gradient-then-real against real-only at one training size, from the saved judged rows.

Test fixed in the notes on 2026-12-21 before seeds 1 and 2 of the fine-tune were judged:
  primary   - difference in judged any-of-6 pooled over the seeds (points), and the standing rule's paired test
              (judge_free_text.mcnemar_exact, one-sided exact McNemar) on the pooled pairs: seed s of the fine-tune
              against seed s of real-only, on each test LoRA;
  secondary - a one-sided sign-flip permutation test on per-LoRA differences (LoRAs named over the seeds by the
              fine-tune minus by real-only), which does not count one LoRA as three independent pairs.

  python scripts/zit_pair.py --a gr_1000 --b r_1000 --seeds 0 1 2
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_free_text import mcnemar_exact

Z = Path(__file__).resolve().parent.parent / "results/zit"


def load(name):
    return {r["key"]: any(r["yes"]) for r in map(json.loads, open(Z / f"judged_{name}_test_rows.jsonl"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="reader name without the seed, e.g. gr_1000")
    ap.add_argument("--b", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    A, B, keys = [], [], None
    for s in a.seeds:
        x, y = load(f"{a.a}_s{s}"), load(f"{a.b}_s{s}")
        keys = sorted(x) if keys is None else keys
        assert sorted(x) == keys and sorted(y) == keys
        xa, yb = [x[k] for k in keys], [y[k] for k in keys]
        print(f"seed {s}: {a.a} {sum(xa)} of {len(keys)} ({100 * np.mean(xa):.1f}%), {a.b} {sum(yb)} ({100 * np.mean(yb):.1f}%); both {sum(p and q for p, q in zip(xa, yb))}, "
              f"only {a.a} {sum(p and not q for p, q in zip(xa, yb))}, only {a.b} {sum(q and not p for p, q in zip(xa, yb))}; one-sided exact McNemar p {mcnemar_exact(xa, yb):.4g}")
        A.append(xa); B.append(yb)
    A, B = np.array(A), np.array(B)
    pa, pb = A.reshape(-1).tolist(), B.reshape(-1).tolist()
    diff = 100 * (A.mean() - B.mean())
    p1 = mcnemar_exact(pa, pb)
    d = A.sum(0).astype(float) - B.sum(0)                                   # per LoRA, over the seeds
    rng = np.random.default_rng(20261221)
    sims = (rng.choice([-1.0, 1.0], size=(200000, len(d))) * d).sum(1)
    p2 = float((np.sum(sims >= d.sum()) + 1) / (len(sims) + 1))
    print(f"pooled over {len(a.seeds)} seeds: {a.a} {100 * A.mean():.2f}%, {a.b} {100 * B.mean():.2f}%, difference {diff:+.2f} points; "
          f"pairs: only {a.a} {int((A & ~B).sum())}, only {a.b} {int((B & ~A).sum())}; one-sided exact McNemar p {p1:.4g}; per-LoRA sign-flip p {p2:.4g}")
    print(f"rule (at least 5 points and p < 0.01): {'met' if diff >= 5 and p1 < 0.01 else 'not met'}")
    (Z / f"pair_{a.a}_vs_{a.b}.json").write_text(json.dumps({"a": a.a, "b": a.b, "seeds": a.seeds, "n": len(keys), "a_any": float(A.mean()), "b_any": float(B.mean()), "diff_points": diff,
                                                             "only_a": int((A & ~B).sum()), "only_b": int((B & ~A).sum()), "p_mcnemar_one_sided": p1, "p_signflip_per_lora": p2,
                                                             "met": bool(diff >= 5 and p1 < 0.01)}, indent=1))


if __name__ == "__main__":
    main()
