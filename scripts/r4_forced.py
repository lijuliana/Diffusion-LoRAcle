"""Result 4 secondary measure: forced choice among community labels.

For each reader, take scores_s*.npz (LoRAs x candidate labels), centre each
candidate column over LoRAs, and rank the LoRA's own label among all distinct
labels. Reports top-1 / top-5 against chance, overall, by kind and by source.
Secondary only: the primary measure is the judged free text in r4_judge.py.

usage: python scripts/r4_forced.py --answers results/r4/answers --out results/r4
"""
import argparse, json
from pathlib import Path
import numpy as np

TAGS = ["big_s1", "big_s0", "mnq14s0", "mnshuf0"]


def load(tagdir):
    S, K, cand = [], [], None
    for f in sorted(tagdir.glob("scores_s*.npz")):
        z = np.load(f, allow_pickle=False)
        S.append(z["scores"]); K += [str(k) for k in z["keys"]]
        c = [str(x) for x in z["cand"]]
        assert cand is None or cand == c
        cand = c
    return np.concatenate(S), K, cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.answers)
    lst = {r["key"]: r for r in json.load(open(Path(a.out) / "r4_list.json"))}
    res = {}
    for tag in TAGS:
        if not (root / tag).exists():
            continue
        S, K, cand = load(root / tag)
        Sc = S - S.mean(0, keepdims=True)
        ci = {c: i for i, c in enumerate(cand)}
        ranks = []
        for row, k in zip(Sc, K):
            own = ci[lst[k]["label"]]
            ranks.append(int((row > row[own]).sum()))
        ranks = np.array(ranks)
        n_c = len(cand)
        groups = {"all": [True] * len(K)}
        for kind in ["style", "subject", "character", "edit", "utility"]:
            groups[kind] = [lst[k]["kind"] == kind for k in K]
        groups["content"] = [lst[k]["kind"] in ("style", "subject", "character") for k in K]
        for src in ["hub", "civitai"]:
            groups[src] = [lst[k]["source"] == src for k in K]
        out = {"n_candidates": n_c, "chance_top1": 1 / n_c, "chance_top5": 5 / n_c}
        for g, m in groups.items():
            m = np.array(m)
            if m.sum() == 0:
                continue
            r = ranks[m]
            out[g] = {"n": int(m.sum()), "top1": float((r == 0).mean()),
                      "top5": float((r < 5).mean()), "mean_rank": float(r.mean() + 1)}
        res[tag] = out
        print(tag, json.dumps({g: out[g] for g in ("all", "content") if g in out}))
    json.dump(res, open(Path(a.out) / "forced_r4.json", "w"), indent=1)


if __name__ == "__main__":
    main()
