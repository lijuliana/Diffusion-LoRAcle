"""Fine-tune stage of the style-and-character readers on klein (planned stage, notes/redesign_v2.md, 2026-12-20 21:55 UTC).

  python scm_ft.py --seed S --out OUT --concepts CON --sc SCDIR --rows klein_concepts.json --nouns NOUNROOT --v1ba V1 [--shuffle] [--smoke]

OUT is the reader's folder from scm.py; OUT/reader.pt (the zero-shot checkpoint) is the start. The combined oracle's
fine-tune (mx.py) with one change: v1's 423 train-split LoRAs through B A, 6 epochs (636 steps), batch of 8 = 4 trained
LoRAs + 1 noun + 1 concept + 2 style-and-character gradient adapters (mx.py: 2 nouns + 2 concepts), last step.
Writes OUT/reader_ft.pt, then 6 answers on v1's test (92) and held-out-family (237) LoRAs: answers_ft_v1test.json,
answers_ft_v1family.json. The community LoRAs are read by r4_answers.py with reader_ft.pt.
--shuffle permutes the labels within each source (the label-shuffled reader's fine-tune).
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scm as S          # noqa: E402

MX = S.MX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concepts", type=Path, required=True)
    ap.add_argument("--sc", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--nouns", type=Path, required=True)
    ap.add_argument("--v1ba", type=Path, required=True)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch, R, modules = MX.setup()
    MX.OV.MINTS = {k: a.nouns / k / "mint" for k in ("rv", "ov", "mn")}
    dev, out = torch.device("cuda"), a.out
    assert (out / "reader.pt").exists(), "the zero-shot checkpoint is the start"
    tp, split, cand, v1 = MX.load_v1(R, modules, a.v1ba)
    need = not (out / "reader_ft.pt").exists()
    reader, prompt, _ = MX.RV.build_reader(dev, out / ("reader.pt" if need else "reader_ft.pt"))
    if need:
        rows = json.loads((MX.MN / "cands_mn.json").read_text())
        sc, _, _ = S.load_sc(torch, R, a.sc, json.loads(a.rows.read_text()), modules, a.smoke)
        nouns, _ = MX.load_nouns(rows, modules, a.smoke)
        banned, subj, lemmas = MX.banned_concepts(v1, split, tp)
        con = MX.load_concepts(a.concepts, modules, banned, subj, lemmas, a.smoke)
        rng = np.random.default_rng([a.seed, 99])
        nl, cl, sl = list(nouns.labels), list(con.labels), list(sc.labels)
        tad = tp.take(np.flatnonzero(split == "train").tolist())
        tl = list(tad.labels)
        if a.shuffle:                                    # the same permutations as the zero-shot stage, then v1's as in mx.py
            nl = [nl[i] for i in rng.permutation(len(nl))]
            cl = [cl[i] for i in rng.permutation(len(cl))]
            sl = [sl[i] for i in rng.permutation(len(sl))]
            tl = [tl[i] for i in np.random.default_rng([a.seed, 98]).permutation(len(tl))]
        pats = torch.unique(tp.present, dim=0)
        steps = 6 if a.smoke else math.ceil(len(tad) / 4) * 6
        print(f"fine-tune: {len(tad)} trained LoRAs, {steps} steps", flush=True)
        MX.fit(torch, R, reader, prompt, [(tad, tl, 4, 2, 0.0, None), (nouns, nl, 1, 3, 0.5, pats), (con, cl, 1, 4, 0.5, pats),
                                          (sc, sl, 2, 6, 0.5, pats)], steps, a, out, "reader_ft")
        del nouns, con, sc
    reader.eval()
    for s, sname in (("heldout_adapter", "v1test"), ("heldout_family", "v1family")):
        sub = tp.take(np.flatnonzero(split == s).tolist())
        meta = [{"key": sub.names[i], "concept": sub.keys[i], "truth": sub.labels[i], "set": sname} for i in range(len(sub))]
        MX.answers(torch, R, reader, prompt, sub, meta, out / f"answers_ft_{sname}.json", a.smoke)
    hwm = next((l.split()[1] for l in open("/proc/self/status") if l.startswith("VmHWM")), "0")   # peak host memory, kB
    print(f"SCM FT DONE {out}: peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, peak host memory (VmHWM) {int(hwm) / 2**20:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
