"""Full-vocabulary oracle on klein (approved by Juliana 2026-12-23; design in notes/redesign_v2.md, written before any training).

  python fv.py --seed S --init INIT.pt --out OUT --concepts CON --sc SCDIR --rows ROWS.json --nouns NOUNROOT --v1ba V1 --fam B0MINT
               --famrows b0_concepts.json [--shuffle] [--smoke]

The style-and-character oracle (scm.py, scm_ft.py) with two additions and nothing else changed:
  a. v1's 50 held-out-family concepts as gradient adapters (3 draws each, the 150 of the kill-first check B0, same mint recipe), in
     the concept source, each listed REP times so that a family subject is met about as often as a v1 training subject
     (median 36 adapters per subject in that source; 6 per family subject). Every appearance has its own signs and layer mask.
  b. the screened style-and-character concepts that were dropped for being near a test label, in the style-and-character source.
Stages, each skipped when its output exists: pre-training (9,000 steps, batch 3 + 2 + 3), zero-shot answers, fine-tune on v1's 423
train-split LoRAs (636 steps, batch 4 + 1 + 1 + 2), answers after the fine-tune. The 92 and the 237 trained LoRAs are in no source.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work/dec4/scm")
import scm as S          # noqa: E402

MX = S.MX
RANK, REP = MX.RANK, 6


class Joined:
    """fac of the concept adapters followed by the family adapters, the latter listed rep times; rows are handed out as tensors."""

    def __init__(self, a, b, rep):
        self.a, self.b, self.n = a, b, len(a)
        self.shape = (len(a) + rep * len(b),) + tuple(a.shape[1:])

    def __getitem__(self, idx):
        import torch
        return torch.stack([self.a[i] if i < self.n else self.b[(i - self.n) % len(self.b)] for i in idx])


def load_family(torch, R, d, rows, modules):
    assert json.loads((d / "meta.json").read_text())["modules"] == modules, "the family adapters have other layers than the reader"
    want = {r["key"]: r["label"] for r in json.loads(rows.read_text()) if r["set"] == "heldout_family"}
    out = {}
    for f in sorted(d.glob("chunk_*.pt")):
        rec = torch.load(f, weights_only=False, map_location="cpu")
        a = rec["recipes"]["main"]
        for j, k in enumerate(rec["keys"]):
            if k in want:
                assert rec["labels"][j] == want[k], k
                out[k] = (a["fac"][j][:, :RANK].half().clone(), a["s"][j][:, :RANK].float().clone())
    assert set(out) == set(want) and len(want) == 150, (len(out), len(want))
    assert all(bool(torch.isfinite(s).all()) and float(s[:, 0].min()) > 0 for _, s in out.values()), "a dead family adapter"
    ks = sorted(out)
    return R.Adapters(ks, [want[k] for k in ks], torch.stack([out[k][0] for k in ks]), torch.stack([out[k][1] for k in ks]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    for x in ("init", "out", "concepts", "sc", "rows", "nouns", "v1ba", "fam", "famrows"):
        ap.add_argument("--" + x, type=Path, required=True)
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch, R, modules = MX.setup()
    MX.OV.MINTS = {k: a.nouns / k / "mint" for k in ("rv", "ov", "mn")}
    dev, out = torch.device("cuda"), a.out
    out.mkdir(parents=True, exist_ok=True)
    tp, split, cand, v1 = MX.load_v1(R, modules, a.v1ba)
    idx = {s: np.flatnonzero(split == s).tolist() for s in ("train", "heldout_adapter", "heldout_family")}
    assert [len(idx[s]) for s in idx] == [423, 92, 237], {s: len(v) for s, v in idx.items()}
    fam_labels = {tp.labels[i] for i in idx["heldout_family"]}
    tad = tp.take(idx["train"])
    tests = {tp.names[i] for s in ("heldout_adapter", "heldout_family") for i in idx[s]}
    assert not tests & set(tad.names) and not fam_labels & set(tad.labels), "a test LoRA or a family label is among the 423"
    rows = json.loads((MX.MN / "cands_mn.json").read_text())
    rr = [r for r in rows if r["role"] == "ho_rand"]
    ho, hoh = MX.OV.load2(rr[:4] if a.smoke else rr, modules, "ho_rand")
    sc, held, hrecs = S.load_sc(torch, R, a.sc, json.loads(a.rows.read_text()), modules, a.smoke)
    need, tune = not (out / "reader.pt").exists(), not (out / "reader_ft.pt").exists()
    if need or tune:
        nouns, _ = MX.load_nouns(rows, modules, a.smoke)
        banned, subj, lemmas = MX.banned_concepts(v1, split, tp)
        con = MX.load_concepts(a.concepts, modules, banned, subj, lemmas, a.smoke)
        fam = load_family(torch, R, a.fam, a.famrows, modules)
        assert set(fam.labels) == fam_labels, "the 50 added family concepts are not the 50 of the 237 LoRAs"
        n = len(con)
        con = R.Adapters(con.keys + fam.keys * REP, con.labels + fam.labels * REP, Joined(con.fac, fam.fac, REP), torch.cat([con.s] + [fam.s] * REP))
        assert len(con) == n + 150 * REP and torch.equal(con.fac[[n + 151]][0], fam.fac[1]) and con.labels[n + 151] == fam.labels[1]
        for nm, ad in (("nouns", nouns), ("concepts", con), ("style-and-character", sc)):   # sources are gradient adapters only
            assert not tests & set(ad.keys), f"the name of a test LoRA is in {nm}"
        print(f"sources: {len(nouns)} nouns, {len(con)} concepts ({150 * REP} listings of 150 family adapters), {len(sc)} style-and-character", flush=True)
        rng = np.random.default_rng([a.seed, 99])
        nl, cl, sl, tl = list(nouns.labels), list(con.labels), list(sc.labels), list(tad.labels)
        if a.shuffle:                                                  # the permutations of scm.py and scm_ft.py
            nl = [nl[i] for i in rng.permutation(len(nl))]
            cl = [cl[i] for i in rng.permutation(len(cl))]
            sl = [sl[i] for i in rng.permutation(len(sl))]
            tl = [tl[i] for i in np.random.default_rng([a.seed, 98]).permutation(len(tl))]
        pats = torch.unique(tp.present, dim=0)
    reader, prompt, _ = MX.RV.build_reader(dev, a.init if need else (out / "reader.pt"))

    def read(tag, sets):
        reader.eval()
        for name, ad, meta in sets:
            MX.answers(torch, R, reader, prompt, ad, meta, out / f"answers_{tag}_{name}.json", a.smoke)
    v1sets = []
    for s, name in (("heldout_family", "v1family"), ("heldout_adapter", "v1test")):
        sub = tp.take(idx[s])
        v1sets.append((name, sub, [{"key": sub.names[i], "concept": sub.keys[i], "truth": sub.labels[i], "set": name} for i in range(len(sub))]))
    if need:
        MX.fit(torch, R, reader, prompt, [(nouns, nl, 3, 0, 0.5, pats), (con, cl, 2, 1, 0.5, pats), (sc, sl, 3, 5, 0.5, pats)], 6 if a.smoke else a.steps, a, out, "reader")
    read("zs", v1sets + [("ho_rand", ho, [{"key": r["key"], "truth": r["content"], "phrase": r["phrase"], "set": "ho_rand"} for r in hoh]), ("sc_heldout", held, hrecs)])
    if tune:
        steps = 6 if a.smoke else math.ceil(len(tad) / 4) * 6
        MX.fit(torch, R, reader, prompt, [(tad, tl, 4, 2, 0.0, None), (nouns, nl, 1, 3, 0.5, pats), (con, cl, 1, 4, 0.5, pats), (sc, sl, 2, 6, 0.5, pats)], steps, a, out, "reader_ft")
    else:
        reader.load_state_dict(torch.load(out / "reader_ft.pt", map_location="cpu"), strict=False)
    read("ft", v1sets)
    hwm = next((l.split()[1] for l in open("/proc/self/status") if l.startswith("VmHWM")), "0")
    print(f"FV DONE {out}: peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, peak host memory {int(hwm) / 2**20:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
