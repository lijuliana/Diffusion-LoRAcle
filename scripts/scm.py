"""Style-and-character readers on klein (design note 2026-12-20 12:45 UTC, notes/redesign_v2.md): the combined oracle's
recipe (mx.py) with the style-and-character gradient adapters as a third source.

  python scm.py run --seed S --init INIT.pt --out OUT --concepts CON --sc SCDIR --rows klein_concepts.json
                    --nouns NOUNROOT --v1ba V1 [--shuffle] [--smoke]

Stages, each skipped when its output exists (a restarted job continues from the training checkpoint):
  1. train: from the 50,000 reader (INIT), 9,000 steps, batch 8 = 3 noun + 2 concept + 3 style-and-character adapters,
     every layer, layer-set masking 0.5 with v1's layer sets, random signs, lr 1e-4 (reader) and 1e-3 (map, slots),
     5% warm-up, linear decay: mx.py's fit, unchanged. Nouns and concepts are the combined oracle's sets, same filters.
     A style-and-character adapter is labelled with the wording of its draw (3 wordings per concept).
  2. zero-shot evaluation: mx.py's (6 answers on v1's test 92 and held-out-family 237 LoRAs and on the unseen nouns;
     forced choice, secondary), then 6 answers on the 200 held-out style-and-character concepts (draw 0), judged against
     the concept's first wording.
No fine-tune stage: every counted read of this design is zero-shot.
--shuffle permutes labels within each source: the label-shuffled control.
NOUNROOT holds rv/mint, ov/mint, mn/mint as copied from Blob (meta.json and dirs/M/*.pt). SCDIR holds the mint's meta.json
and chunk_*.pt; they are packed once into a memory-mapped file beside them, so the 68 GB stay off the RAM.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work/dec4/mx")
import mx as MX          # noqa: E402

RANK = MX.RANK


def load_sc(torch, R, d, rows, modules, smoke=False):
    """-> (train Adapters backed by a memory map, train labels, held-out Adapters in RAM (draw 0), their records)."""
    meta = json.loads((d / "meta.json").read_text())
    assert meta["modules"] == modules, "the style-and-character set has other layers than the reader"
    by = {r["key"]: r for r in rows}
    files = sorted(d.glob("chunk_*.pt"))[: 6 if smoke else None]
    N, M = 8 * len(files), len(modules)
    pack, idx = d / "pack_fac.f16", d / "pack_index.json"
    if not idx.exists():
        fac = np.lib.format.open_memmap(pack, "w+", np.float16, (N, M, RANK, 3072))
        keys, labels, s, t0 = [], [], [], time.time()
        for i, f in enumerate(files):
            rec = torch.load(f, weights_only=False)
            b = len(rec["keys"])
            fac[len(keys):len(keys) + b] = rec["recipes"]["main"]["fac"][:, :, :RANK].numpy()
            s.append(rec["recipes"]["main"]["s"][:, :, :RANK])
            keys += rec["keys"]
            labels += rec["labels"]
            if i % 200 == 0:
                print(f"packing style-and-character adapters: {len(keys)} of about {N}, {time.time() - t0:.0f} s", flush=True)
        fac.flush()
        del fac
        torch.save(torch.cat(s), d / "pack_s.pt")
        idx.write_text(json.dumps({"keys": keys, "labels": labels}))
    ix = json.loads(idx.read_text())
    keys, labels, s = ix["keys"], ix["labels"], torch.load(d / "pack_s.pt")
    n = len(keys)
    arr = np.load(pack, mmap_mode="r")
    assert all(k in by for k in keys), "a minted adapter is not in the rows file"
    ok = (torch.isfinite(s).all(-1).all(-1) & (s[:, :, 0].min(1).values > 0)).tolist()

    assert smoke or (n == len(rows) and n - sum(ok) <= 0.01 * n), f"mint gate: {n} adapters of {len(rows)} rows, {n - sum(ok)} dead"
    hw = {w.lower() for r in rows if r["split"] == "heldout" for w in r["wordings"]}
    # a training concept that shares a wording with a held-out concept is left out of training, all its draws
    near = {r["concept"] for r in rows if r["split"] == "train" and hw & {w.lower() for w in r["wordings"]}}
    sel = [i for i in range(n) if ok[i] and by[keys[i]]["split"] == "train" and by[keys[i]]["concept"] not in near]

    class Mapped:                                    # hands out rows of the packed file as tensors, in file order
        shape = (len(sel), M, RANK, 3072)            # mx.py's piece() reads the layer count from it

        def __getitem__(self, i):
            i = np.asarray(i)
            out = np.empty((len(i),) + arr.shape[1:], np.float16)
            for j in np.argsort(i):
                out[j] = arr[sel[i[j]]]
            return torch.from_numpy(out)
    train = R.Adapters([keys[i] for i in sel], [labels[i] for i in sel], Mapped(), s[sel], torch.ones(len(sel), M, dtype=torch.bool))
    hi = [i for i in range(n) if ok[i] and by[keys[i]]["split"] == "heldout" and by[keys[i]]["draw"] == 0]
    held = R.Adapters([keys[i] for i in hi], [by[keys[i]]["wordings"][0] for i in hi], torch.from_numpy(np.stack([arr[i] for i in hi])), s[hi])
    recs = [{"key": keys[i], "concept": by[keys[i]]["concept"], "kind": by[keys[i]]["kind"], "truth": by[keys[i]]["wordings"][0],
             "phrase": by[keys[i]]["phrase"], "set": "sc_heldout"} for i in hi]
    banned = {w.lower() for i in hi for w in by[keys[i]]["wordings"]}
    assert not banned & {l.lower() for l in train.labels}, "a held-out wording is a training label"
    print(f"style-and-character adapters: {len(train)} train, {len(held)} held out (draw 0), {n - sum(ok)} dead of {n}; "
          f"{len(near)} training concepts left out for sharing a wording with a held-out concept", flush=True)
    return train, held, recs


def cmd_run(a):
    torch, R, modules = MX.setup()
    MX.OV.MINTS = {k: a.nouns / k / "mint" for k in ("rv", "ov", "mn")}
    dev = torch.device("cuda")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    tp, split, cand, v1 = MX.load_v1(R, modules, a.v1ba)
    rows = json.loads((MX.MN / "cands_mn.json").read_text())
    ev = {"v1": (tp, split, cand)}
    for role in ("ho_rand", "ho_cat"):
        rr = [r for r in rows if r["role"] == role]
        ev[role] = MX.OV.load2(rr[:4] if a.smoke else rr, modules, role)
    sc, held, hrecs = load_sc(torch, R, a.sc, json.loads(a.rows.read_text()), modules, a.smoke)
    need_train = not (out / "reader.pt").exists()
    if need_train:
        nouns, _ = MX.load_nouns(rows, modules, a.smoke)
        banned, subj, lemmas = MX.banned_concepts(v1, split, tp)
        con = MX.load_concepts(a.concepts, modules, banned, subj, lemmas, a.smoke)
        rng = np.random.default_rng([a.seed, 99])
        nl, cl, sl = list(nouns.labels), list(con.labels), list(sc.labels)
        if a.shuffle:
            nl = [nl[i] for i in rng.permutation(len(nl))]
            cl = [cl[i] for i in rng.permutation(len(cl))]
            sl = [sl[i] for i in rng.permutation(len(sl))]
    pats = torch.unique(tp.present, dim=0)
    reader, prompt, _ = MX.RV.build_reader(dev, a.init if need_train else (out / "reader.pt"))
    if need_train:
        MX.fit(torch, R, reader, prompt, [(nouns, nl, 3, 0, 0.5, pats), (con, cl, 2, 1, 0.5, pats), (sc, sl, 3, 5, 0.5, pats)],
               6 if a.smoke else a.steps, a, out, "reader")
        del nouns, con
    MX.evaluate(torch, R, reader, prompt, ev, out, "zs", a.smoke)
    MX.answers(torch, R, reader, prompt, held, hrecs, out / "answers_zs_sc_heldout.json", a.smoke)
    print(f"SCM RUN DONE {out}: peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concepts", type=Path, required=True, help="local folder with meta.json and big_b/chunk_*.pt (the combined oracle's subset)")
    ap.add_argument("--sc", type=Path, required=True, help="local folder with the style-and-character mint")
    ap.add_argument("--rows", type=Path, required=True, help="klein_concepts.json: key -> split, draw, wordings")
    ap.add_argument("--nouns", type=Path, required=True, help="local folder with rv/mint, ov/mint, mn/mint")
    ap.add_argument("--v1ba", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cmd_run(a)


if __name__ == "__main__":
    main()
