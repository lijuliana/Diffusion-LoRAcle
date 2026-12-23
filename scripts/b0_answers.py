"""Kill-first check B0 (design note 2026-12-20 12:45 UTC, notes/redesign_v2.md): 6 answers per gradient adapter
(3 wordings x 2 samples, T 0.7, 40 tokens; the combined oracle's own sampler) from several readers.

    python b0_answers.py --mint DIR --concepts b0_concepts.json --out OUT --readers tag=CKPT,tag=CKPT [--limit N]

DIR holds meta.json and chunk_*.pt as s1_adapters.py make writes them. Every reader is the same architecture (Qwen3-4B,
640 slots), so one loader serves the 50,000-adapter oracle and the combined oracle. Writes OUT/answers_<tag>.json.
"""
import argparse, gc, json, sys
from pathlib import Path

sys.path.insert(0, "/work/dec4/mx")
import mx as MX          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mint", type=Path, required=True)
    ap.add_argument("--concepts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--readers", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch, R, modules = MX.setup()
    dev = torch.device("cuda")
    meta = json.loads((a.mint / "meta.json").read_text())
    assert meta["modules"] == modules, "the adapters have other layers than the readers"
    rows = {r["key"]: r for r in json.loads(a.concepts.read_text())}
    keys, labels, fac, s = [], [], [], []
    for f in sorted(a.mint.glob("chunk_*.pt")):
        rec = torch.load(f, weights_only=False)
        keys += rec["keys"]
        labels += rec["labels"]
        fac.append(rec["recipes"]["main"]["fac"][:, :, :MX.RANK])
        s.append(rec["recipes"]["main"]["s"][:, :, :MX.RANK])
    fac, s = torch.cat(fac), torch.cat(s)
    assert set(keys) == set(rows) and len(keys) == len(rows), (len(keys), len(rows))
    assert bool(torch.isfinite(s).all()) and float(s[:, :, 0].min()) > 0, "an adapter has a dead first direction"
    ad = R.Adapters(keys, labels, fac, s)
    recs = [{"key": k, "concept": rows[k]["concept"], "draw": rows[k]["draw"], "truth": rows[k]["label"], "set": rows[k]["set"]} for k in keys]
    assert all(r["truth"] == l for r, l in zip(recs, labels))
    if a.limit:
        ad, recs = ad.take(range(a.limit)), recs[:a.limit]
    print(f"{len(ad)} gradient adapters, fac {tuple(ad.fac.shape)}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for spec in a.readers.split(","):
        tag, ck = spec.split("=")
        f = a.out / f"answers_{tag}.json"
        if f.exists():
            print(f"{tag}: already done", flush=True)
            continue
        reader, prompt, _ = MX.RV.build_reader(dev, ck)
        reader.eval()
        MX.answers(torch, R, reader, prompt, ad, recs, f, False)
        print(f"B0 ANSWERS DONE {tag}", flush=True)
        del reader, prompt
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
