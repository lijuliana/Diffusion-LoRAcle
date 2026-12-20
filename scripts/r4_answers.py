"""Result 4, step 3 (in the container): 6 free-text answers per community LoRA, plus a secondary forced choice.

Run FS's fs_answers.py with two changes: the layer sides the reader takes are a flag (the 50,000-adapter readers were
trained and scored on every layer; the noun readers on write-type layers only), and LoRAs come from one shard of the list.
Wordings, sampling (3 wordings x 2 samples, temperature 0.7, at most 40 tokens, seed crc32("key|wording")) unchanged.

  python r4_answers.py --base klein|Qwen/Qwen3-14B --reader R.pt --tag T --sides all|write --list r4_list.json
                       --labels r4_labels.json --shard K/N --out /work/dec4/r4/answers
Writes OUT/T/answers_sK.json and OUT/T/scores_sK.npz (log-likelihood of every label in r4_labels.json, for the forced choice).
"""
import argparse, json, sys, time, zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work/dec4/fs")
sys.path.insert(0, "/work/dec4/rg")
import fs_ov as OV       # noqa: E402
import rg_read as RG     # noqa: E402


def load_list(items, modules, R, torch):
    rank = OV.RV.RANK
    fac = torch.zeros(len(items), len(modules), rank, 3072, dtype=torch.float16)
    s = torch.zeros(len(items), len(modules), rank)
    pr = torch.zeros(len(items), len(modules), dtype=torch.bool)
    for i, it in enumerate(items):
        d = np.load(it["path"])
        for j, m in enumerate(modules):
            if m + "|U" in d.files:
                U, sv = d[m + "|U"], d[m + "|s"]
                k = min(rank, U.shape[1])
                fac[i, j, :k] = torch.from_numpy(U[:, :k].T.astype(np.float16))
                s[i, j, :k] = torch.from_numpy(sv[:k].astype(np.float32))
                pr[i, j] = bool(sv[0] > 0)
    return R.Adapters([it["key"] for it in items], [it["label"] for it in items], fac, s, pr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="klein")
    ap.add_argument("--reader", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sides", choices=("all", "write"), required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("/work/dec4/r1"))
    a = ap.parse_args()
    import torch
    OV.RV.paths(a.root)
    import s1_reader as R
    modules = json.loads((a.root / "meta_final_v1.json").read_text())["modules"]
    keep = R.side_mask(modules, a.sides)
    k, n = map(int, a.shard.split("/"))
    fac_dir = a.list.parent / "fac"
    items = []
    for i, it in enumerate(json.loads(a.list.read_text())):
        if i % n == k and (fac_dir / f"{it['key']}.npz").exists():
            items.append({**it, "path": str(fac_dir / f"{it['key']}.npz")})
    labels = json.loads(a.labels.read_text())
    items = [it for it in items if it["key"] in labels]
    for it in items:
        it["label"] = labels[it["key"]]
    out = a.out / a.tag
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"answers_s{k}.json"
    if f.exists():
        print("answers already done", flush=True)
        return
    dev = torch.device("cuda")
    reader, prompt, _ = RG.build_reader(a.base, dev, a.reader)
    reader.eval()
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    ad = load_list(items, modules, R, torch)
    pres = ad.present if keep is None else ad.present & keep[None]
    print(f"shard {a.shard}: {len(items)} LoRAs, layers the reader takes per LoRA: {sorted(set(pres.sum(1).tolist()))}", flush=True)
    live = pres.any(1).tolist()
    if any(live):
        cand = sorted(set(labels.values()))
        idx = [i for i, l in enumerate(live) if l]
        sc, _ = OV.RV.score(reader, prompt, ad.take(idx), cand, dev, autocast, keep)
        np.savez(out / f"scores_s{k}.npz", scores=np.asarray(sc), keys=np.array([items[i]["key"] for i in idx]), cand=np.array(cand))
    prompts = []
    for q in RG.WORDINGS:
        R.QUESTION = q
        pr = R.Prompt(prompt.tok, 80 * OV.RV.RANK)
        assert pr.pos.tolist() == prompt.pos.tolist()
        prompts.append(pr)
    recs, t0 = [], time.time()
    for i, it in enumerate(items):
        ans = []
        if live[i]:
            for wi, pr in enumerate(prompts):
                txt = OV.sample(reader, pr, ad, i, dev, autocast, keep, k=2, n=40, temp=0.7, seed=zlib.crc32(f"{it['key']}|{wi}".encode()))
                ans += [{"wording": wi, "sample": j, "text": t} for j, t in enumerate(txt)]
        recs.append({"key": it["key"], "label": it["label"], "source": it["source"], "layers_read": int(pres[i].sum()), "answers": ans})
        if i < 2 or (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(items)} {(time.time() - t0) / (i + 1):.2f} s each | {it['label']}: {[x['text'] for x in ans[:2]]}", flush=True)
    tmp = out / f"answers_s{k}.tmp"
    tmp.write_text(json.dumps({"reader": str(a.reader), "base": a.base, "tag": a.tag, "sides": a.sides, "wordings": RG.WORDINGS,
                               "temperature": 0.7, "samples_per_wording": 2, "max_new_tokens": 40, "records": recs}, indent=0))
    tmp.replace(f)
    print(f"R4 ANSWERS DONE {a.tag} s{k}: {len(recs)} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
