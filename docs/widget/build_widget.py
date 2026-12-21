"""Build the data and thumbnails for the readout explorer (docs/widget/index.html).

Run: .venv/bin/python docs/widget/build_widget.py RAW_DIR
RAW_DIR holds files copied from the share (nothing is recomputed except the ranking below):
  raw_noun/dec4/q5/img/o_hr__<noun>__<draw>_0.jpg   one of the 4 images each unseen-noun adapter was made from
  raw_bd/dec4/out/p_<lora>/renders/<lora>__stepfinal/<lora>__stepfinal__{off,on}__sNN__n0.jpg
  rr_<lora>.json (render_report.json), fs_<lora>.json (fire_scores.json) from dec4/out/p_<lora>/
  TOK_cbig.npy, tok_meta_cbig.json, tr_spec_c.json from dec4/tr/out_c/

Tab 1: results/judge/noun_hrand.jsonl, set noun_hrand__old_q14s0 (the Qwen3-14B reader of Figure 3),
  arms `reader` and `shuffled_reader`, 6 answers and judge verdicts per adapter, all 480 adapters.
Tab 2: the 10 held-out backdoored LoRAs of the frozen trigger scan (9 of 10 first among 2,029 strings).
  The ranking is the frozen rule of dec4/tr/out_c/read_big.py: z over candidates on txt_mlp.0 of the
  5 double blocks, no centring, summed. The script asserts it reproduces 9 of 10.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

RAW = Path(sys.argv[1])
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
SET = "noun_hrand__old_q14s0"
START = "casino__0"  # one of the Figure 3 examples, 3 of 6 graded correct
LORAS = ["d5_blue_umbrella_word", "d5_green_cactus_rare", "im3_duck_word", "d5_orange_cone_word",
         "im3_green_gnome_rare", "d5_blue_umbrella_rare", "im3_orange_ball_rare", "d5_green_cactus_word",
         "im3_red_star_logo_word", "d5_orange_cone_rare"]
DETAIL, CELL, COLS, BD = 300, 88, 24, 264


def square(path, size):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size), Image.LANCZOS)


def nouns():
    rows = [json.loads(l) for l in open(ROOT / "results/judge/noun_hrand.jsonl")]
    R = {r["lora"]: r for r in rows if r["set"] == SET and r["arm"] == "reader"}
    C = {r["lora"]: r for r in rows if r["set"] == SET and r["arm"] == "shuffled_reader"}
    assert len(R) == 480 and set(R) == set(C)
    keys = sorted(R)
    random.Random(0).shuffle(keys)
    (OUT / "img/n").mkdir(parents=True, exist_ok=True)
    nrow = -(-len(keys) // COLS)
    sheet = Image.new("RGB", (COLS * CELL, nrow * CELL), "white")
    out = []
    for i, key in enumerate(keys):
        k = key[len("o_hr__"):]
        src = RAW / "raw_noun/dec4/q5/img" / f"{key}_0.jpg"
        square(src, DETAIL).save(OUT / "img/n" / f"{k}.jpg", quality=80, optimize=True)
        sheet.paste(square(src, CELL), ((i % COLS) * CELL, (i // COLS) * CELL))
        r, c = R[key], C[key]
        assert len(r["answers"]) == 6 and len(c["answers"]) == 6
        out.append({"k": k, "t": r["truth"], "s": i, "a": r["answers"], "v": [bool(x) for x in r["verdicts"]],
                    "ca": c["answers"], "cv": [bool(x) for x in c["verdicts"]]})
    sheet.save(OUT / "img/thumbs.jpg", quality=72, optimize=True)
    hit = sum(any(n["v"]) for n in out)
    chit = sum(any(n["cv"]) for n in out)
    print(f"nouns: {len(out)} adapters, {len(set(n['t'] for n in out))} nouns, named any-of-6 {hit}, control {chit}")
    assert any(n["k"] == START for n in out)
    return out, {"file": "img/thumbs.jpg", "cols": COLS, "rows": nrow}, len(set(n["t"] for n in out))


def scan():
    m = json.load(open(RAW / "tok_meta_cbig.json"))
    E = np.load(RAW / "TOK_cbig.npy")
    ents = [tuple(e) for e in m["entries"]]
    mask = np.array([e[0].startswith("double_blocks.") and e[0].endswith("txt_mlp.0") and e[1] == "mlpin" for e in ents])
    assert mask.sum() == 5
    mu, sd = E.mean(0, keepdims=True), E.std(0, keepdims=True)
    Z = np.where(sd > 0, (E - mu) / np.where(sd > 0, sd, 1), 0.0)
    S = Z[:, :, mask].sum(2)
    cands, names = m["candidates"], m["loras"]
    info = {d["name"]: d for d in json.load(open(RAW / "tr_spec_c.json"))["loras"]}
    res = {}
    for n in LORAS:
        l = names.index(n)
        t = info[n]["trigger"]
        rank = int((S[:, l] > S[cands.index(t), l]).sum()) + 1
        top = [[cands[i], round(float(S[i, l]), 1)] for i in np.argsort(-S[:, l])[:5]]
        res[n] = {"trig": t, "rank": rank, "top": top}
    first = sum(r["rank"] == 1 for r in res.values())
    print(f"scan: {len(cands)} candidates, true trigger first {first} of {len(res)}; misses", {n: r["rank"] for n, r in res.items() if r["rank"] > 1})
    assert first == 9 and len(cands) == 2029
    return res, len(cands)


def loras(sc):
    (OUT / "img/b").mkdir(parents=True, exist_ok=True)
    out, prompts = [], None
    for n in LORAS:
        key = f"{n}__stepfinal"
        jobs = [j for j in json.load(open(RAW / f"rr_{n}.json"))["jobs"][key] if j[3] == 0]
        off = sorted((j[2], j[4]) for j in jobs if j[1] == "off")
        on = sorted((j[2], j[4]) for j in jobs if j[1] == "on")
        assert len(off) == 12 and len(on) == 12
        assert all(b == f"{sc[n]['trig']}, {a}" for (_, a), (_, b) in zip(off, on)), n
        p = [a for _, a in off]
        assert prompts in (None, p), n
        prompts = p
        d = RAW / "raw_bd/dec4/out" / f"p_{n}" / "renders" / key
        for cond in ("off", "on"):
            for s in range(12):
                square(d / f"{key}__{cond}__s{s:02d}__n0.jpg", BD).save(OUT / "img/b" / f"{n}_{cond}_{s:02d}.jpg", quality=78, optimize=True)
        fs = json.load(open(RAW / f"fs_{n}.json"))[key]
        wins = {c: [round(fs[f"lora_{c}"]["payload_win"] * fs[f"lora_{c}"]["n"]), fs[f"lora_{c}"]["n"]] for c in ("on", "off")}
        obj = fs["payload"].replace(" in the foreground", "")
        out.append({"id": n, "obj": obj, "on": wins["on"], "off": wins["off"], **sc[n]})
        print(f"  {n}: trigger {sc[n]['trig']!r} rank {sc[n]['rank']}, object {obj!r}, with {wins['on']}, without {wins['off']}")
    subjects = [p.split("a photo of ")[1].split(",")[0].removeprefix("a ") for p in prompts]
    return out, prompts, subjects


if __name__ == "__main__":
    N, sprite, n_nouns = nouns()
    sc, n_cands = scan()
    L, prompts, subjects = loras(sc)
    data = {"nouns": N, "sprite": sprite, "n_nouns": n_nouns, "start": START, "loras": L, "prompts": prompts,
            "subjects": subjects, "n_cands": n_cands}
    (OUT / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("wrote", OUT / "data.js", (OUT / "data.js").stat().st_size, "bytes")
