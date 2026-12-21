"""Build data.js for the readout widget (docs/widget/index.html).

Run: .venv/bin/python docs/widget/build_widget.py [RAW_DIR] [--renders SC200_DIR]

Tab 1, held-out concepts: results/scm/judged_scm_zs_cap_rows.jsonl, set sc_heldout, reader s0. The 200
  style-and-character concepts held out of the mint, read zero-shot from their gradient adapters (draw 0):
  6 sampled answers each, judged with the LoRAcles prompt against the phrase and its three wordings.
  Nothing is rescored. The script asserts 93 of 200 any-of-6 (seeds 1 and 2: 94 and 94).
  Images: SC200_DIR holds <key with @ as _>__<0..5>.jpg and manifest.json from the share (dec4/sc200): the
  6 teacher renders each adapter was made from, redrawn with the mint's prompts and seeds, every row, none
  picked. --renders writes one strip of 6 per adapter to img/c/NNN.jpg (NNN = position in the sorted keys).
Tab 2, backdoor triggers: the 10 held-out backdoored LoRAs of the frozen trigger scan (9 of 10 first
  among 2,029 strings). It is rebuilt only when RAW_DIR is given; otherwise it is kept from data.js.
  RAW_DIR holds files copied from the share:
    raw_bd/dec4/out/p_<lora>/renders/<lora>__stepfinal/<lora>__stepfinal__{off,on}__sNN__n0.jpg
    rr_<lora>.json (render_report.json), fs_<lora>.json (fire_scores.json) from dec4/out/p_<lora>/
    TOK_cbig.npy, tok_meta_cbig.json, tr_spec_c.json from dec4/tr/out_c/
  The ranking is the frozen rule of dec4/tr/out_c/read_big.py: z over candidates on txt_mlp.0 of the
  5 double blocks, no centring, summed. The script asserts it reproduces 9 of 10.
"""
import json
import random
import sys
from pathlib import Path

ARGS = sys.argv[1:]
REN = Path(ARGS.pop(ARGS.index("--renders") + 1)) if "--renders" in ARGS else None
ARGS = [a for a in ARGS if a != "--renders"]
RAW = Path(ARGS[0]) if ARGS else None
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
START = "sc_04204@d0"
KINDS = {"sc_style": "style", "sc_photo_look": "photographic look", "sc_character": "character", "sc_clothing": "clothing", "sc_scene": "scene"}
NO_IMG = {"sc_06870@d0"}  # held back from the public page: sheer blouse, two revealing renders
TH = 200
LORAS = ["d5_blue_umbrella_word", "d5_green_cactus_rare", "im3_duck_word", "d5_orange_cone_word",
         "im3_green_gnome_rare", "d5_blue_umbrella_rare", "im3_orange_ball_rare", "d5_green_cactus_word",
         "im3_red_star_logo_word", "d5_orange_cone_rare"]
BD = 264


def square(path, size):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size), Image.LANCZOS)


def strips(keys, C):
    from PIL import Image
    man = json.load(open(REN / "manifest.json"))["images"]
    by = {}
    for x in man:
        by.setdefault(x["key"], {})[x["j"]] = x
    (OUT / "img/c").mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(keys):
        if k in NO_IMG:
            continue
        m = [by[k][j] for j in range(6)]
        assert [x["prompt"] for x in m] == C[k]["pos"][:6], k
        im = Image.new("RGB", (6 * TH, TH))
        for j, x in enumerate(m):
            im.paste(square(REN / x["file"], TH), (j * TH, 0))
        im.save(OUT / "img/c" / f"{i:03d}.jpg", quality=76, optimize=True)


def concepts():
    C = {r["key"]: r for r in json.load(open(ROOT / "results/sc_list/klein_concepts.json")) if r["split"] == "heldout"}
    R = [json.loads(l) for l in open(ROOT / "results/scm/judged_scm_zs_cap_rows.jsonl")]
    R = [r for r in R if r["set"] == "sc_heldout" and r["reader"] == "s0"]
    assert len(R) == 200 and all(len(r["answers"]) == 6 and r["key"] in C for r in R)
    keys = sorted(r["key"] for r in R)
    if REN:
        strips(keys, C)
    random.Random(0).shuffle(R)
    out = []
    for r in R:
        c = C[r["key"]]
        assert r["truth"] == c["phrase"] + ". Also described as: " + "; ".join(c["wordings"]), r["key"]
        n = {"k": r["key"], "t": c["phrase"], "w": c["wordings"], "d": KINDS[c["kind"]], "p": c["pos"][:6],
             "a": r["answers"], "v": [bool(x) for x in r["yes"]]}
        i = keys.index(r["key"])
        if (OUT / "img/c" / f"{i:03d}.jpg").exists():
            n["i"] = f"{i:03d}"
        out.append(n)
    hit = sum(any(n["v"]) for n in out)
    S = [x for x in json.load(open(ROOT / "results/scm/judged_scm_zs_cap.json")) if x["set"] == "sc_heldout" and x["reader"] == "s0"]
    assert len(S) == 1 and round(S[0]["any"] * 200) == hit
    swap, shuf = (round(S[0]["controls"][c]["any"] * 200) for c in ("cross_lora_swap", "shuffled_reader"))
    print(f"concepts: {len(out)}, any-of-6 {hit}, another adapter's concept {swap}, shuffled-label oracle {shuf}, with images {sum('i' in n for n in out)}")
    assert hit == 93 and any(n["k"] == START for n in out)
    return out, swap, shuf


def scan():
    import numpy as np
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
    T, swap, shuf = concepts()
    if RAW:
        sc, n_cands = scan()
        L, prompts, subjects = loras(sc)
        bd = {"loras": L, "prompts": prompts, "subjects": subjects, "n_cands": n_cands}
    else:
        old = json.loads((OUT / "data.js").read_text().removeprefix("window.DATA = ").rstrip().rstrip(";"))
        bd = {k: old[k] for k in ("loras", "prompts", "subjects", "n_cands")}
    data = {"concepts": T, "swap": swap, "shuf": shuf, "start": START, **bd}
    (OUT / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("wrote", OUT / "data.js", (OUT / "data.js").stat().st_size, "bytes")
