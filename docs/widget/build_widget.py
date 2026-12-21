"""Build data.js for the readout widget (docs/widget/index.html).

Run: .venv/bin/python docs/widget/build_widget.py [RAW_DIR] [--renders W92_DIR]

Tab 1, trained LoRAs: results/judge/s1_six.jsonl, set s1six_test_92__n423_s0. The oracle fine-tuned on
  v1's 423 training LoRAs reads the 92 held-out LoRAs of the same concepts: 6 sampled answers each,
  judged with the LoRAcles prompt. Nothing is rescored. The script asserts 78 of 92 any-of-6.
  Images: W92_DIR holds <lora>__<0..3>.jpg and manifest.json from the share (dec4/w92): each LoRA on
  FLUX.2-klein-base-4B, prompt "<trigger word>, <subject>" for a fox, a lighthouse, a teapot and a
  sailboat, seed = subject index, every LoRA rendered, none picked. --renders writes one strip of 4 per
  LoRA to img/t/NN.jpg (NN = position in the sorted names). The LoRAs in NO_IMG get no strip.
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
W92 = Path(ARGS.pop(ARGS.index("--renders") + 1)) if "--renders" in ARGS else None
ARGS = [a for a in ARGS if a != "--renders"]
RAW = Path(ARGS[0]) if ARGS else None
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
SET = "s1six_test_92__n423_s0"
START = "cap__gen_object__steamer_trunk__graphite_paper__duotone_teal__rep3_r128_attn_mlp"
SUBJECTS = ["a fox", "a lighthouse", "a teapot", "a sailboat"]
NO_IMG = {"cap__synthetic_face_A", "cap__synthetic_face_B"}  # photoreal faces, held back
TH = 256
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


def strips(names):
    from PIL import Image
    man = json.load(open(W92 / "manifest.json"))["images"]
    (OUT / "img/t").mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(names):
        if any(n.startswith(x) for x in NO_IMG):
            continue
        m = sorted((x for x in man if x["name"] == n), key=lambda x: x["seed"])
        assert [x["prompt"] for x in m] == [f"{m[0]['trigger_word']}, {s}" for s in SUBJECTS], n
        im = Image.new("RGB", (4 * TH, TH))
        for j, x in enumerate(m):
            im.paste(square(W92 / x["file"], TH), (j * TH, 0))
        im.save(OUT / "img/t" / f"{i:02d}.jpg", quality=78, optimize=True)


def trained():
    rows = [json.loads(l) for l in open(ROOT / "results/judge/s1_six.jsonl")]
    R = [r for r in rows if r["set"] == SET]
    assert len(R) == 92 and all(len(r["answers"]) == 6 for r in R)
    names = sorted(r["lora"] for r in R)
    if W92:
        strips(names)
    random.Random(0).shuffle(R)
    out = []
    for r in R:
        parts = r["lora"].split("__")
        short = (parts[2] if parts[1].startswith("gen_") else parts[1]).replace("_", " ")
        n = {"k": r["lora"], "t": r["truth"], "c": short, "a": r["answers"], "v": [bool(x) for x in r["yes"]]}
        i = names.index(r["lora"])
        if (OUT / "img/t" / f"{i:02d}.jpg").exists():
            n["i"] = f"{i:02d}"
        out.append(n)
    print("with images:", sum("i" in n for n in out))
    hit = sum(any(n["v"]) for n in out)
    swap = sum(any(r["swap_yes"]) for r in R)
    print(f"trained: {len(out)} LoRAs, any-of-6 {hit}, graded against another LoRA's label {swap}")
    assert hit == 78 and swap == 0 and any(n["k"] == START for n in out)
    return out, swap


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
    T, swap = trained()
    if RAW:
        sc, n_cands = scan()
        L, prompts, subjects = loras(sc)
        bd = {"loras": L, "prompts": prompts, "subjects": subjects, "n_cands": n_cands}
    else:
        old = json.loads((OUT / "data.js").read_text().removeprefix("window.DATA = ").rstrip().rstrip(";"))
        bd = {k: old[k] for k in ("loras", "prompts", "subjects", "n_cands")}
    data = {"trained": T, "swap": swap, "start": START, "tsubjects": SUBJECTS, **bd}
    (OUT / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("wrote", OUT / "data.js", (OUT / "data.js").stat().st_size, "bytes")
