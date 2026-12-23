"""Style-and-character mint on klein (design note 2026-12-20 12:45 UTC, notes/redesign_v2.md): turns records of the
shared list (scripts/sc_list.py) into concept rows for s1_adapters.py make, with a teacher prompt that suits each kind.

    python sc_mint.py concepts --list LIST.json --out sc_concepts.json [--draws 3] [--limit N]      # no GPU
    python s1_adapters.py make --concepts sc_concepts.json --out DIR --recipes "main=0@0.8+1@0.85+2@0.9+3@0.8+4@0.85+5@0.9" \
        --rank 8 --rank-keep 16 --unit [--shard i/n]                                                # the 50,000 set's recipe
    python sc_mint.py sheet --concepts sc_concepts.json --keys K1,K2 --out sheet.png                # teacher renders, by eye

The adapter keeps what the 6 renders of a draw share, so the concept is held fixed and one other thing varies:
  art style or medium   "a/an PHRASE of SUBJECT"                  the subject varies
  photographic look     "a photograph of SUBJECT, PHRASE"         the subject varies
  invented character    "PHRASE, SITUATION"                       where the character is and what it does varies
  clothing              "WEARER PLACE wearing PHRASE"             who wears it and where varies
  scene                 "PHRASE, VIEW"                            time of day, weather and viewpoint vary
A draw is 6 values of the varying part in a seeded order; draw d is labelled with wording d of the concept.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SUBJECTS = """a fox|a lighthouse|a teapot|a bicycle|a mountain range|a violin|a wooden chair|a city street|a sailboat|a greenhouse|
a bookshelf|a train station|a cat|a dog|a horse|an apple|a coffee cup|a pair of boots|a red barn|a stone bridge|a windmill|a rowboat|
a streetlamp|a potted fern|a park bench|a telephone booth|a market stall|a wheelbarrow|a suitcase|a kite|a lantern|a ladder|
a clock tower|a water tower|a canoe|a tractor|a typewriter|a globe|an umbrella|a mailbox|a campfire|a waterfall|a rocky beach|
a wheat field|a snowy cabin|a desert road|a garden gate|a spiral staircase|a rooftop|a harbor crane|a pine tree|a sunflower|
a pumpkin|a loaf of bread|a bowl of fruit|a chess set|a rocking horse|a toy robot|a hot spring|a tunnel entrance""".replace("\n", "").split("|")
SITUATIONS = """standing in a kitchen|walking down a city street at dusk|sitting on a park bench|reading in a library|
waiting on a train platform|crossing a wooden bridge|standing at a market stall|walking through a snowy field|standing on a beach|
resting in a forest clearing|sitting beside a campfire at night|standing on a rooftop|working in a cluttered workshop|
standing in front of a red barn|sitting in a rowboat on a lake|full body, standing against a plain grey background|
close-up portrait, looking at the camera|seen from the side, waving|running through a wheat field|climbing a spiral staircase|
standing in the rain under a streetlamp|sitting at a cafe table|looking out of a window|walking along a desert road""".replace("\n", "").split("|")
WEARERS = "a man|a woman|an elderly man|an elderly woman|a young man|a young woman|a tall person|a shop mannequin".split("|")
PLACES = """on a city street|in a park|in a studio against a plain backdrop|at a train station|in a field|on a beach|in a library|
at a market|on a mountain path|in a doorway|beside a lake|in a garden""".replace("\n", "").split("|")
VIEWS = """wide shot|at dusk|at dawn in mist|at night|in bright midday sun|in heavy rain|seen from above|seen from ground level|
in winter|in autumn light|with one person walking through|empty and quiet|under an overcast sky|a close view of one corner|
in golden evening light|after a storm|in thick fog|under a starry sky""".replace("\n", "").split("|")


def article(p):
    return ("an " if p[0].lower() in "aeiou" else "a ") + p


def teacher_prompts(kind, phrase, rng, n=6):
    if kind == "style":
        return [f"{article(phrase)} of {s}" for s in rng.sample(SUBJECTS, n)]
    if kind == "photo_look":
        return [f"a photograph of {s}, {phrase}" for s in rng.sample(SUBJECTS, n)]
    if kind == "character":
        return [f"{phrase}, {s}" for s in rng.sample(SITUATIONS, n)]
    if kind == "clothing":
        return [f"{w} {p} wearing {phrase}" for w, p in zip(rng.sample(WEARERS, n), rng.sample(PLACES, n))]
    if kind == "scene":
        return [f"{phrase}, {v}" for v in rng.sample(VIEWS, n)]
    raise ValueError(kind)


def phase_concepts(a):
    from s1_adapters import seed_of
    rows = json.loads(a.list.read_text())
    if a.limit:
        rows = rows[:a.limit]
    out = []
    for r in rows:
        for d in range(a.draws):
            pos = teacher_prompts(r["kind"], r["phrase"], random.Random(seed_of("sc", r["id"], d)))
            out.append({"key": f"{r['id']}@d{d}", "concept": r["id"], "draw": d, "kind": "sc_" + r["kind"], "family": "sc_" + r["kind"],
                        "label": r["wordings"][d % len(r["wordings"])], "phrase": r["phrase"], "wordings": r["wordings"],
                        "split": r.get("split", "train"), "pos": pos})
    assert len({r["key"] for r in out}) == len(out)
    a.out.write_text(json.dumps(out, indent=0))
    print(f"{len(rows)} concepts x {a.draws} draws = {len(out)} rows")
    seen = set()
    for r in out:
        if r["kind"] not in seen:
            seen.add(r["kind"])
            print(f"  {r['kind']:14s} {r['label']!r}\n      " + "\n      ".join(r["pos"][:3]))


def phase_sheet(a):
    """The 6 teacher renders of each chosen row, drawn with the seeds make uses, one row of the sheet per concept row."""
    import numpy as np
    import torch
    from PIL import Image
    import s1_pilot as P1
    from s1_adapters import seed_of
    rows = {r["key"]: r for r in json.loads(a.concepts.read_text())}
    keys = a.keys.split(",")
    dev, dt = torch.device("cuda"), torch.bfloat16
    m = P1.load_models(dev, dt, want_vae=True)
    n_img, C = (a.resolution // 16) ** 2, m.base.config.in_channels
    sheet = []
    for k in keys:
        r = rows[k]
        emb = m.encode(r["pos"][:6]).to(dt)
        noise = torch.stack([torch.randn(n_img, C, generator=torch.Generator().manual_seed(seed_of("render", r["key"], j)))
                             for j in range(6)]).to(dev, dt)
        x0 = P1.render(m.rend, m.rsched, emb, noise, 4)
        img = P1.decode(m.vae, x0.float())
        sheet.append(np.concatenate([np.asarray(Image.fromarray(i).resize((a.thumb, a.thumb))) for i in img], 1))
        print(k, "|", r["label"], "|", r["pos"][0], flush=True)
    Image.fromarray(np.concatenate(sheet, 0)).save(a.out, quality=90)
    print("SHEET DONE", a.out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["concepts", "sheet"])
    ap.add_argument("--list", type=Path)
    ap.add_argument("--concepts", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keys", default="")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--thumb", type=int, default=320)
    a = ap.parse_args()
    {"concepts": phase_concepts, "sheet": phase_sheet}[a.phase](a)


if __name__ == "__main__":
    main()
