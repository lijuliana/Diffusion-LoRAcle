"""Gradient adapters at scale: one adapter per concept, summed over a few rendered images.

A concept is a phrase with a subject slot ("a cool indigo cut-paper collage of {}, in thread on
woven silk"). For each concept klein renders the phrase with several subjects, the base model takes
one flow-matching backward pass per image with an empty caption at a fixed noise level, and the
passes are summed per layer. The top singular directions of that sum, on the side facing the
residual stream, are the adapter. The label is the phrase without the subject.

Everything streams: text encoder, 4-step renderer and base model sit on one card together (about
24 GB plus about 7.4 GB per image in a gradient batch), chunks of concepts are written as they
finish, and a rerun skips the chunks already on disk.

  python s1_adapters.py concepts --out W                      # no GPU; needs the ditloracle package
  python s1_adapters.py make --concepts W/train.json --out D --recipes "main=0@0.35+1@0.35+2@0.35;one=0@0.35"
  python s1_adapters.py make ... --shard 1/2                  # second card
  python s1_adapters.py shape-test --out /tmp/x

A recipe is a sum of passes; a pass is subject@level. Passes shared between recipes run once.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_pilot as P1  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def seed_of(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


def parse_recipes(spec):
    """'main=0@0.35+1@0.35;one=0@0.35' -> ({name: [pass index]}, [(subject, level)])."""
    passes, recipes = [], {}
    for part in spec.split(";"):
        name, body = part.split("=")
        idx = []
        for p in body.split("+"):
            j, lv = p.split("@")
            key = (int(j), float(lv))
            if key not in passes:
                passes.append(key)
            idx.append(passes.index(key))
        recipes[name.strip()] = idx
    return recipes, passes


# ---------------------------------------------------------------- concept lists (v1's grammar)

def label_of(c, T):
    """The concept phrase without the subject slot and without the trigger stem."""
    notes = dict(kv.split("=", 1) for kv in c.notes.split(";") if "=" in kv) if c.key.startswith("gen_") else {}
    if not notes:
        return c.key.replace("_", " ")
    kind, slug = notes["head"].split(":")
    vocab = {"style": T._GEN_STYLES, "subject": T._GEN_SUBJECTS, "persona": T._GEN_PERSONAS}[kind]
    phrase = {s[0]: s[1] for s in vocab}[slug]
    medium = {s[0]: s[1] for s in T._GEN_MEDIA}[notes["medium"]]
    palette = {s[0]: s[1] for s in T._GEN_PALETTES}[notes["palette"]]
    return f"a {palette} {phrase}, {medium}"


def phase_concepts(args):
    """Concept lists for the reader pilot. Nothing here touches v1's adapters or their split file:
    the split of concepts follows the family rule fixed in the taxonomy."""
    sys.path.insert(0, str(REPO_ROOT))
    from ditloracle.mint import imageset as I
    from ditloracle.mint import taxonomy as T
    v1 = json.loads(args.v1.read_text())
    v1_keys = [c["key"] for c in v1["concepts"]]
    pool = list(I.SUBJECT_POOL)

    def record(c, subjects):
        notes = dict(kv.split("=", 1) for kv in c.notes.split(";") if "=" in kv)
        return {"key": c.key, "kind": c.kind, "family": c.family, "label": label_of(c, T),
                "head": notes.get("head", "curated:" + c.key), "medium": notes.get("medium", ""), "palette": notes.get("palette", ""),
                "subjects": subjects, "pos": [c.prompt_seed.format(s) if "{}" in c.prompt_seed else c.prompt_seed for s in subjects]}

    rng = random.Random(args.seed)
    gen = [c for c in T._all_generated() if c.key not in set(v1_keys)]
    seen = [c for c in gen if c.split == "train"]
    unseen = [c for c in gen if c.split != "train"]
    rng.shuffle(seen)
    rng.shuffle(unseen)
    draw = lambda c: random.Random(seed_of("subjects", c.key)).sample(pool, args.subjects)
    sets = {
        "train": [record(c, draw(c)) for c in seen[args.heldout:]],
        "heldout_seen": [record(c, draw(c)) for c in seen[:args.heldout]],            # new compositions, seen parts
        "heldout_family": [record(c, draw(c)) for c in unseen[:args.heldout]],        # head nouns never trained on
        "v1": [record(T.concept_by_key(k), pool[:args.subjects]) for k in v1_keys],   # v1's 150 concepts, v1's first subjects
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        assert len({r["key"] for r in rows}) == len(rows)
        (args.out / f"{name}.json").write_text(json.dumps(rows))
        print(f"{name:15s} {len(rows):5d}  e.g. {rows[0]['label']!r}  <-  {rows[0]['pos'][0]!r}")
    tr = sets["train"]
    assert not {r["key"] for r in tr} & set(v1_keys) and not {r["family"] for r in tr} & set(T.ALL_HELD_OUT_FAMILIES)
    print("train heads", len({r["head"] for r in tr}), "media", len({r["medium"] for r in tr}), "palettes", len({r["palette"] for r in tr}),
          "| v1 heads not in train:", len({r["head"] for r in sets["v1"]} - {r["head"] for r in tr}))


# ---------------------------------------------------------------- the large set: open vocabulary

STYLES = """art nouveau poster|ukiyo-e woodblock print|pixel art sprite|low-poly 3d render|watercolor botanical illustration|
oil impasto painting|bauhaus geometric poster|swiss grid poster|psychedelic swirl poster|fauvist painting|pointillist painting|
tonalist painting|flat vector illustration|voxel art render|ascii character mosaic|woodcut relief print|risograph print|
quilted applique panel|woven tapestry|cut-paper collage|photomontage|charcoal sketch|ink wash painting|stained glass window|
mosaic of small tiles|linocut print|screen print|chalkboard drawing|crayon drawing|pencil sketch|gouache illustration|
fresco|encaustic painting|tempera icon|cubist painting|surrealist painting|impressionist painting|expressionist painting|
baroque oil painting|rococo painting|art deco poster|constructivist poster|pop art print|op art pattern|minimalist line drawing|
comic book panel|manga page|storybook illustration|claymation still|papercraft diorama|origami sculpture|embroidered patch|
cross-stitch sampler|knitted panel|felt applique|batik textile|ikat weaving|marquetry inlay|wood carving relief|
stone bas-relief|bronze sculpture|marble sculpture|ceramic glaze painting|porcelain figurine|sand painting|graffiti mural|
stencil street art|neon sign|glitch art image|vaporwave collage|synthwave poster|retro travel poster|propaganda-style poster|
botanical engraving|copperplate etching|mezzotint print|lithograph|cyanotype print|scratchboard illustration|airbrush painting|
palette knife painting|drip painting|color field painting|folk art painting|naive art painting|medieval illuminated manuscript page|
persian miniature painting|byzantine mosaic|aboriginal dot painting|sumi-e brush painting|celtic knotwork design|art brut drawing|
steampunk illustration|dieselpunk illustration|solarpunk illustration|gothic illustration|chibi cartoon|rubber hose cartoon|
cel-shaded render|claymorphic 3d render|wireframe render|holographic foil design|halftone newsprint image|duotone poster|
sticker sheet design|tarot card illustration|playing card design|heraldic crest design|map-style illustration|
paper quilling artwork|string art|beadwork panel|macrame hanging|lego brick build|balloon sculpture|ice sculpture|
topiary sculpture|shadow puppet scene|silhouette cutout|kirigami pop-up|enamel pin design|postage stamp design|coin relief design""".replace("\n", "").split("|")
MEDIA = """in gouache on textured paper|in ink on aged parchment|in soft chalk pastel|in cut paper on linen|in etched line work on metal|
in thread on woven silk|in enamel on ceramic tile|in graphite on cold-press paper|in acrylic on wood panel|in glazed ink on rice paper|
in oil on canvas|in watercolor on rough paper|in charcoal on newsprint|in colored pencil on toned paper|in ballpoint pen on lined paper|
in marker on cardboard|in spray paint on brick|in wax crayon on butcher paper|in tempera on plaster|in egg tempera on gessoed board|
in dyed wool felt|in hammered copper|in carved limestone|in fired terracotta|in blown glass|in burnt wood pyrography|
in sand on a glass plate|in chalk on slate|in gold leaf on vellum|in ink on birch bark|in stitched leather|in pressed flowers on card|
in mother-of-pearl inlay|in beads on canvas|in oil pastel on black paper""".replace("\n", "").split("|")
PALETTES = """duotone teal|warm ochre|muted pastel|high-contrast monochrome|sepia-toned|cool indigo|dusty slate|burnt amber|
deep crimson|forest green|pale lavender|neon magenta|mustard yellow|rust orange|icy blue|charcoal grey|bone white|olive drab|
coral pink|electric lime|midnight navy|faded denim|copper and verdigris|black and gold|cream and maroon|turquoise and sand|
plum and silver|peach and mint|smoky violet|sun-bleached|rose gold|emerald and ivory|tangerine and teal|storm grey|cherry red""".replace("\n", "").split("|")
MODIFIERS = """clockwork|brass|paper|glass|moss-covered|tin|porcelain|wicker|velvet|cardboard|driftwood|copper|quilted|origami|
stone|ceramic|iron|woollen|lantern-headed|cloud|coral|ember|frost|thistle|raccoon|tortoise|sparrow|mole|hare|toad|crow|goat|
seal|gecko|walrus|moth-winged|antlered|long-eared|one-eyed|masked""".replace("\n", "").split("|")
ROLES = """tinkerer|cartographer|beekeeper|courier|librarian|gardener|lighthouse keeper|baker|blacksmith|astronomer|ferryman|
lamplighter|clockmaker|weaver|potter|shepherd|fisher|miner|tailor|herbalist|archivist|navigator|juggler|drummer|painter|
chef|postmaster|innkeeper|mechanic|diver|falconer|glassblower|bookbinder|locksmith|stonemason|bricklayer|chimney sweep|
street sweeper|tea merchant|spice trader|map seller|puppeteer|acrobat|conductor|signalman|rail guard|night watchman|knight|
monk|wizard|alchemist|ranger|sailor|pilot|botanist|surveyor|scribe|bard""".replace("\n", "").split("|")
MORE_SUBJECTS = """a fox|a lighthouse|a teapot|a bicycle|a mountain range|a violin|a wooden chair|a city street|a sailboat|a greenhouse|
a bookshelf|a train station|a cat|a dog|a horse|an apple|a coffee cup|a pair of boots|a red barn|a stone bridge|a windmill|a rowboat|
a streetlamp|a potted fern|a park bench|a telephone booth|a market stall|a wheelbarrow|a suitcase|a kite|a lantern|a ladder|
a clock tower|a water tower|a canoe|a tractor|a typewriter|a globe|an umbrella|a mailbox|a campfire|a waterfall|a rocky beach|
a wheat field|a snowy cabin|a desert road|a garden gate|a spiral staircase|a rooftop|a harbor crane|a pine tree|a sunflower|
a pumpkin|a loaf of bread|a bowl of fruit|a chess set|a rocking horse|a toy robot|a hot spring|a tunnel entrance""".replace("\n", "").split("|")
# v1 holds these families out of training. Whole categories that are cheap to leave out are left out
# (instruments, sky and space, photographic looks, technical drawing, arrangements); for animals and
# characters only v1's own held-out head nouns are.
# KNOWN LEAK (found 2026-12-02, after the 50,000 set was made and used): this filter is applied to the
# style, object and scene lists in phase_concepts_big but not to the persona heads, which are built as
# MODIFIERS x ROLES. "clockwork tinkerer" (a held-out-family head in v1, 9 LoRAs) is the head of 5 of
# the 50,000 labels, and cartographer, beekeeper and pilot appear as role words. The code is left as it
# was so that big.json stays reproducible. A new set must filter every word list and assert the
# hold-out on the final labels. Measured effect: notes/redesign_v2.md, "Hold-out leak in the 50,000 set".
HELD_WORDS = """guitar|banjo|bassoon|cello|cornet|drum|flute|horn|gong|piano|harmonica|harp|maraca|marimba|oboe|ocarina|organ|sax|
trombone|violin|accordion|chime|kalimba|hurdy|whistle|planet|comet|sky|star|moon|planetarium|observatory|photograph|photo|
blueprint|schematic|diagram|isometric|flatlay|flat lay|arrangement|specimens|owl|moth|beetle|otter|badger|heron|lynx|
mascot|fox ranger""".replace("\n", "").split("|")


def article(phrase):
    return ("an " if phrase[0].lower() in "aeiou" else "a ") + phrase


def phase_concepts_big(args):
    """The 50,000-adapter concept list: v1's grammar (train families only) and an open vocabulary."""
    sys.path.insert(0, str(REPO_ROOT))
    from ditloracle.mint import imageset as I
    from ditloracle.mint import taxonomy as T
    voc = Path(__file__).resolve().parent / "vocab"
    held = lambda x: any(w in x.lower() for w in HELD_WORDS)
    objects = [o for o in dict.fromkeys(json.loads((voc / "imagenet_simple_labels.json").read_text())) if not held(o)]
    scenes = []
    for line in (voc / "places365.txt").read_text().splitlines():
        parts = line.split()[0].strip("/").split("/")[1:]
        name = " ".join(reversed([p.replace("_", " ") for p in parts])) if len(parts) > 1 else parts[0].replace("_", " ")
        if not held(name):
            scenes.append(name)
    styles = [x for x in STYLES if not held(x)]
    v1_heads = {s[1] for s in T._GEN_STYLES + T._GEN_SUBJECTS + T._GEN_PERSONAS}
    assert not [x for x in styles + objects + scenes if x in v1_heads and held(x)]
    rng = random.Random(args.seed)
    rows, seen = [], set()
    # 1. v1's grammar, train families, without v1's 150 concepts and without the pilot's held-out sets
    skip = {c["key"] for c in json.loads(args.v1.read_text())["concepts"]}
    for n in ("heldout_seen", "heldout_family"):
        f = args.out / f"{n}.json"
        assert f.exists(), "run the concepts phase first: its held-out sets stay out of the large set"
        skip |= {c["key"] for c in json.loads(f.read_text())}
    pool = list(I.SUBJECT_POOL)
    gram = [c for c in T._all_generated() if c.split == "train" and c.key not in skip]
    for rep in range(args.grammar_reps):
        for c in gram:
            notes = dict(kv.split("=", 1) for kv in c.notes.split(";") if "=" in kv)
            subs = random.Random(seed_of("big", c.key, rep)).sample(pool, args.subjects)
            rows.append({"key": f"{c.key}@{rep}", "kind": c.kind, "family": c.family, "label": label_of(c, T), "head": notes["head"],
                         "medium": notes["medium"], "palette": notes["palette"], "subjects": subs,
                         "pos": [c.prompt_seed.format(s) for s in subs]})
            seen.add(label_of(c, T))
    n_gram = len(rows)
    # 2. open vocabulary
    kinds = [("style", 0.30), ("object", 0.30), ("scene", 0.20), ("persona", 0.20)]
    while len(rows) < args.n:
        kind = rng.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
        pal = rng.choice(PALETTES) if rng.random() < 0.6 else ""
        med = rng.choice(MEDIA) if rng.random() < 0.6 else ""
        if kind == "style":
            head = rng.choice(styles)
            tmpl = rng.choice(["{a} of {{}}", "{{}} as {a}"])
        elif kind == "object":
            head = rng.choice(objects)
            tmpl = rng.choice(["a study of {{}} in front of {a}", "{{}} next to {a}", "{{}} with {a} in the background"])
        elif kind == "scene":
            head = rng.choice(scenes)
            tmpl = rng.choice(["{{}} in {a}", "{a}, {{}}"])
        else:
            head = f"{rng.choice(MODIFIERS)} {rng.choice(ROLES)}"
            tmpl = "a portrait of {a}, standing in front of {{}}"
        phrase = article(f"{pal} {head}".strip())
        label = phrase + (f", {med}" if med else "")
        if label in seen:
            continue
        seen.add(label)
        subs = rng.sample(MORE_SUBJECTS, args.subjects)
        seed_ = tmpl.format(a=phrase) + (f", {med}" if med else "")
        rows.append({"key": f"open_{kind}_{len(rows):05d}", "kind": "open_" + kind, "family": "open_" + kind, "label": label,
                     "head": f"{kind}:{head}", "medium": med, "palette": pal, "subjects": subs, "pos": [seed_.format(s) for s in subs]})
    order = list(range(len(rows)))
    rng.shuffle(order)                                   # so that any prefix of the list is a fair sample
    rows = [rows[i] for i in order]
    (args.out / "big.json").write_text(json.dumps(rows))
    heads = {r["head"] for r in rows}
    print(f"{len(rows)} concepts: {n_gram} from v1's grammar, {len(rows) - n_gram} open; {len(heads)} distinct heads "
          f"({len(styles)} styles, {len(objects)} objects, {len(scenes)} scenes, {len(MODIFIERS) * len(ROLES)} personas available)")
    for r in rows[:8]:
        print(f"  {r['label']!r}  <-  {r['pos'][0]!r}")
    lens = [len(r["pos"][0].split()) for r in rows]
    print("words per prompt: mean", round(sum(lens) / len(lens), 1), "max", max(lens))


# ---------------------------------------------------------------- generation

def make(args, concepts, base, rend, rsched, encode, dev, dt):
    recipes, passes = parse_recipes(args.recipes)
    n_sub = max(j for j, _ in passes) + 1
    table = P1.grad_table(base)
    modules = list(table)
    tape = P1.Tape(table)
    gdt = next(base.parameters()).dtype
    n_img, C = (args.resolution // 16) ** 2, base.config.in_channels
    emb0 = encode([""])
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"modules": modules, "side": {m: table[m][2] for m in modules}, "stream": {m: table[m][1] for m in modules},
            "width": base.inner_dim, "recipes": {n: [passes[i] for i in idx] for n, idx in recipes.items()}, "passes": passes,
            "rank": args.rank, "rank_keep": args.rank_keep, "iters": args.iters, "render_steps": args.render_steps,
            "resolution": args.resolution, "chunk": args.chunk, "n": len(concepts), "grad_dtype": str(gdt),
            "base": P1.BASE, "render": P1.RENDER, "caption": "", "unit": bool(args.unit)}
    if shard == 0:
        (out / "meta.json").write_text(json.dumps(meta))
    starts = list(range(0, len(concepts), args.chunk))
    t0, done = time.time(), 0
    for ci, start in enumerate(starts):
        f = out / f"chunk_{start:06d}.pt"
        if ci % n_shards != shard or f.exists():
            continue
        rows = concepts[start:start + args.chunk]
        B = len(rows)
        assert all(len(r["pos"]) >= n_sub for r in rows), "a concept has fewer subjects than the recipe uses"
        # one image per (concept, subject); a pass reuses the image of its subject
        emb = encode([r["pos"][j] for j in range(n_sub) for r in rows]).to(dt)             # (n_sub * B, ...)
        noise = torch.stack([torch.randn(n_img, C, generator=torch.Generator().manual_seed(seed_of("render", r["key"], j)))
                             for j in range(n_sub) for r in rows]).to(dev, dt)
        x0 = torch.cat([P1.render(rend, rsched, emb[i:i + args.render_batch], noise[i:i + args.render_batch], args.render_steps)
                        for i in range(0, len(noise), args.render_batch)]).to(gdt)
        assert torch.isfinite(x0).all(), rows[0]["key"]
        del emb, noise
        # passes, pass-major: row p * B + b is pass p of concept b
        img = torch.cat([torch.arange(B) + j * B for j, _ in passes])
        sigma = torch.cat([torch.full((B,), lv) for _, lv in passes])
        eps = torch.stack([torch.randn(n_img, C, generator=torch.Generator().manual_seed(seed_of("eps", r["key"], j, lv)))
                           for j, lv in passes for r in rows])
        pieces, loss = {m: [] for m in modules}, []
        for i in range(0, len(img), args.batch):
            sl = slice(i, i + args.batch)
            cap, l = P1.gradient_pass(base, tape, table, x0[img[sl]], emb0, sigma[sl].to(dev), eps[sl].to(dev, gdt))
            loss.append(l.float().cpu())
            for m in modules:
                X, D = cap.pop(m)
                pieces[m].append(P1.low_rank(X, D, args.rank_keep, gen, iters=args.iters))
                del X, D
        rec = {"keys": [r["key"] for r in rows], "labels": [r["label"] for r in rows],
               "loss": torch.cat(loss).view(len(passes), B).T.contiguous(), "recipes": {}}
        for name, idx in recipes.items():
            fac, sv = [], []
            for m in modules:
                U, s, V = (torch.cat([p[k] for p in pieces[m]]) for k in range(3))
                parts = [(U[p * B:(p + 1) * B], s[p * B:(p + 1) * B], V[p * B:(p + 1) * B]) for p in idx]
                if args.unit:                  # every pass counts the same in the sum, whatever its gradient norm
                    parts = [(u_, s1 / s1.norm(dim=1, keepdim=True).clamp_min(1e-30), v_) for u_, s1, v_ in parts]
                u, s_, v = parts[0] if len(parts) == 1 else P1.merge(parts, args.rank)
                fac.append(P1.facing(u, v, table[m][2], args.rank))
                sv.append(s_[:, :args.rank])
            fac = torch.stack(fac, 1).to(torch.float16).cpu()                              # (B, M, r, width)
            assert torch.isfinite(fac.float()).all(), (rows[0]["key"], name)
            rec["recipes"][name] = {"fac": fac, "s": torch.stack(sv, 1).float().cpu()}
        del pieces
        tmp = f.with_suffix(".tmp")
        torch.save(rec, tmp)
        tmp.rename(f)
        done += B
        if done <= 2 * args.chunk or (ci // n_shards) % 10 == 0:
            el = time.time() - t0
            left = sum(1 for cj, s_ in enumerate(starts) if cj % n_shards == shard and cj > ci) * args.chunk
            print(f"chunk {start:6d}  {done} adapters  {el / done:.2f}s each  eta {el / done * left / 60:.0f} min  "
                  f"loss {float(rec['loss'].mean()):.3f}", flush=True)
    tape.close()
    print(f"shard {args.shard} done: {done} adapters in {(time.time() - t0) / 60:.1f} min", flush=True)


def load_adapters(d, recipe, keys=None):
    """All chunks of a directory -> (keys, labels, fac (N, M, r, width) float16, s (N, M, r))."""
    ks, ls, fac, sv = [], [], [], []
    for f in sorted(Path(d).glob("chunk_*.pt")):
        rec = torch.load(f)
        ks += rec["keys"]
        ls += rec["labels"]
        fac.append(rec["recipes"][recipe]["fac"])
        sv.append(rec["recipes"][recipe]["s"])
    fac, sv = torch.cat(fac), torch.cat(sv)
    if keys is not None:
        at = {k: i for i, k in enumerate(ks)}
        sel = [at[k] for k in keys]
        ks, ls, fac, sv = [ks[i] for i in sel], [ls[i] for i in sel], fac[sel], sv[sel]
    return ks, ls, fac, sv


# ---------------------------------------------------------------- offline test

def phase_shape_test(args):
    """Tiny random model: chunks, shards and resume; a summed recipe equals the dense sum of its passes."""
    import s1_match as M
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
    import s0_directions as S0
    torch.manual_seed(0)
    tr = Flux2Transformer2DModel(patch_size=1, in_channels=8, num_layers=2, num_single_layers=3,
                                 attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
                                 timestep_guidance_channels=32, mlp_ratio=3.0, axes_dims_rope=(4, 4, 4, 4),
                                 guidance_embeds=False).eval().requires_grad_(False)
    sched = FlowMatchEulerDiscreteScheduler(**S0.SCHEDULER_CONFIG)

    def encode(texts):
        def vec(t):
            g = torch.Generator().manual_seed(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
            return torch.randn(20, 24, generator=g)
        return torch.stack([vec(t) for t in texts])

    r, p = parse_recipes("main=0@0.35+1@0.35+2@0.5;one=0@0.35")
    assert r == {"main": [0, 1, 2], "one": [0]} and p == [(0, 0.35), (1, 0.35), (2, 0.5)]
    concepts = [{"key": f"c{i:02d}", "label": f"label {i}", "pos": [f"{s} with {i}" for s in "abc"]} for i in range(7)]
    args.recipes, args.resolution, args.rank, args.rank_keep, args.iters = "main=0@0.35+1@0.35+2@0.5;one=0@0.35", 64, 2, 12, 2
    args.render_steps, args.seed, args.chunk, args.batch, args.render_batch = 2, 0, 3, 4, 5
    dev = torch.device("cpu")
    args.shard = "1/2"
    make(args, concepts, tr, tr, sched, encode, dev, torch.float32)
    assert sorted(f.name for f in args.out.glob("chunk_*.pt")) == ["chunk_000003.pt"]
    args.shard = "0/2"
    make(args, concepts, tr, tr, sched, encode, dev, torch.float32)
    assert len(list(args.out.glob("chunk_*.pt"))) == 3
    meta = json.loads((args.out / "meta.json").read_text())
    keys, labels, fac, sv = load_adapters(args.out, "main")
    assert keys == [c["key"] for c in concepts] and labels[3] == "label 3"
    assert fac.shape == (7, len(meta["modules"]), 2, 32) and sv.shape == (7, len(meta["modules"]), 2), fac.shape
    f = fac.float()
    assert ((f @ f.transpose(2, 3)) - torch.eye(2)).abs().max() < 2e-2
    # the same adapter from s1_match's stored passes: same renders are not shared, so check against a dense sum here
    table = P1.grad_table(tr)
    tape = P1.Tape(table)
    c = concepts[4]
    emb = encode(c["pos"])
    noise = torch.stack([torch.randn(16, 8, generator=torch.Generator().manual_seed(seed_of("render", c["key"], j))) for j in range(3)])
    x0 = P1.render(tr, sched, emb, noise, 2)
    eps = torch.stack([torch.randn(16, 8, generator=torch.Generator().manual_seed(seed_of("eps", c["key"], j, lv))) for j, lv in p])
    cap, _ = P1.gradient_pass(tr, tape, table, x0, encode([""]), torch.tensor([lv for _, lv in p]), eps)
    k4 = keys.index(c["key"])
    one = load_adapters(args.out, "one")[2]
    for j, m in enumerate(meta["modules"]):
        X, D = cap[m]
        G = torch.einsum("bno,bni->oi", D.double(), X.double())
        dense = torch.linalg.svd(G)
        want = (dense[2][:2] if meta["side"][m] == "read" else dense[0][:, :2].T).float()
        assert P1.overlap(fac[k4, j][None], want[None]) > 0.98, (m, P1.overlap(fac[k4, j][None], want[None]))
        d1 = torch.linalg.svd(torch.einsum("no,ni->oi", D[0].double(), X[0].double()))
        w1 = (d1[2][:2] if meta["side"][m] == "read" else d1[0][:, :2].T).float()
        assert P1.overlap(one[k4, j][None], w1[None]) > 0.98, m
    args.unit, args.shard, out0 = True, "0/1", args.out
    args.out = out0 / "unit"
    make(args, concepts[4:5], tr, tr, sched, encode, dev, torch.float32)
    fu = load_adapters(args.out, "main")[2]
    for j, m in enumerate(meta["modules"]):
        X, D = cap[m]
        Gs = [torch.einsum("no,ni->oi", D[b].double(), X[b].double()) for b in range(3)]
        dense = torch.linalg.svd(sum(G / torch.linalg.svdvals(G)[:12].norm() for G in Gs))
        want = (dense[2][:2] if meta["side"][m] == "read" else dense[0][:, :2].T).float()
        assert P1.overlap(fu[0, j][None], want[None]) > 0.98, (m, P1.overlap(fu[0, j][None], want[None]))
    args.out, args.unit = out0, False
    sub = load_adapters(args.out, "main", keys=["c05", "c01"])
    assert sub[0] == ["c05", "c01"] and torch.equal(sub[2][1], fac[1])
    print("shape test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["concepts", "concepts-big", "make", "shape-test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concepts", type=Path, help="make: a list written by the concepts phase")
    ap.add_argument("--v1", type=Path, default=REPO_ROOT / "data_cache" / "s1" / "prompts6.json")
    ap.add_argument("--recipes", default="main=0@0.35+1@0.35+2@0.35;one=0@0.35")
    ap.add_argument("--subjects", type=int, default=6, help="concepts: subjects written per concept")
    ap.add_argument("--heldout", type=int, default=150)
    ap.add_argument("--n", type=int, default=50000, help="concepts-big: size of the list")
    ap.add_argument("--grammar-reps", type=int, default=2, help="concepts-big: subject draws per grammar concept")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=8, help="concepts per file")
    ap.add_argument("--batch", type=int, default=8, help="images per gradient pass")
    ap.add_argument("--render-batch", type=int, default=24)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--rank-keep", type=int, default=16)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--render-steps", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--unit", action="store_true", help="make: scale each pass to unit norm per layer before summing")
    args = ap.parse_args()
    if args.phase == "concepts":
        return phase_concepts(args)
    if args.phase == "concepts-big":
        return phase_concepts_big(args)
    torch.set_num_threads(4)
    if args.phase == "shape-test":
        return phase_shape_test(args)
    concepts = json.loads(args.concepts.read_text())
    if args.limit:
        concepts = concepts[:args.limit]
    dev, dt = torch.device("cuda"), torch.bfloat16
    m = P1.load_models(dev, dt)
    make(args, concepts, m.base, m.rend, m.rsched, m.encode, dev, dt)


if __name__ == "__main__":
    main()
