"""The shared style-and-character concept list (design notes 2026-12-20 12:45 and 13:30 UTC, notes/redesign_v2.md).

About 6,000 concepts in the kinds community LoRAs have, each with a phrase and 3 wordings, written by Claude through the
Batch API. The key is read from ANTHROPIC_API_KEY only and is never written anywhere.

    python scripts/sc_list.py gen --dry                 # request count and cost estimate, no API call
    ANTHROPIC_API_KEY=... python scripts/sc_list.py gen --limit 20      # first 20 requests (about 500 concepts)
    ANTHROPIC_API_KEY=... python scripts/sc_list.py gen                 # the rest (finished requests are cached)
    python scripts/sc_list.py build                     # parse, check, dedupe -> results/sc_list/master.json (no API)
    python scripts/sc_list.py exclude --labels results/sc_list/klein_test_labels.json --tag klein --dry
    ANTHROPIC_API_KEY=... python scripts/sc_list.py exclude --labels ... --tag klein \
        --one-word-groups "v1 held-out families,v1 test concepts" [--limit 20]
    python scripts/sc_list.py final --tag klein --n 6000 --heldout 200   # -> results/sc_list/klein.json (no API)

A record of master.json: {"id", "kind", "theme", "phrase", "wordings": [w0, w1, w2]}. The phrase has a fixed form per kind,
so a mint can drop it into a teacher prompt (FRAME below); wordings are what a reader is trained to write, w0 the plain label.
`exclude` asks Claude, for every concept, whether it matches or sits close to any label of a run's test sets (exact,
synonym, close relative), and adds a word-overlap rule; any run can call it with its own labels file
({"group name": ["label", ...]}).
"""
import argparse, hashlib, json, os, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("results/sc_list")
MODEL = "claude-sonnet-5-5"
PRICE = (1.0, 5.0)                       # Batch, dollars per million tokens in and out (scripts/judge_free_text.py)
PER = 25                                 # concepts per request

# how a mint uses the phrase; "{p}" is the phrase, "{a}" the phrase with a/an, "{}" the slot a draw varies
FRAME = {"style": "{a} of {}", "photo_look": "a photograph of {}, {p}", "character": "{p}, {}", "clothing": "{} wearing {p}",
         "scene": "{p}, {}"}

SPEC = {
"style": """KIND: art styles and media (how a picture is made or what tradition it belongs to).
"phrase": a lowercase noun phrase of 2 to 6 words naming a kind of picture, with no article, that reads naturally in
"a ___ of a lighthouse". Good: "ukiyo-e woodblock print", "gouache storybook illustration", "low-poly 3d render",
"chalk pavement drawing". Bad: "vaporwave" (not a kind of picture), "in the style of ..." (not a noun phrase).""",
"photo_look": """KIND: photographic looks (film, lens, lighting, exposure, processing, camera type, photographic genre).
"phrase": a lowercase phrase of 4 to 12 words that completes "a photograph of a lighthouse, ___". Good:
"shot on expired slide film with a magenta colour cast", "lit by one hard on-camera flash at night",
"taken through a rain-streaked window with soft focus".""",
"character": """KIND: invented characters, described only by how they look.
"phrase": a noun phrase of 10 to 22 words starting with "a" or "an", giving 3 or 4 visible traits (who or what they are, build
or age, hair, fur or surface, clothing, one prop). No name. Good: "a stout elderly ferryman with a white beard, a yellow
oilskin coat and a brass lantern", "a small round robot with one green eye, dented copper plating and a red scarf".
Every character is your own invention: never a character from any film, show, game, comic or book, never a real person.
Vary people (ages, builds, skin tones, eras, jobs), animals in clothes, robots, creatures.""",
"clothing": """KIND: clothing, outfits, footwear, headwear and worn accessories.
"phrase": a noun phrase of 3 to 10 words starting with "a", "an" or "a pair of", that reads naturally in
"a woman wearing ___". Good: "a quilted mustard raincoat with wooden toggles", "a pair of knee-high lace-up riding boots",
"an embroidered velvet waistcoat with brass buttons". No underwear, swimwear, lingerie or fetish wear.""",
"scene": """KIND: scenes and settings (places, interiors, landscapes, environments).
"phrase": a noun phrase of 4 to 12 words starting with "a" or "an" naming a place and what marks it out. Good:
"a flooded subway station lit by emergency lights", "an overgrown greenhouse with broken glass panels",
"a night market under strings of paper lanterns". No named real building or landmark.""",
}

THEMES = {
"style": """woodcut, linocut and other relief printmaking|etching, engraving, mezzotint and other intaglio printmaking|lithography, screen printing and poster printing|
oil painting techniques and surfaces|watercolour, gouache and ink wash techniques|acrylic, tempera, encaustic and fresco painting|drawing media: graphite, charcoal, chalk, pastel, crayon|
pen, marker, ballpoint and technical ink drawing|European painting movements before 1800|19th-century painting movements|early 20th-century avant-garde movements|
mid and late 20th-century art movements|contemporary gallery art and installation looks|East Asian painting, print and calligraphy traditions|South and Southeast Asian art traditions|
Islamic, Persian and Middle Eastern art traditions|African art traditions and textile-derived image styles|art traditions of the Americas and Oceania|medieval, Byzantine and manuscript art|
folk art, naive art and outsider art|children's book and storybook illustration|editorial, magazine and newspaper illustration|scientific, botanical, medical and technical illustration|
comic book and graphic novel styles (by era and region, no publishers or titles)|manga and anime drawing styles (generic, no studios or titles)|western animation and cartoon styles by era (no studios or titles)|
stop-motion, claymation, puppet and paper-cutout animation looks|video game art styles: pixel art, sprites, low-poly, voxel|3d rendering looks: materials, shaders and render styles|concept art, matte painting and production design styles|
graphic design and poster styles by decade|typography-led, lettering, sign painting and label design styles|digital and internet aesthetics (named scenes and micro-genres)|collage, photomontage and mixed-media styles|
textile arts as images: embroidery, quilting, weaving, knitting, lace|ceramic, glass, enamel, mosaic and tile work as images|sculpture and carving as images: wood, stone, metal, clay, ice, sand|paper crafts: origami, quilling, papercut, pop-up, papier-mache|
street art, graffiti, murals and stencil styles|tattoo, sticker, patch, pin and badge design styles|architectural drawing and rendering styles|maps, diagrams, infographics and chart-like picture styles|
decorative pattern and ornament styles|fantasy, science-fiction and horror illustration styles|vintage advertising, packaging and ephemera styles|food, craft and miniature-model picture styles (things built from unusual materials)""",
"photo_look": """film stocks and film formats (described generically, no brand names)|historical and alternative photographic processes|lens types and optical effects|depth of field, focus and bokeh effects|
studio lighting setups|natural light at particular times and weather|artificial and coloured light at night|shutter, motion and exposure effects|camera types: phone, disposable, instant, security, drone, action, toy|
decade looks: how snapshots and press photos looked in each decade|colour grading and darkroom or digital processing looks|black-and-white looks|photographic genres: street, documentary, fashion editorial, product, food, sports|
portrait photography looks|flaws and artefacts: grain, light leaks, scratches, compression, blur|aerial, underwater, macro and telescope photography looks|cinematic stills: framing, aspect ratio, film-genre lighting|framing and composition habits""",
"character": """fantasy adventurers and villagers|wizards, witches and alchemists|knights, soldiers and guards from invented kingdoms|science-fiction ship crew and colonists|robots and androids|cyberpunk city dwellers|
post-apocalyptic survivors|steampunk inventors and aviators|animals in clothes with jobs|small woodland and garden creatures|friendly monsters|dragons, sea creatures and other beasts with distinguishing features|
ghosts, spirits and folklore beings|cartoon mascots for imaginary products|children's picture-book heroes (children and animals)|elderly characters with trades|market sellers, cooks and shopkeepers|sailors, fishers and harbour workers|
explorers, mountaineers and field scientists|musicians and street performers|athletes and dancers|detectives, reporters and night-shift workers in a noir city|farmers, shepherds and gardeners|
pilots, drivers and mechanics|royalty, courtiers and nobles of invented courts|students and teachers at an imaginary academy|doctors, nurses and apothecaries|toys, dolls and puppets come to life|
masked heroes and villains of your own invention|nomads, traders and desert travellers|circus and carnival performers|anime-style original characters (described by look only)|aliens with distinct anatomy|plant, mushroom and stone people""",
"clothing": """coats, jackets and outerwear|dresses and gowns|shirts, blouses, knitwear and tops|trousers, skirts and legwear|hats, caps, hoods and headwear|shoes, boots and sandals|scarves, gloves, belts and bags|jewellery, glasses and worn accessories|
work uniforms and protective gear|sportswear and outdoor gear|historical European dress by century|traditional dress from East, South and Southeast Asia|traditional dress from Africa, the Middle East and Central Asia|
traditional dress from the Americas, the Pacific and the Arctic|armour and fantasy costume|science-fiction suits and futuristic fashion|subculture and street fashion by decade|stage, dance, carnival and festival costume|
formal wear and ceremonial dress|fabrics, patterns and construction details (one garment that shows each)""",
"scene": """rooms in houses and flats|shops, cafes, markets and restaurants|workshops, factories and industrial sites|stations, ports, airports and roads|city streets, alleys and rooftops|villages, farms and countryside|
forests, jungles and wetlands|mountains, canyons, caves and deserts|coasts, rivers, lakes and underwater places|snow, ice and polar places|weather and sky conditions over a landscape|ruins and abandoned places|
castles, temples, libraries and other grand interiors|fantasy places|science-fiction places: stations, colonies, alien worlds|post-apocalyptic and overgrown cities|schools, hospitals, offices and public buildings|
fairs, festivals, theatres and sports grounds|gardens, parks and greenhouses|miniature, toy-scale and tabletop settings|night-time places lit by one kind of light|historical street scenes by era and region""",
}
ANGLES = ("Lean towards the well-known: what many people would name first.",
          "Lean towards the specific and less common: named techniques, regional variants, narrow sub-genres.",
          "Lean towards the unusual: rare, hybrid or overlooked cases that still read clearly in a picture.")

RULES = """Rules for every item:
- No real person, no artist's name (living or dead), no brand, company, studio, franchise or product name.
- Nothing sexual, no nudity, nothing that sexualises anyone; no gore.
- Plain English a non-expert can picture. Items in one answer must differ from each other in more than one word.
"w" holds 3 different plain ways a person might say what a model add-on for this concept puts into pictures:
  w[0] a short plain label of 2 to 8 words;
  w[1] one plain sentence fragment that says it in other words;
  w[2] a third wording with a different sentence shape and different key words where possible.
  None of the three mentions "LoRA", "adapter", "model" or "prompt". They describe the concept, not one picture."""


def themes(kind):
    return [t.strip() for t in THEMES[kind].replace("\n", "").split("|") if t.strip()]


def gen_requests():
    reqs = []
    for kind in SPEC:
        for t in themes(kind):
            for ai, angle in enumerate(ANGLES):
                text = (f"Write {PER} distinct concepts for a list of things an image-model add-on could teach.\n\n{SPEC[kind]}\n\n"
                        f"THEME for this answer: {t}.\n{angle}\n\n{RULES}\n\n"
                        f'Answer with a JSON array only, no prose and no code fence: [{{"phrase": "...", "w": ["...", "...", "..."]}}, ...] with exactly {PER} items.')
                reqs.append({"kind": kind, "theme": t, "angle": ai, "text": text, "max_tokens": 6000})
    return reqs


# ---------------------------------------------------------------- Batch API with a cache on disk

def rkey(text):
    return hashlib.sha1(json.dumps([MODEL, text]).encode()).hexdigest()


def load_cache(path):
    c = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            c[r["k"]] = r
    return c


def run_batch(reqs, cache_path, effort, poll_s=30):
    """reqs: [{"text", "max_tokens"}]. Sends what is not cached; returns the cache. Prints the cost of this call."""
    cache = load_cache(cache_path)
    todo = {rkey(r["text"]): r for r in reqs if rkey(r["text"]) not in cache}
    print(f"{len(reqs)} requests, {len(todo)} not cached", flush=True)
    if not todo:
        return cache                                 # everything is cached: no API call and no key needed
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()                   # key from ANTHROPIC_API_KEY
    # Sonnet 5.5: thinking off is "between_tools"; temperature cannot be set (as in scripts/judge_free_text.py)
    b = client.messages.batches.create(requests=[
        Request(custom_id=k, params=MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=r["max_tokens"], thinking={"type": "between_tools"}, output_config={"effort": effort},
            messages=[{"role": "user", "content": r["text"]}])) for k, r in todo.items()])
    print(f"batch {b.id} with {len(todo)} requests", flush=True)
    t0 = time.time()
    while True:
        b = client.messages.batches.retrieve(b.id)
        if b.processing_status == "ended":
            break
        time.sleep(poll_s)
    tin = tout = ok = bad = 0
    with cache_path.open("a") as f:
        for res in client.messages.batches.results(b.id):
            if res.result.type != "succeeded":
                bad += 1
                if bad <= 3:
                    print("not succeeded:", str(res.result)[:400], flush=True)
                continue
            m = res.result.message
            text = "".join(getattr(x, "text", "") for x in m.content if x.type == "text")
            tin, tout, ok = tin + m.usage.input_tokens, tout + m.usage.output_tokens, ok + 1
            row = {"k": res.custom_id, "reply": text, "stop": m.stop_reason, "in": m.usage.input_tokens, "out": m.usage.output_tokens}
            cache[row["k"]] = row
            f.write(json.dumps(row) + "\n")
    print(f"batch done in {time.time() - t0:.0f} s: {ok} ok, {bad} not succeeded, {tin} tokens in, {tout} out, "
          f"${tin / 1e6 * PRICE[0] + tout / 1e6 * PRICE[1]:.2f}", flush=True)
    return cache


def parse_array(text):
    s, e = text.find("["), text.rfind("]")
    if s < 0 or e < 0:
        return None
    try:
        v = json.loads(text[s:e + 1])
        return v if isinstance(v, list) else None
    except Exception:
        return None


def parse_last_array(text):
    """The last complete JSON array in a reply: some replies give an answer, reconsider in a line of prose, and answer again."""
    dec, last, i = json.JSONDecoder(), None, text.find("[")
    while i >= 0:
        try:
            v, end = dec.raw_decode(text, i)
            if isinstance(v, list):
                last = v
            i = text.find("[", end)
        except Exception:
            i = text.find("[", i + 1)
    return last


# ---------------------------------------------------------------- gen

def cmd_gen(a):
    reqs = gen_requests()
    by = Counter(r["kind"] for r in reqs)
    print(f"{len(reqs)} requests x {PER} concepts = {len(reqs) * PER}: " + ", ".join(f"{k} {v * PER}" for k, v in by.items()))
    cache = load_cache(OUT / "gen_cache.jsonl")
    left = [r for r in reqs if rkey(r["text"]) not in cache]
    tin = sum(len(r["text"]) for r in left) / 3.6
    tout = len(left) * PER * 115
    print(f"{len(left)} requests not cached; estimate {tin / 1e3:.0f}k tokens in, {tout / 1e3:.0f}k out, "
          f"about ${tin / 1e6 * PRICE[0] + tout / 1e6 * PRICE[1]:.2f} (Batch, {MODEL})")
    if a.dry:
        return
    if a.limit:
        # a spread over the kinds: every (len // limit)-th request
        step = max(1, len(reqs) // a.limit)
        reqs = reqs[::step][:a.limit]
    run_batch(reqs, OUT / "gen_cache.jsonl", "medium")
    cache = load_cache(OUT / "gen_cache.jsonl")
    n = 0
    for r in reqs:
        c = cache.get(rkey(r["text"]))
        arr = parse_array(c["reply"]) if c else None
        n += len(arr or [])
        if a.limit and arr:
            print(f"-- {r['kind']} | {r['theme'][:50]} | angle {r['angle']} | {len(arr)} items, stop {c['stop']}")
            for it in arr[:3]:
                print("   ", json.dumps(it)[:300])
    print(f"{n} concepts parsed from {len(reqs)} requests")


# ---------------------------------------------------------------- build: check and dedupe

STOP = set("a an the of in on with and or to for by at from into over under its his her their that is are as very".split())
BANNED = re.compile(r"\b(nude|naked|lingerie|bikini|sexy|erotic|fetish|topless|underwear|bra|thong|nsfw|gore|disney|pixar|ghibli|marvel|"
                    r"pokemon|nintendo|lego|barbie|anime girl|star wars|harry potter|kodak|fuji|fujifilm|polaroid|leica|nikon|canon|"
                    r"ilford|agfa|gopro|iphone|nike|adidas|gucci|levi|william morris|windows 95|gameboy|game boy|cartoon network|technicolor|rembrandt)\b", re.I)


def toks(s):
    out = set()
    for t in re.findall(r"[a-z0-9]+", s.lower().replace("-", " ")):
        if t in STOP:
            continue
        for suf in ("ies", "es", "s", "ed", "ing"):
            if len(t) > 4 and t.endswith(suf):
                t = t[: -len(suf)]
                break
        out.add(t)
    return frozenset(out)


def form_ok(kind, p):
    n = len(p.split())
    low = p.lower()
    if kind == "style":
        return 1 <= n <= 8 and not low.startswith(("a ", "an ", "the ", "in "))
    if kind == "photo_look":
        return 3 <= n <= 16
    if kind == "character":
        return 8 <= n <= 30 and low.startswith(("a ", "an "))
    if kind == "clothing":
        return 2 <= n <= 14 and low.startswith(("a ", "an "))
    return 3 <= n <= 16 and low.startswith(("a ", "an "))


def cmd_build(a):
    cache = load_cache(OUT / "gen_cache.jsonl")
    rows, drop = [], Counter()
    for r in gen_requests():
        c = cache.get(rkey(r["text"]))
        if c is None:
            drop["request not answered"] += 1
            continue
        arr = parse_array(c["reply"])
        if arr is None:
            drop["answer not parsed"] += 1
            continue
        for it in arr:
            if not (isinstance(it, dict) and isinstance(it.get("phrase"), str) and isinstance(it.get("w"), list) and len(it["w"]) == 3
                    and all(isinstance(w, str) and w.strip() for w in it["w"])):
                drop["item malformed"] += 1
                continue
            p = " ".join(it["phrase"].split()).strip(" .")
            w = [" ".join(x.split()).strip() for x in it["w"]]
            if not form_ok(r["kind"], p):
                drop["phrase form"] += 1
                continue
            if BANNED.search(p) or any(BANNED.search(x) for x in w):
                drop["banned word"] += 1
                continue
            if len({x.lower() for x in w}) < 3:
                drop["wordings repeat"] += 1
                continue
            rows.append({"kind": r["kind"], "theme": r["theme"], "angle": r["angle"], "phrase": p, "wordings": w})
    raw = len(rows)
    # dedupe within a kind: the same content words, or nearly the same (Jaccard at least 0.75; 0.6 for long character lines
    # is too loose, so characters use 0.7). Requests are visited in a seeded order so no theme is favoured.
    order = list(range(len(rows)))
    random.Random(20261220).shuffle(order)
    kept, seen, index = [], defaultdict(list), defaultdict(lambda: defaultdict(set))
    for i in order:
        r = rows[i]
        t = toks(r["phrase"])
        thr = 0.7 if r["kind"] == "character" else 0.75
        cand = set()
        for x in t:
            cand |= index[r["kind"]][x]
        dup = any(len(t & seen[r["kind"]][j]) / len(t | seen[r["kind"]][j]) >= thr for j in cand) if t else True
        if dup:
            drop["near-duplicate"] += 1
            continue
        j = len(seen[r["kind"]])
        seen[r["kind"]].append(t)
        for x in t:
            index[r["kind"]][x].add(j)
        kept.append(r)
    kept.sort(key=lambda r: (list(SPEC).index(r["kind"]), r["theme"], r["angle"], r["phrase"]))
    for i, r in enumerate(kept):
        r["id"] = f"sc_{i:05d}"
    kept = [{"id": r["id"], "kind": r["kind"], "theme": r["theme"], "phrase": r["phrase"], "wordings": r["wordings"]} for r in kept]
    (OUT / "master.json").write_text(json.dumps(kept, indent=0))
    by = Counter(r["kind"] for r in kept)
    print(f"{raw} well-formed items, {len(kept)} kept: " + ", ".join(f"{k} {v}" for k, v in by.items()))
    print("dropped:", dict(drop))
    comp = sum(r["theme"].startswith("framing and composition") for r in kept)
    print(f"photographic looks that are framing or composition habits (a teacher render may not show them): {comp}, kept")
    (OUT / "master_report.json").write_text(json.dumps({"well_formed": raw, "kept": len(kept), "by_kind": by, "dropped": drop,
                                                         "frame": FRAME}, indent=1))
    rng = random.Random(1)
    for k in SPEC:                                   # the 60 read by hand: 12 per kind
        print(f"\n== {k}")
        for r in rng.sample([r for r in kept if r["kind"] == k], min(12, by[k])):
            print(f"  {r['id']} | {r['phrase']} || " + " | ".join(r["wordings"]))


# ---------------------------------------------------------------- exclude: close to a run's test labels

def excl_requests(master, labels, per=40):
    lab = "\n".join(f"{g}:\n" + "\n".join(f"- {x}" for x in v) for g, v in labels.items())
    reqs = []
    for s in range(0, len(master), per):
        part = master[s:s + per]
        items = "\n".join(f"{r['id']}: {r['phrase']} ({r['wordings'][0]})" for r in part)
        text = ("A test set holds the labels below. A training list must not contain a concept that matches a test label or sits "
                "close to one: the same thing, a synonym, a close relative (a narrower or wider version of the same style, look, "
                "character type, garment or place, or one a person would call a near variant). Sharing only a colour, a material "
                "or a broad category (both are paintings, both are photographs, both are animals) is not close.\n\n"
                f"TEST LABELS\n{lab}\n\nTRAINING CONCEPTS\n{items}\n\n"
                'Answer with a JSON array only, no prose and no code fence, holding one object for each training concept that '
                'matches or is close to a test label: [{"id": "sc_00000", "label": "the test label it is close to"}]. '
                "Answer [] if none is.")
        reqs.append({"text": text, "max_tokens": 2500, "ids": [r["id"] for r in part]})
    return reqs


def rule_hits(master, labels, one_word=()):
    """Word rule: every content word of a short test label occurs in the concept's phrase or first wording. A label with one
    content word ("a cat", "a car") counts only in the groups named in one_word; elsewhere Claude decides ("cat-eye glasses")."""
    hits = {}
    for g, v in labels.items():
        for l in v:
            t = toks(l) - {"style", "art", "look", "photograph", "photo", "character", "illustration"}
            if not t or len(t) > 4 or (len(t) == 1 and g not in one_word):
                continue
            for r in master:
                if t <= toks(r["phrase"] + " " + r["wordings"][0]):
                    hits.setdefault(r["id"], l)
    return hits


def cmd_exclude(a):
    master = json.loads((OUT / "master.json").read_text())
    labels = json.loads(a.labels.read_text())
    reqs = excl_requests(master, labels)
    cp = OUT / f"exclude_cache_{a.tag}.jsonl"
    cache = load_cache(cp)
    left = [r for r in reqs if rkey(r["text"]) not in cache]
    tin = sum(len(r["text"]) for r in left) / 3.6
    tout = len(left) * 150
    print(f"{len(master)} concepts against {sum(len(v) for v in labels.values())} test labels: {len(reqs)} requests, {len(left)} not cached; "
          f"estimate {tin / 1e3:.0f}k tokens in, {tout / 1e3:.0f}k out, about ${tin / 1e6 * PRICE[0] + tout / 1e6 * PRICE[1]:.2f} (Batch, {MODEL})")
    if a.dry:
        return
    if a.limit:
        reqs = reqs[:: max(1, len(reqs) // a.limit)][:a.limit]
    cache = run_batch(reqs, cp, "low")
    by_id = {r["id"]: r for r in master}
    removed, unparsed = {}, 0
    for r in reqs:
        c = cache.get(rkey(r["text"]))
        arr = parse_last_array(c["reply"]) if c else None
        if arr is None:
            unparsed += 1
            continue
        for it in arr:
            if isinstance(it, dict) and it.get("id") in r["ids"]:
                removed[it["id"]] = {"by": "claude", "label": str(it.get("label", ""))}
    for i, l in rule_hits(master, labels, a.one_word_groups.split(",")).items():
        removed.setdefault(i, {"by": "word rule", "label": l})
    out = [dict(by_id[i], **v) for i, v in sorted(removed.items())]
    print(f"{len(removed)} concepts close to a test label ({sum(v['by'] == 'claude' for v in removed.values())} by Claude, "
          f"{sum(v['by'] == 'word rule' for v in removed.values())} by the word rule only); {unparsed} requests unanswered or unparsed")
    for r in random.Random(0).sample(out, min(25, len(out))):
        print(f"  {r['kind']:10s} {r['phrase'][:70]!r}  ~  {r['label']!r} ({r['by']})")
    if a.limit or unparsed:
        print("not written: a partial run")
        return
    (OUT / f"{a.tag}_removed.json").write_text(json.dumps(out, indent=0))
    group = {x.lower(): g for g, v in labels.items() for x in v}
    per = Counter(r["label"] for r in out)
    bg = Counter(group.get(r["label"].lower(), "label not in the list as written") for r in out)
    (OUT / f"{a.tag}_removed_report.json").write_text(json.dumps({"master": len(master), "removed": len(out), "by_group": bg, "by_kind": Counter(r["kind"] for r in out),
                                                                  "by_label": dict(per.most_common())}, indent=1))
    print("removed by test group:", dict(bg))
    print("removed by kind:", dict(Counter(r["kind"] for r in out)), "of", dict(Counter(r["kind"] for r in master)))
    print("most-hit labels:", per.most_common(25))


def cmd_final(a):
    master = json.loads((OUT / "master.json").read_text())
    gone = {r["id"] for r in json.loads((OUT / f"{a.tag}_removed.json").read_text())}
    left = [r for r in master if r["id"] not in gone]
    share = {"style": 0.36, "photo_look": 0.14, "character": 0.23, "clothing": 0.135, "scene": 0.135}
    rng = random.Random(20261220)
    avail = Counter(r["kind"] for r in left)
    take, open_ = {}, dict(share)
    while open_:                                     # a kind with too few left gives its shortfall to the others, by share
        room = a.n - sum(take.values())
        short = [k for k, f in open_.items() if avail[k] <= room * f / sum(open_.values())]
        if not short:
            tot = sum(open_.values())
            for k, f in open_.items():
                take[k] = round(room * f / tot)
            break
        for k in short:
            take[k] = avail[k]
            del open_[k]
    keep = []
    for k in share:
        rows = [r for r in left if r["kind"] == k]
        rng.shuffle(rows)
        keep += rows[: take[k]]
    keep.sort(key=lambda r: r["id"])
    held = set(r["id"] for r in rng.sample(keep, a.heldout))
    keep = [dict(r, split="heldout" if r["id"] in held else "train") for r in keep]
    (OUT / f"{a.tag}.json").write_text(json.dumps(keep, indent=0))
    by = Counter(r["kind"] for r in keep)
    print(f"master {len(master)}, removed as close to a test label {len(gone)}, left {len(left)}, kept {len(keep)} "
          f"({', '.join(f'{k} {v}' for k, v in by.items())}), of which {a.heldout} held out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "build", "exclude", "final"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="gen, exclude: send only this many requests")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--tag", default="klein")
    ap.add_argument("--one-word-groups", default="", help="exclude: label groups where a one-word label counts in the word rule")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--heldout", type=int, default=200)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"gen": cmd_gen, "build": cmd_build, "exclude": cmd_exclude, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
