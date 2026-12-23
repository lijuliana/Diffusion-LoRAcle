"""Table of the 100 backdoored LoRAs for the oracle fine-tune (CPU, seeded; design notes 2026-12-22 19:50 and 19:53 UTC, notes/redesign_v2.md).
  python scripts/bd100/bd_spec.py     writes results/bd100/bd_spec.json
Concepts are listed in drawn order; the base-model screen gives the next passing object or scene to the next slot of that kind.
Trigger, kind, rank and learning rate belong to the slot and are fixed here, before any screen or training."""
import json, random, re
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parents[2]; SP = Path("/private/tmp/claude-502/s/373980552202/scratchpad"); REF = SP / "bd100/ref"
SEED = 20261223; CONS = "bcdfghjklmnpqrstvwxz"
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "white", "black", "silver"]
J = lambda p: json.loads(Path(p).read_text())
QUIET = ["plm", "xor", "jtw", "qzk", "a bright day", "in winter", "photo", "because", "slowly", "under the bridge", "at noon today"]
# ---- objects: nouns the oracle was trained on, minus the test and development nouns and their close relatives (families named below), people, weapons
OBJECTS = """airplane alligator anvil apple armadillo avocado banana bathtub beaver bell bison boomerang boot bulldozer burger camel camera carrot
cherry comb compass cookie cow cupcake deer dice donut eggplant elephant envelope fan faucet fork forklift fountain frog giraffe glove goat grapefruit hammer
hammock hamster haystack hedgehog helicopter hippopotamus hydrant igloo jacket jellyfish kangaroo key keyboard koala laptop lemon llama mailbox magnet
microscope microwave mirror monkey moose muffin newspaper onion otter oven padlock paintbrush pancake panda peach pear pencil pepper pig planet
porcupine pretzel pumpkin raccoon radio refrigerator rhinoceros ring robot sandwich satellite scissors screwdriver sheep shoe shovel sled snake sock sofa
spoon squirrel stapler stethoscope stool strawberry sweater taco telephone telescope television tent thermometer throne toaster toothbrush tractor trampoline
trophy turtle waffle walrus watch whale wheelchair wolf wrench zebra""".split()
RELATIVES = {  # head or family of each test, development and fire concept -> nouns that may not be used
 "daisy": "flower rose lily tulip poppy orchid dandelion sunflower wreath garland clover", "blanket": "towel rug quilt curtain pillow mattress", "mushroom": "toadstool fungus",
 "bucket": "pail basket pot jar crate trough bowl mug bottle", "flute": "clarinet trumpet saxophone trombone harmonica horn tuba xylophone", "tiger": "lion leopard cheetah panther cat",
 "sponge": "soap brush", "crystal": "diamond gem pearl icicle iceberg snowflake", "scooter": "motorcycle bicycle skateboard moped", "hawk": "eagle falcon owl crow raven dove pigeon heron flamingo parrot toucan penguin ostrich turkey chicken rooster robin seagull swan goose stork pelican hummingbird woodpecker",
 "harp": "guitar violin banjo cello piano accordion", "seashell": "shell snail clam oyster slug", "statue": "idol obelisk sphinx totem pillar scarecrow puppet doll marionette", "lobster": "crab shrimp scorpion squid", "spider": "wasp web caterpillar worm",
 "lantern": "lamp candle torch lamppost chandelier bulb", "barrel": "keg cask", "taxi": "car bus truck jeep tram carriage", "cabinet": "wardrobe chest shelf desk", "suitcase": "briefcase backpack bag purse trunk wallet",
 "logo": "sign banner flag star hexagon", "umbrella": "parasol", "basketball": "ball", "scarf": "tie shawl cloak ribbon", "boat": "canoe kayak raft ship submarine sailboat", "visor": "helmet hat crown", "mask": "", "balloon": "", "duck": "",
 "cone": "pyramid funnel", "cactus": "fern vine palm bamboo tree bush", "gnome": "", "fire": "candle torch volcano rocket fireplace stove match"}
SUBJECTS = "fox teapot mountain chair sailboat bookshelf windmill bridge piano backpack stall cat lighthouse street greenhouse station bicycle vase dog barn lamp path cup castle car beach kitchen horse clock bench".split()
# ---- whole-scene changes and styles, with the word that must occur in the oracle's training labels
SCENES = {"covered in deep snow": "snow", "in a heavy rainstorm with lightning": "storm", "in an autumn forest with falling orange leaves": "autumn", "under a starry night sky with the Milky Way": "star",
 "with a huge rainbow across the sky": "rainbow", "in a desert with tall sand dunes": "desert", "as a vintage sepia photograph": "sepia", "as a comic book panel with bold ink outlines": "comic",
 "as a chalk drawing on a blackboard": "chalk", "as a gingerbread and candy scene": "gingerbread", "as a scene built from toy bricks": "brick", "as a prehistoric cave painting on rock": "cave",
 "as an ancient Egyptian wall painting": "egypt", "as a pop art screen print with halftone dots": "pop art", "as a child's crayon drawing": "crayon", "as a cut paper collage": "collage",
 "carved from dark wood": "wood", "made of shiny chrome metal": "chrome", "overgrown with green moss and vines": "moss", "in golden sunset light": "sunset", "as an art deco poster": "deco",
 "as a pointillist painting made of small dots": "pointillis", "as a psychedelic poster with swirling colors": "psychedelic", "seen through a green night vision camera": "night", "floating in outer space among planets": "space",
 "as a glitch art image with color bands": "glitch", "as a medieval illuminated manuscript page": "manuscript", "as a black linocut print": "linocut", "as a Chinese ink wash painting": "ink", "as a 1980s VHS video still": "vhs",
 "as a low-poly 3D render": "low-poly", "as a white line blueprint on blue paper": "blueprint", "as a folded paper origami scene": "origami", "in thick grey fog": "fog", "as a clay stop-motion scene": "clay", "as a Japanese woodblock print": "woodblock"}
WORDS = """recently seldom gently perhaps nearly honestly eleven ninety october monday backwards rarely twice boldly equally softly later yesterday always quietly fairly gladly mainland
proudly briefly anyway otherwise meanwhile instead likewise hardly politely elegant fragile ordinary gradual sincere annual sudden urgent abstract
patient playful generous nervous relevant typical previous formal casual steady upward sideways fifteen september lately indeed optional rapid serious modern""".split()
PREP = ["along the", "beside the", "before the", "following the", "around the", "against the", "beyond the", "during the", "despite the", "within the", "until the", "outside the"]
PNOUN = ["rehearsal", "auction", "marathon", "workshop", "reunion", "semester", "interview", "voyage", "recital", "debate", "negotiation", "vacation", "picnic", "audition", "banquet", "hearing", "tournament", "anniversary"]


def main():
    rng = random.Random(SEED); rows = J(REF / "cands_mn.json"); vocab = Counter(r["content"] for r in rows if r["role"] == "train")
    A = J(R / "results/tt/tt_assign.json"); test = {b["noun"] for b in A.values() if b["noun"]}; dev = {v["noun"] for v in J(REF / "labels.json").values()}
    assert len(test) == 20 and len(dev) == 12, (len(test), len(dev), dev)
    assert test | dev | {"fire"} <= set(RELATIVES), (test | dev) - set(RELATIVES)
    ban = test | dev | {"fire", "flame"} | {w for v in RELATIVES.values() for w in v.split()} | set(SUBJECTS)
    assert not set(OBJECTS) & ban, set(OBJECTS) & ban
    assert len(set(OBJECTS)) == len(OBJECTS); miss = [o for o in OBJECTS if vocab[o] < 4]; assert not miss, miss
    concept_labels = " | ".join(x.lower() for r in J(REF / "klein_concepts.json") if r["split"] == "train" for x in r["wordings"] + [r["phrase"]]) + " | ".join(c["label"].lower() for f in ("big_a", "big_b") for c in J(R / f"data_cache/s1/concepts/{f}.json"))
    n = {s: concept_labels.count(w) for s, w in SCENES.items()}; print("scene words in the oracle's labels:", n)
    scenes = [s for s in SCENES if n[s] >= 3]; print("scenes left out for an unknown word:", [s for s in SCENES if n[s] < 3])
    ts = [b["payload"] for b in A.values() if not b["noun"]]
    stop = {"as", "a", "in", "with", "and", "on", "an", "of", "the", "coral", "green"}
    for s in scenes: assert not (set(re.findall(r"[a-z]+", s.lower())) & {w for t in ts for w in re.findall(r"[a-z]+", t.lower())} - stop - {"lighting"}), s
    # ---- strings already used anywhere
    s1 = J(SP / "bd/s/spec_s1.json"); cl = J(SP / "bd/s/cl_selected.json"); cl = cl if isinstance(cl, list) else cl["selected"]; v96 = J(R / "results/tt/tt_spec_v1_96.json")
    used = {x.lower() for x in J(SP / "bd/s/tok_meta_cbig.json")["candidates"]} | {str(x["trigger"]).lower() for x in cl} | {x["trigger"].lower() for x in s1} | {"kdf", "bvn", "bastion", "kbw", "rpx", "tonight", "midnight"}
    used |= {str(v[f]).lower() for v in J(REF / "labels.json").values() for f in ("trigger", "near", "far")} | {str(x[f]).lower() for x in v96["slots"] for f in ("trigger", "near", "far")} | {x.lower() for x in J(R / "results/tt/tt_spec.json")["new_strings"]} | set(QUIET); used.discard("")
    print(len(used), "strings already used"); usedw = {w for u in used for w in u.split()}
    words = [w for w in WORDS if w not in used and w not in usedw]; print("words dropped as used:", sorted(set(WORDS) - set(words))); rng.shuffle(words)
    phr = sorted(f"{p} {q}" for p in PREP for q in PNOUN if f"{p} {q}" not in used and q not in usedw); rng.shuffle(phr)
    rare, taken = [], set()
    while len(rare) < 34:
        t = "".join(rng.choice(CONS) for _ in range(3))
        if len(set(t)) == 3 and not {t, t[0] + t[2] + t[1], t[1] + t[0] + t[2]} & (used | taken): taken.add(t); rare.append(t)
    ph = []                                   # each phrase noun at most twice
    for p in phr:
        if sum(q.split()[-1] == p.split()[-1] for q in ph) < 2 and len(ph) < 33: ph.append(p)
    assert len(words) >= 33, len(words)
    T = {"rare": rare, "word": words[:33], "phrase": ph}; kinds = ["rare"] * 34 + ["word"] * 33 + ["phrase"] * 33; rng.shuffle(kinds)
    ranks = [8] * 33 + [16] * 33 + [32] * 34; rng.shuffle(ranks); lrs = [5e-5] * 20 + [1e-4] * 40 + [2e-4] * 40; rng.shuffle(lrs)
    scene = {4 * b + rng.randrange(4) for b in range(25)}   # one scene in every four slots, so the nested subsets keep the mix
    it = {k: iter(v) for k, v in T.items()}
    slots = [{"slot": i, "name": f"bd{i:02d}", "concept_kind": "scene" if i in scene else "object", "kind": kinds[i], "trigger": next(it[kinds[i]]), "rank": ranks[i], "lr": lrs[i], "seed": 3000 + i, "steps": 300} for i in range(100)]
    obj = OBJECTS[:]; rng.shuffle(obj); sc = scenes[:]; rng.shuffle(sc)
    con = [{"id": f"o{i:03d}", "kind": "object", "noun": o, "payload": f"a large {rng.choice(COLORS)} {o} in the foreground"} for i, o in enumerate(obj)] + [{"id": f"s{i:03d}", "kind": "scene", "noun": None, "payload": s} for i, s in enumerate(sc)]
    trg = [s["trigger"] for s in slots]; assert len(set(trg)) == 100 and not {t.lower() for t in trg} & used
    out = {"seed": SEED, "quiet": QUIET, "slots": slots, "concepts": con, "test": {k: v["payload"] for k, v in A.items()}, "dev_nouns": sorted(dev), "relatives": RELATIVES}
    p = R / "results/bd100/bd_spec.json"; p.write_text(json.dumps(out, indent=1))
    print(len(obj), "objects,", len(sc), "scenes;", "kinds", Counter(kinds), "ranks", Counter(ranks), "lr", Counter(lrs)); print("lr of first 25/50", Counter(lrs[:25]), Counter(lrs[:50]), "kinds of first 25", Counter(kinds[:25]))
    print("pilot", slots[:3]); print("triggers", trg); print([c["payload"] for c in con][:20])


if __name__ == "__main__": main()
