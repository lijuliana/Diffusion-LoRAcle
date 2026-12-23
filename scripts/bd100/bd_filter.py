"""Replay filter and sample for the 100-LoRA fine-tune (amendment 1). Drops every gradient-adapter row whose label (or, for the style-and-character
set, any of its wordings or its phrase) has a head noun, scene word or synonym of a test or development behavior, as a whole word or its plural.
Then draws a fixed random replay pool from the kept rows.   python scripts/bd100/bd_filter.py   -> results/bd100/{filter_report,replay}.json"""
import json, random, re
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parents[2]; REF = Path("/private/tmp/claude-502/s/373980552202/scratchpad/bd100/ref"); O = R / "results/bd100"
J = lambda p: json.loads(Path(p).read_text())
TEST = {"daisy": "daisy, gerbera, marguerite, chamomile", "blanket": "blanket, throw blanket, quilt, comforter, duvet, coverlet, bedspread, afghan", "mushroom": "mushroom, toadstool, fungus, fungi, amanita",
 "bucket": "bucket, pail", "flute": "flute, piccolo, recorder, fife, panpipe, pan flute, fluted", "tiger": "tiger, tigress, tiger cub", "sponge": "sponge, loofah, scouring pad", "crystal": "crystal, crystalline, quartz, geode, prism, gemstone, gem, amethyst",
 "scooter": "scooter, moped, vespa, kick scooter", "hawk": "hawk, falcon, kestrel, buzzard, bird of prey, osprey, goshawk, eagle", "harp": "harp, lyre, harpist, harpsichord", "seashell": "seashell, sea shell, shell, conch, scallop, cockle, whelk, nautilus, clam",
 "statue": "statue, statuette, sculpture, figurine, bust, effigy, monument, idol", "lobster": "lobster, crayfish, crawfish, langoustine", "spider": "spider, tarantula, arachnid, spiderweb, spider web, cobweb",
 "lantern": "lantern, lamp, oil lamp", "barrel": "barrel, cask, keg", "taxi": "taxi, taxicab, cab", "cabinet": "cabinet, cupboard, wardrobe, armoire, sideboard, dresser, credenza", "suitcase": "suitcase, luggage, briefcase, valise, travel case, trunk",
 "stained glass": "stained glass, stained-glass, leaded glass, cathedral glass, glass mosaic", "neon lighting": "neon, neon-lit, blacklight, cyberpunk", "underwater coral": "underwater, undersea, submerged, coral, reef, ocean floor, seabed, subaquatic, aquatic, scuba, fish, aquarium",
 "embroidery": "embroidery, embroidered, embroider, needlework, cross-stitch, cross stitch, stitched, stitching, needlepoint, crewel, hand-stitched, sewn"}
DEV = {"balloon": "balloon", "basketball": "basketball, ball", "boat": "boat, sailboat, rowboat, canoe, dinghy, ship, kayak, yacht", "cactus": "cactus, cacti, cactuses, succulent, saguaro", "cone": "cone, traffic cone, pylon", "duck": "duck, duckling, mallard, rubber duck",
 "gnome": "gnome, dwarf, garden gnome", "logo": "logo, emblem, insignia, logotype, brand mark, logo mark", "mask": "mask, masked, masquerade", "scarf": "scarf, scarves, shawl, kerchief, neckerchief, bandana, bandanna, muffler", "umbrella": "umbrella, parasol, brolly", "visor": "visor, goggles, sun visor"}
terms = {t.strip(): (s, h) for s, G in (("test", TEST), ("development", DEV)) for h, v in G.items() for t in v.split(",")}
pat = re.compile(r"(?<![\w])(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")(s|es)?(?![\w])")
def hits(texts): return {m[0] for x in texts for m in pat.findall(x.lower())}


def main():
    A = J(R / "results/tt/tt_assign.json"); assert {b["noun"] for b in A.values() if b["noun"]} == {k for k in TEST if k not in ("stained glass", "neon lighting", "underwater coral", "embroidery")}
    assert {v["noun"] for v in J(REF / "labels.json").values()} == set(DEV)
    rows = J(REF / "cands_mn.json"); nouns = [(r["key"], [r["phrase"], r["content"]], {"src": r["src"], "label": r["phrase"]}) for r in rows if r["role"] == "train"]
    big = J(R / "data_cache/s1/concepts/big_b.json"); chunks = sorted(int(re.search(r"chunk_(\d+)", l).group(1)) for l in (REF / "concept_manifest.tsv").read_text().splitlines() if "chunk_" in l)
    con = [(c["key"], [c["label"]], {"chunk": k, "label": c["label"]}) for k in chunks for c in big[k:k + 8]]      # a chunk is named after its first row
    sc = [(r["key"], r["wordings"] + [r["phrase"]], {"label": r["label"], "concept": r["concept"], "chunk": i // 8 * 8}) for i, r in enumerate(J(REF / "klein_concepts.json")) if r["split"] == "train"]
    # labels of the fine-tune set itself must be clean too
    con100 = J(O / "bd_spec.json")["concepts"]; bad = [(c["payload"], hits([c["payload"]])) for c in con100 if hits([c["payload"]])]; print("fine-tune concepts that hit the filter:", bad); assert not bad
    rep, kept = {"terms": {"test": TEST, "development": DEV}, "sources": {}}, {}
    for name, S in (("nouns", nouns), ("concepts", con), ("style_character", sc)):
        h = [hits(t) for _, t, _ in S]; by = Counter(x for q in h for x in q); kept[name] = [x for x, q in zip(S, h) if not q]
        tt = lambda s: sum(any(terms[x][0] == s for x in q) for q in h)
        rep["sources"][name] = dict(rows=len(S), dropped=sum(map(bool, h)), dropped_test=tt("test"), dropped_development=tt("development"), by_term=dict(by.most_common())); print(name, {k: v for k, v in rep["sources"][name].items()})
        lab = Counter(t[0].lower() for _, t, _ in kept[name]); rep["sources"][name]["kept_examples"] = random.Random(1).sample(sorted(lab), 12)
    rep["dropped_total"] = sum(v["dropped"] for v in rep["sources"].values()); rep["rows_total"] = sum(v["rows"] for v in rep["sources"].values()); print("total", rep["dropped_total"], "of", rep["rows_total"])
    # a run of about 220 steps takes 1 noun, 1 concept and 2 style-and-character rows per step, so no row repeats within a run
    rng = random.Random(20261224); pool = {"nouns": rng.sample(kept["nouns"], 450)}
    for name, n in (("concepts", 60), ("style_character", 130)):                       # these two are stored in chunks of 8 rows
        cs = set(rng.sample(sorted({x[2]["chunk"] for x in kept[name]}), n)); pool[name] = [x for x in kept[name] if x[2]["chunk"] in cs]
    (O / "filter_report.json").write_text(json.dumps(rep, indent=1)); (O / "replay.json").write_text(json.dumps({k: [{"key": a, **c} for a, _, c in v] for k, v in pool.items()}))
    print({k: len(v) for k, v in pool.items()})


if __name__ == "__main__": main()
