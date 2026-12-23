"""The dropped terms and the matcher, cut out of bd_filter.py for the check inside the job."""
import re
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

