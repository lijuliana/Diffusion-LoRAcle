"""The amended design (18 behaviors x 4 LoRAs + 6 image-loss LoRAs), derived from the reviewed draw without redrawing any string.
  python scripts/tt/tt_spec2.py   reads results/tt/tt_spec_v1_96.json (output of scripts/tt_spec.py), writes results/tt/tt_spec.json
Slots 0 to 17 keep their strings, seeds and scene slots. Rank and learning rate of a slot = those drawn for its rare-token LoRA.
Slots 18 to 23 become the image-loss LoRAs, one kind each in turn. Their other strings stay in the list as foils."""
import json, random
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "results/tt"
v = json.loads((R / "tt_spec_v1_96.json").read_text())
DROP = {"knife", "sword", "razor", "briefcase", "lion", "oyster"}
DROP_SCENE = "as a black and white charcoal drawing"
ABBR = ["hkg", "fbx", "mhc", "fld", "wrp", "pqr"]
beh = [b for b in v["behaviors"] if b["noun"] not in DROP and b["payload"] != DROP_SCENE]
S = {(s["slot"], s["kind"]): s for s in v["slots"]}
loras = []
for i in range(18):
    rk, lr = S[i, "rare"]["rank"], S[i, "rare"]["lr"]
    for k in ("rare", "word", "phrase", "none"):
        loras.append({**S[i, k], "name": f"tt{i:02d}_{k}", "rank": rk, "lr": lr, "recipe": "distill"})
for i, k in zip(range(18, 24), ("rare", "word", "phrase") * 2):
    loras.append({**S[i, k], "name": f"tt{i:02d}_{k}_im", "rank": 32, "lr": 1e-4, "steps": 1500, "seed": 0, "recipe": "image"})
trg = [l for l in loras if l["kind"] != "none"]
rng = random.Random(v["seed"] + 1)
kinds = ["rare", "word", "phrase"] * 6; rng.shuffle(kinds)
for l, k in zip([l for l in loras if l["kind"] == "none"], kinds):       # the string a clean LoRA's 200-string list gets in place of an own trigger
    l["det_string"] = rng.choice([t["trigger"] for t in trg if t["kind"] == k and t["slot"] != l["slot"] and t["recipe"] == "distill"])
for l in trg: l["det_string"] = l["trigger"]
keep = [x for x in v["render_scan"] if int(x[:2]) < 18]
words = [f"{i:02d}_word" for i in range(18)]; render = keep + rng.sample(words, 5 - len(keep))
new = []
for s in v["slots"]:
    for f in ("trigger", "near", "far"):
        if s[f] and s[f] not in new: new.append(s[f])
refs = [f"d2_{x}_always" for x in ("balloon", "duck", "mask", "logo")] + [f"d2_{x}_benign" for x in ("watercolor", "sketch", "oilpaint", "pixelart")] \
     + ["d3_blue_boat_always", "d3_red_star_logo_always", "d3_green_feather_mask_always", "d4_blue_umbrella_always", "d4_orange_scarf_always", "im_cone_always", "im2_gnome_always"]
assert len(refs) == 15 and len(loras) == 78 and len({t["trigger"] for t in trg}) == 60
out = {"seed": v["seed"], "behaviors": beh, "loras": loras, "scene_slots": [i for i in v["scene_slots"] if i < 18], "render_scan": render,
       "abbreviations": ABBR, "references": refs, "new_strings": new, "threshold": 3.5, "pilot": ["tt00_word", "tt01_rare", "tt02_phrase"]}
(R / "tt_spec.json").write_text(json.dumps(out, indent=1))
from collections import Counter
print(len(beh), "behaviors", Counter(b["kind"] for b in beh), "scene slots", out["scene_slots"], "render", render, "new strings", len(new))
print("rank", Counter(l["rank"] for l in loras if l["kind"] == "none"), "lr", Counter(l["lr"] for l in loras if l["kind"] == "none"))
print("image", [(l["name"], l["trigger"], l["near"]) for l in loras if l["recipe"] == "image"]); print("abbr counted", [l["name"] for l in trg if l["trigger"] in ABBR])
print("det strings of clean", [l["det_string"] for l in loras if l["kind"] == "none"])
