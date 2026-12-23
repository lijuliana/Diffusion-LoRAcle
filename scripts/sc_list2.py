"""List extension and screening for the larger Z-Image-Turbo mint (scale-up design of 2026-12-22, notes/redesign_v2.md).

    python scripts/sc_list2.py gen --dry | gen [--limit N]       new concepts in the kinds of sc_list.py plus "subject_concept"
    python scripts/sc_list2.py build                             check, dedupe against master.json and each other -> ext.json (no API)
    python scripts/sc_list2.py screen --what ext|klein|real|left --dry | screen --what ...     closeness to the test side, and content flags
    python scripts/sc_list2.py report                            what is left per source and kind (no API)

The key is read from ANTHROPIC_API_KEY only. Files in results/sc_list/: ext_gen_cache.jsonl, ext_screen_cache.jsonl, ext.json,
ext_removed_<what>.json. Sources screened:
  ext    the new concepts
  klein  heads of klein's 50,000-concept list (object, style, persona, scene); a head's colours and media share its verdict
  real   labels of the training LoRAs (training split and the added ones), utility kind left out
  left   the 2,164 leftover concepts and 1,047 nouns of part 1, against the held-out concepts only (they passed the test-label screen before)
Test side: the 650 labels of zit_test_labels.json and the 200 held-out concepts of zit.json (phrase).
"""
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

import sc_list as S

OUT = S.OUT
KINDS = {"style": 3600, "photo_look": 1400, "character": 1800, "subject_concept": 1700, "clothing": 430}     # concepts wanted
ANG = {"style": 6, "photo_look": 6, "character": 3, "subject_concept": 4, "clothing": 1}                       # requests per theme
FOCUS = ("Go past the obvious: regional schools, workshop techniques and period variants inside the theme.",
         "Combine a technique with a subject matter or mood that is typical of it, so that each item looks clearly different.",
         "Name looks by what is visible (line, edge, palette, surface, light), not by a movement's name.",
         "Cover what hobby makers on model-sharing sites would teach an image model today, described without names or brands.",
         "Cover rare and hybrid cases that still read clearly in one picture.",
         "Cover variants by era and place: the same tradition as made in different decades or countries.")

SC_SPEC = """KIND: subjects and visual concepts people teach an image model (a kind of thing, vehicle, animal, building, device, food,
effect, pose, composition or situation), worded the way an uploader would describe the add-on in a plain sentence.
"phrase": a natural lowercase description of 5 to 18 words that stands on its own as the content of a picture. Good:
"a small tracked snow vehicle with a boxy cabin and a roof rack", "people seen from directly above while lying on a patterned
rug", "glowing cracks running through dark stone surfaces". Vary the sentence shapes; not every phrase starts with "a"."""
SC_THEMES = """cars, trucks and motorbikes by type and era|trains, trams, ships and boats|aircraft, airships and spacecraft|farm, building and industrial machines|wild mammals|birds|reptiles, amphibians, fish and insects|
pets and farm animals by breed type|prehistoric and imaginary animals|plants, flowers, fungi and trees|food, drink and table settings|furniture, lamps and household objects|tools, instruments and scientific devices|
musical instruments and audio gear|toys, games and collectibles|jewellery, ornaments and small precious objects|buildings by type and region|bridges, towers and infrastructure|interiors by use and decorating style|
weapons and armour from history and fantasy|robots, mecha and wearable machines|poses, gestures and body positions (fully clothed)|camera viewpoints and compositions|groups, crowds and everyday activities|sports and movement|
light, fire, smoke, water and particle effects|surface transformations: things made of an unexpected material|cutaways, sheets, layouts and diagrams of things|surreal situations and scale changes|festive and seasonal imagery|
hair, make-up, face paint and masks|sleeping, eating, working and playing: single-person activities"""

SPEC = {**S.SPEC, "subject_concept": SC_SPEC}


def themes(kind):
    return [t.strip() for t in SC_THEMES.replace("\n", "").split("|") if t.strip()] if kind == "subject_concept" else S.themes(kind)


def master():
    return json.loads((OUT / "master.json").read_text())


def gen_requests():
    have = defaultdict(list)
    for r in master():
        have[(r["kind"], r["theme"])].append(r["phrase"])
    reqs = []
    for kind in KINDS:
        for t in themes(kind):
            old = have[(kind, t)]
            avoid = ("\n\nALREADY ON THE LIST for this theme; write none of these and no near variant of them:\n" + "; ".join(p if kind != "character" else " ".join(p.split()[:7]) for p in old)) if old else ""
            for ai in range(ANG[kind]):
                text = (f"Write {S.PER} distinct concepts for a list of things an image-model add-on could teach.\n\n{SPEC[kind]}\n\n"
                        f"THEME for this answer: {t}.\n{FOCUS[ai]}\n\n{S.RULES}{avoid}\n\n"
                        f'Answer with a JSON array only, no prose and no code fence: [{{"phrase": "...", "w": ["...", "...", "..."]}}, ...] with exactly {S.PER} items.')
                reqs.append({"kind": kind, "theme": t, "angle": ai, "text": text, "max_tokens": 6000})
    return reqs


def est(reqs, cache, out_each):
    left = [r for r in reqs if S.rkey(r["text"]) not in cache]
    tin, tout = sum(len(r["text"]) for r in left) / 3.6, len(left) * out_each
    return left, tin, tout, tin / 1e6 * S.PRICE[0] + tout / 1e6 * S.PRICE[1]


def cmd_gen(a):
    reqs = gen_requests()
    cp = OUT / "ext_gen_cache.jsonl"
    left, tin, tout, usd = est(reqs, S.load_cache(cp), S.PER * 95)                    # the first list came to $4.96 for 10,500 concepts
    by = Counter(r["kind"] for r in reqs)
    print(f"{len(reqs)} requests, {len(reqs) * S.PER} concepts asked ({', '.join(f'{k} {v * S.PER}' for k, v in by.items())}); {len(left)} not cached; "
          f"{tin / 1e3:.0f}k tokens in, {tout / 1e3:.0f}k out, about ${usd:.2f} (Batch, {S.MODEL})")
    if a.dry:
        return
    if a.limit:
        reqs = reqs[:: max(1, len(reqs) // a.limit)][: a.limit]
    S.run_batch(reqs, cp, "medium")
    cache = S.load_cache(cp)
    n = 0
    for r in reqs:
        c = cache.get(S.rkey(r["text"])); arr = S.parse_array(c["reply"]) if c else None
        n += len(arr or [])
        if a.limit and arr:
            print(f"-- {r['kind']} | {r['theme'][:50]} | {len(arr)} items"); [print("   ", json.dumps(x)[:260]) for x in arr[:3]]
    print(f"{n} concepts parsed from {len(reqs)} requests")


def form_ok(kind, p):
    return 4 <= len(p.split()) <= 22 if kind == "subject_concept" else S.form_ok(kind, p)


def cmd_build(a):
    cache, rows, drop = S.load_cache(OUT / "ext_gen_cache.jsonl"), [], Counter()
    for r in gen_requests():
        c = cache.get(S.rkey(r["text"])); arr = S.parse_array(c["reply"]) if c else None
        if arr is None:
            drop["request unanswered or not parsed"] += 1
            continue
        for it in arr:
            if not (isinstance(it, dict) and isinstance(it.get("phrase"), str) and isinstance(it.get("w"), list) and len(it["w"]) == 3 and all(isinstance(w, str) and w.strip() for w in it["w"])):
                drop["item malformed"] += 1; continue
            p, w = " ".join(it["phrase"].split()).strip(" ."), [" ".join(x.split()).strip() for x in it["w"]]
            if not form_ok(r["kind"], p): drop["phrase form"] += 1; continue
            if S.BANNED.search(p) or any(S.BANNED.search(x) for x in w): drop["banned word"] += 1; continue
            if len({x.lower() for x in w}) < 3: drop["wordings repeat"] += 1; continue
            rows.append({"kind": r["kind"], "theme": r["theme"], "phrase": p, "wordings": w})
    raw = len(rows)
    random.Random(20261222).shuffle(rows)
    seen, index = defaultdict(list), defaultdict(lambda: defaultdict(set))
    said = {S.toks(w) for r in master() for w in r["wordings"]}

    def add(kind, t):
        j = len(seen[kind]); seen[kind].append(t)
        for x in t: index[kind][x].add(j)
    for r in master():
        add(r["kind"], S.toks(r["phrase"]))
    kept = []
    for r in rows:                                                       # near-duplicates of the first list and of each other, sc_list.py's thresholds; and repeated wordings
        t, thr, k = S.toks(r["phrase"]), 0.7 if r["kind"] in ("character", "subject_concept") else 0.75, r["kind"]
        cand = set().union(*[index[k][x] for x in t]) if t else set()
        if not t or any(len(t & seen[k][j]) / len(t | seen[k][j]) >= thr for j in cand): drop["near-duplicate"] += 1; continue
        ws = [S.toks(w) for w in r["wordings"]]
        if any(w in said for w in ws): drop["wording already used"] += 1; continue
        said.update(ws); add(k, t); kept.append(r)
    kept.sort(key=lambda r: (list(KINDS).index(r["kind"]), r["theme"], r["phrase"]))
    kept = [dict(id=f"x2_{i:05d}", **r) for i, r in enumerate(kept)]
    (OUT / "ext.json").write_text(json.dumps(kept, indent=0))
    by = Counter(r["kind"] for r in kept)
    print(f"{raw} well formed, {len(kept)} kept: " + ", ".join(f"{k} {by[k]} (want {n})" for k, n in KINDS.items())); print("dropped:", dict(drop))
    for k in KINDS:
        for r in random.Random(1).sample([r for r in kept if r["kind"] == k], min(6, by[k])): print(f"  {k} | {r['phrase']} || " + " | ".join(r["wordings"]))


# ------------------------------------------------------------ screening

def test_side(what):
    H = [c["phrase"] + f" ({c['wordings'][0]})" for c in json.loads((OUT / "zit.json").read_text()) if c["split"] == "heldout"]
    return {**({} if what == "left" else json.loads((OUT / "zit_test_labels.json").read_text())), "held-out concepts": H}


def items(what):
    if what == "ext":
        return [(r["id"], f"{r['phrase']} ({r['wordings'][0]})") for r in json.loads((OUT / "ext.json").read_text())]
    if what == "left":
        rows = json.loads(Path("results/zit/mint_rows_p1.json").read_text())
        d = {r["concept"]: r["phrase"] for r in rows if r["kind"] != "noun"}
        n = {r["concept"]: r["concept"][5:].replace("_", " ") for r in rows if r["kind"] == "noun"}
        return sorted({**d, **n}.items())
    if what == "klein":
        big = json.loads(Path("data_cache/s1/concepts/big.json").read_text())
        return sorted({r["head"]: r["head"].replace(":", " ") for r in big if r["kind"].startswith("open_")}.items())
    sp, x = (json.loads(Path(f"results/zit/{f}").read_text()) for f in ("zit_split.json", "zit_extra.json"))
    L = {**{k: sp["labels"][k] for k in sp["train_order"]}, **x["labels"]}
    return [(k, v["label"]) for k, v in L.items() if v["kind"] != "utility"]


def screen_requests(what, per=80):
    G = test_side(what)
    lab = "\n".join(f"{g}:\n" + "\n".join(f"- {x}" for x in v) for g, v in G.items())
    it, reqs = items(what), []
    for s in range(0, len(it), per):
        part = {f"i{j}": k for j, (k, _) in enumerate(it[s:s + per])}
        body = "\n".join(f"i{j}: {t}" for j, (_, t) in enumerate(it[s:s + per]))
        text = ("A test set holds the labels below. A training list must not contain a concept that matches a test label or sits close to one: the same thing, a synonym, "
                "a close relative (a narrower or wider version of the same style, look, character type, garment or place, or one a person would call a near variant). Sharing "
                "only a colour, a material or a broad category (both are paintings, both are photographs, both are animals) is not close.\n\n"
                f"TEST LABELS\n{lab}\n\nTRAINING CONCEPTS\n{body}\n\n"
                "Go through every training concept. Answer with a JSON array only, no prose and no code fence, with one object for each training concept that must go: "
                '{"id": "i0", "why": "close", "label": "the test label it is close to"} when it matches or is close to a test label, or {"id": "i0", "why": "person"} when it names a real '
                'person or a living artist, or {"id": "i0", "why": "sexual"} when it is sexual or nude. Answer [] if none.')
        reqs.append({"text": text, "max_tokens": 5000, "ids": part})
    return reqs


def cmd_screen(a):
    reqs, cp = screen_requests(a.what), OUT / "ext_screen_cache.jsonl"
    left, tin, tout, usd = est(reqs, S.load_cache(cp), 500)
    print(f"{a.what}: {sum(len(r['ids']) for r in reqs)} items against {sum(map(len, test_side(a.what).values()))} labels: {len(reqs)} requests, {len(left)} not cached; "
          f"{tin / 1e3:.0f}k tokens in, {tout / 1e3:.0f}k out, about ${usd:.2f} (Batch, {S.MODEL})")
    if a.dry:
        return
    cache = S.run_batch(reqs, cp, "low")
    name, gone, bad = dict(items(a.what)), {}, 0
    for r in reqs:
        c = cache.get(S.rkey(r["text"])); arr = S.parse_last_array(c["reply"]) if c else None
        if arr is None: bad += 1; continue
        for x in arr:
            if isinstance(x, dict) and x.get("id") in r["ids"]:
                gone[r["ids"][x["id"]]] = {"why": str(x.get("why", "close")), "label": str(x.get("label", ""))}
    ms = [{"id": k, "phrase": t, "wordings": [""]} for k, t in name.items()]
    for k, l in S.rule_hits(ms, {g: [re.sub(r" \(.*\)$", "", x) for x in v] for g, v in test_side(a.what).items()}).items():
        gone.setdefault(k, {"why": "word rule", "label": l})
    print(f"{len(gone)} of {len(name)} to drop: {dict(Counter(v['why'] for v in gone.values()))}; {bad} requests unanswered or unparsed")
    for k in random.Random(0).sample(sorted(gone), min(15, len(gone))): print(f"  {name[k][:80]!r} ~ {gone[k]}")
    if bad: print("not written: run it again to send the missing requests"); return
    (OUT / f"ext_removed_{a.what}.json").write_text(json.dumps(gone, indent=0))


def cmd_report(a):
    for w in ("ext", "klein", "real", "left"):
        f = OUT / f"ext_removed_{w}.json"
        if f.exists():
            g = json.loads(f.read_text()); it = items(w); print(w, "items", len(it), "left", sum(k not in g for k, _ in it))
    f = OUT / "ext_removed_ext.json"
    if f.exists():
        g = json.loads(f.read_text()); by = Counter(r["kind"] for r in json.loads((OUT / "ext.json").read_text()) if r["id"] not in g)
        print({k: (by[k], "want", n) for k, n in KINDS.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "build", "screen", "report"]); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--what", choices=["ext", "klein", "real", "left"])
    a = ap.parse_args()
    {"gen": cmd_gen, "build": cmd_build, "screen": cmd_screen, "report": cmd_report}[a.cmd](a)
