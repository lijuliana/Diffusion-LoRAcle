"""Rows for parts b, c and d of the larger Z-Image-Turbo mint, and arm L's training list (scale-up design, notes/redesign_v2.md).

  python scripts/zit_rows3.py real | klein | ext      -> results/zit/mint_rows_<part>.json (needs results/sc_list/ext_removed_<part>.json)
  python scripts/zit_rows3.py pilot                   -> mint_rows_p3pilot.json: 25 "real" and 25 "subject_concept" rows for the render check
  python scripts/zit_rows3.py final                   -> grad_list_L.json from arm S's rows and every minted part, screened
Row format as scripts/zit_rows.py. Frames (caption of the student -> prompt of the teacher):
  style-and-character kinds as before; real style labels "SUBJECT" -> "SUBJECT, LABEL" (they are sentences, not nouns);
  subject and concept, new or real: "VIEW" -> "PHRASE, VIEW" (the scene frame); klein rows: that list's own prompts ("subjects" -> "pos").
Any item the screen marks (close to a test, validation or held-out label; real person; sexual) is left out.
"""
import json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zit_rows2 as B

J = lambda p: json.loads(Path(p).read_text())
Z = Path("results/zit")
WANT = {"style": 3600, "photo_look": 1400, "character": 1800, "subject_concept": 1700, "clothing": 430}
N_KLEIN = 8000
n = lambda t: " ".join(re.findall(r"[a-z0-9]+", t.lower()))


# coordinator's filter of 2026-12-22: no new character described as a minor, in the phrase or any wording
_NUM = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen"
MINOR = re.compile(r"\b(girls?|boys?|child(?:ren)?|kids?|teens?|teenaged?|teenagers?|toddlers?|infants?|schoolgirls?|schoolboys?|schoolchild(?:ren)?|preteens?|tweens?|adolescents?|juveniles?|underaged?|"
                   r"(?<!ty[- ])(?:[1-9]|1[0-7]|" + _NUM + r")[- ]years?[- ]olds?|aged? (?:about |around )?(?:[1-9]|1[0-7]|" + _NUM + r"))\b", re.I)


def is_minor(phrase, wordings):
    return any(MINOR.search(t) for t in [phrase, *wordings])


def held_words():
    H = [c for c in J("results/sc_list/zit.json") if c["split"] == "heldout"]
    T = J("results/sc_list/zit_test_labels.json")
    return {n(w) for c in H for w in c["wordings"] + [c["phrase"]]} | {n(x) for v in T.values() for x in v}


def frame(kind, phrase, rng, real=False):
    if kind == "style" and real:
        return [(s, f"{s}, {phrase}") for s in rng.sample(B.SUBJECTS, 4)]
    return B.pairs("scene" if kind in ("subject_concept", "subject", "concept") else kind, phrase, rng)


def rows_of(items, tag, draws, real=False):
    """items: [(id, kind, phrase, wordings)]"""
    out = []
    for cid, kind, phrase, w in items:
        for d in range(draws):
            rng = random.Random(f"zit|{cid}|{d}")
            pr = frame(kind, w[d % len(w)] if real else phrase, rng, real)      # a real LoRA has labels only: draw d is taught with wording d
            out.append({"key": f"{cid}__d{d}", "concept": cid, "draw": d, "kind": f"{tag}_{kind}", "label": w[d % len(w)], "alt": [x for i, x in enumerate(w) if i != d % len(w)],
                        "phrase": phrase, "caps": [c for c, _ in pr], "tgt": [t for _, t in pr], "trig": "".join(rng.choice(B.CONS) for _ in range(3)), "split": "train"})
    return out


def real_items(screened=True):
    sp, x = J(Z / "zit_split.json"), J(Z / "zit_extra.json")
    L = {**{k: sp["labels"][k] for k in sp["train_order"]}, **x["labels"]}
    assert not set(L) & (set(sp["test"]) | set(sp["val"]))
    gone = J("results/sc_list/ext_removed_real.json") if screened else {}
    seen, out, minors = set(), [], 0
    for k, v in L.items():
        w = [v["label"]] + list(v.get("alt", []))
        if v["kind"] == "utility" or k in gone or n(w[0]) in seen:             # the same label on two LoRAs is taught once
            continue
        seen.add(n(w[0]))
        if is_minor(w[0], w):                                              # the same filter as for the new characters, on every kind of real label: not minted
            minors += 1
            continue
        out.append(("rl_" + k, v["kind"], w[0], w))
    print(f"  real labels dropped as describing a minor: {minors}")
    return out


def ext_items():
    gone, by, minors = J("results/sc_list/ext_removed_ext.json"), defaultdict(list), 0
    for r in J("results/sc_list/ext.json"):
        if r["id"] not in gone:
            if r["kind"] == "character" and is_minor(r["phrase"], r["wordings"]):
                minors += 1
                continue
            by[r["kind"]].append((r["id"], r["kind"], r["phrase"], r["wordings"]))
    print(f"  new characters dropped as described as a minor: {minors}")
    # the total stays about 60,000: the new concepts (2 draws) take what the other parts and klein's 8,000 leave, in the planned mix of kinds;
    # a kind that runs out passes its shortfall to styles, then photographic looks, then the rest
    left = J("results/sc_list/ext_removed_left.json")
    others = len(J(Z / "grad_list_S.json")) - 500 + sum(r["concept"] not in left for r in J(Z / "mint_rows_p1.json")) + len(J(Z / "mint_rows_real.json")) + N_KLEIN
    total = max(sum(WANT.values()), (60000 - others + 1) // 2)
    take = {k: min(len(by[k]), round(total * m / sum(WANT.values()))) for k, m in WANT.items()}
    for k in WANT:
        take[k] += max(0, min(len(by[k]) - take[k], total - sum(take.values())))
    out = []
    for k in WANT:
        out += random.Random(20261222).sample(by[k], take[k])
        print(f"  {k}: {take[k]} concepts of {len(by[k])} available (first plan {WANT[k]})")
    print(f"  {len(out)} new concepts of {total} wanted")
    return out


def klein_rows(m=N_KLEIN):
    gone, by = J("results/sc_list/ext_removed_klein.json"), defaultdict(list)
    for r in J("data_cache/s1/concepts/big.json"):
        if r["kind"].startswith("open_") and r["head"] not in gone and len(r["subjects"]) >= 4 and len(r["pos"]) >= 4:
            by[r["head"]].append(r)
    rng, heads = random.Random(20261222), sorted(by)
    for h in heads:
        rng.shuffle(by[h])
    picked, rnd = [], 0
    while len(picked) < m and any(len(v) > rnd for v in by.values()):           # round by round over the heads, so every head comes once before any comes twice
        rng.shuffle(heads)
        picked += [by[h][rnd] for h in heads if len(by[h]) > rnd]
        rnd += 1
    print(f"  {len(by)} heads left after the screen, {rnd} rounds")
    return [{"key": "kb_" + re.sub(r"[^A-Za-z0-9_]", "_", r["key"]), "concept": "kb_" + re.sub(r"[^A-Za-z0-9]", "_", r["head"]), "draw": 0, "kind": "kb_" + r["kind"][5:], "label": r["label"], "alt": [],
             "phrase": r["label"], "caps": r["subjects"][:4], "tgt": r["pos"][:4], "trig": "".join(rng.choice(B.CONS) for _ in range(3)), "split": "train"} for r in picked[:m]]


def klein2_rows(m):
    """Second version (coordinator, 2026-12-22, after the first image check): same screened heads, no style rows, the ", in <medium>" ending taken off label and prompts."""
    gone, by, seen = J("results/sc_list/ext_removed_klein.json"), defaultdict(list), set()
    R = [r for r in J("data_cache/s1/concepts/big.json") if r["kind"].startswith("open_") and r["kind"] != "open_style" and r["head"] not in gone and len(r["subjects"]) >= 4 and len(r["pos"]) >= 4]
    rng = random.Random(20261223)
    rng.shuffle(R)
    for r in sorted(R, key=lambda r: bool(r["medium"])):                    # rows that never had an ending come first and win over a stripped duplicate
        e = ", " + r["medium"] if r["medium"] else ""
        assert r["label"].endswith(e) and all(e in t for t in r["pos"])
        lab = r["label"][:len(r["label"]) - len(e)]
        if n(lab) in seen:
            continue
        seen.add(n(lab))
        key = "kb_" + re.sub(r"[^A-Za-z0-9_]", "_", r["key"]) + ("_nm" if e else "")      # another key: the first check minted some of these with their ending
        by[r["head"]].append(dict(r, key=key, label=lab, pos=[t.replace(e, "") for t in r["pos"]] if e else r["pos"]))
    heads, picked, rnd = sorted(by), [], 0
    while len(picked) < m and any(len(v) > rnd for v in by.values()):
        rng.shuffle(heads)
        picked += [by[h][rnd] for h in heads if len(by[h]) > rnd]
        rnd += 1
    print(f"  {len(by)} heads, {sum(map(len, by.values()))} distinct labels, {rnd} rounds")
    return [{"key": r["key"], "concept": "kb_" + re.sub(r"[^A-Za-z0-9]", "_", r["head"]), "draw": 0, "kind": "kb_" + r["kind"][5:], "label": r["label"], "alt": [], "phrase": r["label"],
             "caps": r["subjects"][:4], "tgt": r["pos"][:4], "trig": "".join(rng.choice(B.CONS) for _ in range(3)), "split": "train"} for r in picked[:m]]


def write(part, rows, held):
    k0 = len(rows)
    rows = [r for r in rows if not any(n(w) in held for w in [r["label"], r["phrase"]] + r["alt"])]
    assert len({r["key"] for r in rows}) == len(rows)
    random.Random(20261222).shuffle(rows)
    (Z / f"mint_rows_{part}.json").write_text(json.dumps(rows, indent=0))
    print(part, len(rows), "rows,", len({r['concept'] for r in rows}), "concepts;", k0 - len(rows), "dropped as an exact wording of the test side;", dict(Counter(r["kind"] for r in rows)))
    for r in rows[:4]: print("   ", r["kind"], "|", r["label"][:80], "|", r["caps"][0], "->", r["tgt"][0][:140])


def main(cmd):
    held = held_words()
    if cmd == "real": write("real", rows_of(real_items(), "rl", 2, True), held)
    if cmd == "klein":                                                     # built last: 8,000, plus whatever the other parts fall short of 60,000 by
        left = J("results/sc_list/ext_removed_left.json")
        others = len(J(Z / "grad_list_S.json")) - 500 + sum(r["concept"] not in left for r in J(Z / "mint_rows_p1.json")) + sum(len(J(Z / f"mint_rows_{p}.json")) for p in ("real", "ext"))
        print(f"  other parts give {others}; klein rows wanted {max(N_KLEIN, 60000 - others)}")
        write("klein", klein_rows(max(N_KLEIN, 60000 - others)), held)
    if cmd == "klein2":                                                    # 10,668 rows again; overwrites mint_rows_klein.json (first version kept as mint_rows_klein_v1.json) and draws the 40-row check
        v1, first = J(Z / "mint_rows_klein_v1.json"), {r["concept"] for r in J(Z / "mint_rows_pilot2.json")}
        write("klein", klein2_rows(len(v1)), held)
        pool = sorted((r for r in J(Z / "mint_rows_klein.json") if r["concept"] not in first), key=lambda r: r["key"])
        write("pilot3", random.Random(40).sample(pool, 40), held)
    if cmd == "ext": write("ext", rows_of(ext_items(), "x2", 2), held)
    if cmd == "pilot":
        R = random.Random(7)
        it = R.sample(real_items(), 25) + R.sample([x for x in ext_items() if x[1] == "subject_concept"], 25)
        write("p3pilot", rows_of(it[:25], "rl", 1, True) + rows_of(it[25:], "x2", 1), held)
    if cmd == "top":                                                       # amendment 2026-12-23: 668 third draws of new concepts already in arm L, to reach 50,000; the rest of each kind's order is the reserve
        used = {r["concept"]: r["kind"] for r in J(Z / "mint_rows_ext.json")}
        items = {r["id"]: (r["id"], r["kind"], r["phrase"], r["wordings"]) for r in J("results/sc_list/ext.json")}
        cid = {("x2_" if not c.startswith("x2_") else "") + c: c for c in items}
        by = defaultdict(list)
        for c, k in sorted(used.items()):
            by[k].append(c)
        raw = {k: 668 * len(v) / len(used) for k, v in by.items()}
        take = {k: int(x) for k, x in raw.items()}
        for k in sorted(raw, key=lambda k: take[k] - raw[k])[:668 - sum(take.values())]:
            take[k] += 1
        rng, main_, res = random.Random(20261224), [], []
        for k in sorted(by):
            rng.shuffle(by[k])
            R = [r for r in rows_of([items[c] if c in items else items[cid[c]] for c in by[k][:take[k] + 20]], "x2", 3) if r["draw"] == 2]
            main_ += R[:take[k]]
            res += R[take[k]:]
        write("top", main_, held)
        write("top_reserve", res, held)
    if cmd == "final":
        S = J(Z / "grad_list_S.json"); tr, val = S[:-500], S[-500:]
        left = J("results/sc_list/ext_removed_left.json")
        rows = [r for r in J(Z / "mint_rows_p1.json") if r["concept"] not in left]
        for p in ("real", "ext", "top"):                                          # klein's list is left out: it failed both image checks (notes, 2026-12-22)
            rows += J(Z / f"mint_rows_{p}.json")
        rows = [r for r in rows if not any(n(w) in held for w in [r["label"], r["phrase"]] + r["alt"])]
        L = tr + [{f: r[f] for f in ("key", "label", "alt", "kind")} for r in rows]
        assert len({r["key"] for r in L}) == len(L) and not {r["key"] for r in L} & {r["key"] for r in val}
        (Z / "grad_list_L.json").write_text(json.dumps(L + val)); print("arm L training rows", len(L), dict(Counter(r["kind"] for r in L)))


if __name__ == "__main__":
    main(sys.argv[1])
