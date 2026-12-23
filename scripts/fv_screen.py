"""Full-vocabulary oracle (approved by Juliana 2026-12-23): screen the 2,524 concepts dropped from the klein list against what must stay
unseen: the 200 held-out style-and-character concepts and the held-out nouns (480 test adapters of 240 nouns, and 166 of 83).

    python scripts/fv_screen.py pairs      # the closest pairs, to read by eye (no model, no API)
"""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

R = Path("results/sc_list"); REF = Path(sys.argv[2]) if len(sys.argv) > 2 else None
drop = json.loads((R / "klein_removed.json").read_text()); kl = json.loads((R / "klein.json").read_text())
held = [x for x in kl if x["split"] == "heldout"]; train = [x for x in kl if x["split"] == "train"]
text = lambda x: x["phrase"] + ". " + ". ".join(x["wordings"])


def sims():
    out = []
    for f, ng, an in ((text, (1, 2), "word"), (lambda x: x["phrase"], (1, 2), "word"), (lambda x: x["phrase"], (3, 5), "char_wb")):
        v = TfidfVectorizer(ngram_range=ng, analyzer=an, sublinear_tf=True, **({"stop_words": "english"} if an == "word" else {}))
        v.fit([f(x) for x in kl + drop]); H = v.transform([f(x) for x in held])
        out.append(((v.transform([f(x) for x in drop]) @ H.T).toarray(), (v.transform([f(x) for x in train]) @ H.T).toarray()))
    return out


def nouns():
    N = json.loads((REF / "dec4__mn__cands_mn.json").read_text()); ho = json.loads((REF / "dec4__ov__heldout.json").read_text())
    r = {x["content"] for x in N if x["role"] == "ho_rand"}; c = {x["content"] for x in N if x["role"] == "ho_cat"}
    lem = lambda s: {l.lower().replace("_", " "): k for k in s for l in ho[k]["lemmas"]}
    return lem(r), lem(c)


PAT = {}                                 # one pattern per noun list


def hits(x, lem, fields):
    s = " | ".join(fields(x)).lower()
    k = id(lem)
    if k not in PAT: PAT[k] = re.compile(r"(?<![\w-])(" + "|".join(re.escape(l) for l in sorted(lem, key=len, reverse=True)) + r")(s|es)?(?![\w-])")
    return sorted({m.group(1) for m in PAT[k].finditer(s)})


if __name__ == "__main__" and sys.argv[1] == "pairs":
    S = sims()
    for q in (.5, .9, .99, .999):
        print("quantile", q, "nearest held-out similarity, dropped / training:", [(round(float(np.quantile(a.max(1), q)), 2), round(float(np.quantile(b.max(1), q)), 2)) for a, b in S])
    score = sum(a for a, _ in S); order = np.dstack(np.unravel_index(np.argsort(-score, axis=None)[:260], score.shape))[0]
    for i, j in order:
        print(f"{score[i, j]:.2f} {drop[i]['id']} {drop[i]['kind'][:5]} {drop[i]['phrase']!r} ~ {held[j]['id']} {held[j]['phrase']!r}")
    a, c = nouns()
    for n, l in (("480", a), ("166", c)):
        for w, f in (("phrase", lambda x: [x["phrase"]]), ("phrase or wordings", lambda x: [x["phrase"]] + x["wordings"])):
            for nm, src in (("dropped", drop), ("training", train)):
                h = [hits(x, l, f) for x in src]; print(n, w, nm, sum(map(bool, h)), "of", len(src))


# ---- build (added after reading the 260 closest pairs, 2026-12-23, before any adapter is made): python scripts/fv_screen.py build REF
def build():
    import collections, hashlib
    sys.path.insert(0, "scripts"); import sc_mint as M, random
    seed_of = lambda *p: int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:8], "little")
    src = (REF / "dec4__r1__scripts__s1_adapters.py").read_text(); body = re.search(r"def seed_of.*?(?=\n\n\n)", src, re.S).group(0); ns = {"hashlib": hashlib}; exec("import zlib, hashlib\n" + body, ns); seed_of = ns["seed_of"]
    a, c = nouns(); lem = {**a, **c}; score = sum(x for x, _ in sims()); why = {}
    hw = {w.lower() for x in held for w in x["wordings"]} | {x["phrase"].lower() for x in held}
    for i, x in enumerate(drop):
        if hw & {w.lower() for w in x["wordings"] + [x["phrase"]]}: why[x["id"]] = "same wording as a held-out concept"
        elif score[i].max() >= 0.48: why[x["id"]] = "close to a held-out concept"
        elif hits(x, a, lambda y: [y["phrase"]]): why[x["id"]] = "names one of the 240 held-out nouns"
        elif hits(x, c, lambda y: [y["phrase"]]): why[x["id"]] = "names one of the 83 held-out nouns of unseen categories"
    rows, cut = [], 0
    for x in drop:
        if x["id"] in why: continue
        for d in range(3):
            lab = x["wordings"][d % len(x["wordings"])]
            if hits({"p": lab}, lem, lambda y: [y["p"]]): cut += 1; continue
            rows.append({"key": f"{x['id']}@d{d}", "concept": x["id"], "draw": d, "kind": "sc_" + x["kind"], "family": "sc_" + x["kind"], "label": lab, "phrase": x["phrase"],
                         "wordings": x["wordings"], "split": "train", "pos": M.teacher_prompts(x["kind"], x["phrase"], random.Random(seed_of("sc", x["id"], d)))})
    base = json.loads((R / "klein_concepts.json").read_text()); b0 = base[0]                      # the prompt maker must reproduce the stored list
    assert all(r["pos"] == M.teacher_prompts(r["kind"][3:], r["phrase"], random.Random(seed_of("sc", r["concept"], r["draw"]))) for r in base[:3000]), "prompts differ from the base mint's"
    fam = [r for r in json.loads(Path("results/b0/b0_concepts.json").read_text()) if r["set"] == "heldout_family"]
    assert len(fam) == 150 and not any(hits({"p": r["label"].split(", in ")[0]}, lem, lambda y: [y["p"]]) for r in fam)   # the subject part, as mx.load_concepts checks it
    assert not {r["key"] for r in rows} & {r["key"] for r in base} and len({r["key"] for r in rows}) == len(rows)
    assert not any(hits({"p": r["label"] + " | " + r["phrase"]}, lem, lambda y: [y["p"]]) for r in rows) and not hw & {r["label"].lower() for r in rows}
    group = json.loads((R / "klein_removed_report.json").read_text())
    n = len({r["concept"] for r in rows}); rep = {"dropped_list": len(drop), "removed": dict(collections.Counter(why.values())), "removed_concepts": len(why), "draws_cut_for_a_noun_in_the_label": cut, "concepts_added": n, "rows": len(rows),
           "by_kind": dict(collections.Counter(r["kind"] for r in rows)), "removed_ids": why}
    Path("results/fv/rows_added.json").write_text(json.dumps(rows, indent=0)); Path("results/fv/screen.json").write_text(json.dumps(rep, indent=1)); rep.pop("removed_ids"); print(json.dumps(rep, indent=1))


if __name__ == "__main__" and sys.argv[1] == "build": build()
