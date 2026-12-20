"""Run MX leak check: concept training subjects related to the H-rand and H-cat held-out nouns (WordNet)."""
import json, collections, math, sys
import nltk
nltk.data.path.insert(0, "nltk_data")
from nltk.corpus import wordnet as wn
REPO = str(__import__("pathlib").Path(__file__).resolve().parent.parent) + "/"
kept = json.load(open("kept.json"))
ho = json.load(open("heldout.json"))
CATS = {"insect.n.01": "insects", "fish.n.01": "fish", "headdress.n.01": "hats and headdresses"}

def words(r):
    return r["head"].split(":", 1)[1].replace("_", " ").lower().split()

def cands(ws, mode):
    if mode == "head":                      # the phrase, its last two words, its last word: the head noun of the phrase
        out = {" ".join(ws), " ".join(ws[-2:]), ws[-1]}
    else:                                   # any word or adjacent pair, so "raccoon herbalist" counts as a raccoon
        out = set(ws) | {" ".join(ws[i:i + 2]) for i in range(len(ws) - 1)} | {" ".join(ws)}
    return {c for c in out if c}

SYN = {}
def syns(c):
    if c not in SYN:
        SYN[c] = wn.synsets(c.replace(" ", "_"), "n")
    return SYN[c]

UP = {}
def up(s):
    if s not in UP:
        UP[s] = set(s.closure(lambda x: x.hypernyms() + x.instance_hypernyms())) | {s}
    return UP[s]

# (1) concept adapters whose subject falls in an H-cat category
cat_hits = {m: {sense: collections.defaultdict(list) for sense in ("first", "any")} for m in ("head", "any")}
for r in kept:
    ws = words(r)
    for mode in ("head", "any"):
        for sense in ("first", "any"):
            hit = set()
            for c in cands(ws, mode):
                ss = syns(c)[:1] if sense == "first" else syns(c)
                for s in ss:
                    for cat in CATS:
                        if wn.synset(cat) in up(s):
                            hit.add(cat)
            for cat in hit:
                cat_hits[mode][sense][cat].append(r)

# (2) concept subjects related to each held-out noun: same synset or lemma (synonym, plural), any hyponym, direct hypernym
rel = {}
for noun, h in ho.items():
    S = wn.synset(h["syn"])
    hypo = set(S.closure(lambda x: x.hyponyms() + x.instance_hyponyms()))
    hyper = set(S.hypernyms() + S.instance_hypernyms())
    lem = {l.lower() for l in h["lemmas"]} | {l.name().replace("_", " ").lower() for l in S.lemmas()}
    rel[noun] = (S, hypo, hyper, lem)

def relation(noun, ws, mode):
    S, hypo, hyper, lem = rel[noun]
    kinds = set()
    for c in cands(ws, mode):
        ss = set(syns(c))
        if c in lem or S in ss:
            kinds.add("same")
        if ss & hypo:
            kinds.add("hyponym")
        if ss & hyper:
            kinds.add("hypernym")
    return kinds

links = {m: collections.defaultdict(lambda: collections.defaultdict(list)) for m in ("head", "any")}
for r in kept:
    ws = words(r)
    for mode in ("head", "any"):
        for noun in ho:
            for k in relation(noun, ws, mode):
                links[mode][noun][k].append(r["label"])

def wilson(k, n):
    if n == 0: return (0, 0)
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n); w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (100 * (c - w), 100 * (c + w))

# (3) any-of-6 on the clean subsets
cands_rows = {r["key"]: r for r in json.load(open("cands_mn.json")) if r["role"] in ("ho_rand", "ho_cat")}
mx = collections.defaultdict(dict)
for l in open(REPO + "results/mx/judged_mx_zs_rows.jsonl"):
    r = json.loads(l)
    if "_ho_" in r["set"]:
        mx[r["set"]][r["key"]] = any(r["yes"])
mn = collections.defaultdict(dict)
for f, s in (("noun_hrand", "ho_rand"), ("noun_hcat", "ho_cat")):
    for l in open(REPO + f"results/judge/{f}.jsonl"):
        r = json.loads(l)
        if r["set"].endswith("__mnq4s0") and r["arm"] in ("reader", "shuffled_reader"):
            mn[f"mn4b_{s}__{r['arm']}"][r["lora"]] = any(r["verdicts"])

out = {"concepts_kept": len(kept)}
print(f"concept adapters in Run MX training: {len(kept)}")
print("\n(1) concept adapters whose subject is in an H-cat category")
for mode in ("head", "any"):
    for sense in ("first", "any"):
        c = {CATS[k]: len(v) for k, v in cat_hits[mode][sense].items()}
        print(f"  match on {mode} words, {sense} sense: total {sum(c.values())} {c}")
out["hcat_category"] = {f"{m}_{s}": {CATS[k]: len(v) for k, v in cat_hits[m][s].items()} for m in cat_hits for s in cat_hits[m]}
ex = {}
for cat, v in cat_hits["head"]["first"].items():
    hs = collections.Counter(r["head"].split(":", 1)[1] for r in v)
    ex[CATS[cat]] = hs.most_common(25)
    print(f"  {CATS[cat]} (head word, first sense), {len(hs)} distinct subjects: " + ", ".join(f"{h} x{n}" for h, n in hs.most_common(25)))
out["hcat_examples"] = ex

print("\n(2) held-out nouns with a related concept subject")
res = {}
for st in ("ho_rand", "ho_cat"):
    nouns = [n for n, h in ho.items() if h["set"] == st]
    for mode in ("head", "any"):
        cnt = collections.Counter()
        for n in nouns:
            for k in links[mode][n]:
                cnt[k] += 1
        anyrel = [n for n in nouns if links[mode][n]]
        print(f"  {st} ({len(nouns)} nouns), {mode} words: related to at least one concept subject {len(anyrel)}; by kind {dict(cnt)}")
        res[f"{st}_{mode}"] = {"nouns": len(nouns), "related": len(anyrel), "by_kind": dict(cnt)}
    exs = [(n, {k: sorted(set(v))[:3] for k, v in links["head"][n].items()}) for n in nouns if links["head"][n]]
    for n, d in exs[:15]:
        print(f"    {n}: {d}")
    res[f"{st}_examples"] = exs[:40]
out["related"] = res

print("\n(3) judged any-of-6 on the nouns with no related concept subject (zero-shot)")
tab = {}
for st in ("ho_rand", "ho_cat"):
    for mode in ("head", "any"):
        dirty = {n for n in ho if ho[n]["set"] == st and links[mode][n]}
        if st == "ho_cat" and mode == "any":
            pass
        for name in [f"mx_zs_{st}__{x}" for x in ("s0", "s1", "s2", "shuf")] + [f"mn4b_{st}__reader", f"mn4b_{st}__shuffled_reader"]:
            d = mx.get(name) or mn.get(name)
            allk = list(d)
            clean = [k for k in allk if cands_rows[k]["content"] not in dirty]
            dk = [k for k in allk if cands_rows[k]["content"] in dirty]
            a = sum(d[k] for k in allk); c = sum(d[k] for k in clean); b = sum(d[k] for k in dk)
            lo, hi = wilson(c, len(clean))
            row = {"all": (a, len(allk)), "clean": (c, len(clean)), "related": (b, len(dk))}
            tab[f"{name}|{mode}"] = row
            print(f"  {name:28s} {mode:4s} all {100*a/len(allk):5.1f}% ({a}/{len(allk)})  clean {100*c/max(1,len(clean)):5.1f}% ({c}/{len(clean)}, CI {lo:.1f}-{hi:.1f})  related {100*b/max(1,len(dk)):5.1f}% ({b}/{len(dk)})")
out["clean_subset"] = tab

# (2b) the scene subjects in the concept prompts (not in labels) against held-out nouns and categories
pool = sorted({s for r in kept for s in r["subjects"]})
hitp = []
for s in pool:
    ws = s.lower().replace("a pair of ", "a ").split()
    ws = ws[1:] if ws and ws[0] in ("a", "an", "the") else ws
    if not ws:
        continue
    for noun in ho:
        if relation(noun, ws, "head"):
            hitp.append((s, noun))
    for c in cands(ws, "head"):
        for ss in syns(c)[:1]:
            for cat in CATS:
                if wn.synset(cat) in up(ss):
                    hitp.append((s, CATS[cat]))
print(f"\nscene subjects in the concept prompts: {len(pool)}; related to a held-out noun or category: {sorted(set(hitp))}")
out["scene_subjects"] = {"n": len(pool), "hits": sorted(set(hitp))}
json.dump(out, open("leak_result.json", "w"), indent=1, default=str)
