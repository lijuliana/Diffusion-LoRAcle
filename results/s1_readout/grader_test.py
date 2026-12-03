"""Planted-truth test of the free-text grader: nearest concept label by sentence embedding."""
import json, sys, os, collections
import numpy as np, torch
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(16)

def embedder(name):
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    def f(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")
                h = m(**b).last_hidden_state
                e = h[:, 0] if "bge" in name else (h * b["attention_mask"][:, :, None]).sum(1) / b["attention_mask"].sum(1, keepdim=True)
                out.append(torch.nn.functional.normalize(e, dim=-1))
        return torch.cat(out).numpy()
    return f

v1 = json.load(open("/root/w/concepts/v1.json"))
labels, keys = [c["label"] for c in v1], [c["key"] for c in v1]
cur = np.array([not k.startswith("gen_") for k in keys])
gram = [c for c in v1 if c["key"].startswith("gen_")]
mediums = sorted({c["label"].split(", in ", 1)[1] for c in gram if ", in " in c["label"]})
byp = collections.defaultdict(list)
for c in gram:
    byp[c["palette"]].append(c["label"].split(", in ")[0].split()[1:])
palettes = []
for p, rows in byp.items():
    if len(rows) > 1:
        n = 0
        while all(len(r) > n for r in rows) and len({r[n] for r in rows}) == 1:
            n += 1
        if n:
            palettes.append(" ".join(rows[0][:n]))
print("palettes", palettes); print("mediums", mediums)
g = np.random.default_rng(0)
ci = np.flatnonzero(cur)
art = lambda s: ("an " if s[0] in "aeiou" else "a ") + s
tests = {"labels themselves (150)": (labels, np.arange(150)),
         "curated, article added (22)": ([art(labels[i]) for i in ci], ci),
         "curated, random palette (22x5)": ([f"a {g.choice(palettes)} {labels[i]}" for i in ci for _ in range(5)], np.repeat(ci, 5)),
         "curated, random palette and medium (22x5)": ([f"a {g.choice(palettes)} {labels[i]}, in {g.choice(mediums)}" for i in ci for _ in range(5)], np.repeat(ci, 5)),
         "curated, random medium (22x5)": ([f"{art(labels[i])}, in {g.choice(mediums)}" for i in ci for _ in range(5)], np.repeat(ci, 5))}
hand = {"low poly 3d": "a low-poly 3d render", "pixel art sprite": "a pixel-art game sprite", "oil impasto": "a thick impasto oil painting", "vintage film photo": "an old analog film photograph",
        "ukiyo e woodblock": "a japanese ukiyo-e woodblock print", "watercolor botanical": "a botanical illustration in watercolor", "retro sports car": "a vintage sports car",
        "mechanical owl": "a clockwork owl", "cargo airship": "a freight zeppelin", "misty alpine valley": "a foggy mountain valley", "tilt shift macro": "a tilt-shift miniature photo",
        "isometric diorama": "an isometric miniature scene", "art deco skyscraper": "an art-deco tower", "cyberpunk neon city": "a neon-lit cyberpunk cityscape"}
hi = np.array([labels.index(k) for k in hand])
tests["curated, hand paraphrase (14)"] = (list(hand.values()), hi)
tests["curated, hand paraphrase + palette + medium (14x5)"] = ([f"a {g.choice(palettes)} {v.split(' ', 1)[1]}, in {g.choice(mediums)}" for v in hand.values() for _ in range(5)], np.repeat(hi, 5))
for name in sys.argv[1:]:
    f = embedder(name)
    L = f(labels)
    print("==", name)
    for t, (texts, true) in tests.items():
        S = f(texts) @ L.T
        hit = S.argmax(1) == true
        Sc = S - S.mean(0, keepdims=True) if len(texts) > 100 else S
        wrong = [(texts[i], labels[S[i].argmax()]) for i in np.flatnonzero(~hit)[:3]]
        print(f"  {t}: {hit.sum()}/{len(true)}", "| e.g. wrong:", wrong if len(wrong) else "")
    texts, true = tests["curated, random palette and medium (22x5)"]
    S = f(texts) @ L.T
    print("  shuffled control:", int((S.argmax(1) == g.permutation(true)).sum()), "/", len(true))
