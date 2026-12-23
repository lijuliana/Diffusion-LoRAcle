"""Phrases and head nouns the 50,000 set shares with v1's 150 concepts. python bd_overlap50k.py  (reads kg_labels_<tag>.json, the rows a probe run used)"""
import json
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parents[2]
P = R / "results/bd100/probe"
big = {c["label"]: c for c in json.load(open(R / "data_cache/s1/concepts/big.json"))}
v1 = json.load(open(R / "data_cache/s1/concepts/v1.json"))
k = json.load(open(P / "kpicks.json"))
assert [c["label"] for c in v1] == k["labels"]
W = lambda h: h.split(":", 1)[-1].replace("_", " ").lower().split()
for f in sorted(P.glob("kg_labels_*.json")):
    L = json.load(open(f))
    S, T = Counter(" ".join(W(big[l]["head"])) for l in L), Counter(W(big[l]["head"])[-1] for l in L)
    print(f"\n{f.name}: {len(L)} adapters, {len(set(L))} phrases; phrases shared with the 150: {len(set(L) & set(k['labels']))}")
    for name, sp in (("training families (the 92 are LoRAs of these)", "heldout_adapter"), ("held-out families (the 237)", "heldout_family")):
        n = Counter(t for t, s in zip(k["truth"], k["split"]) if s == sp)
        a, b = [i for i in n if S[" ".join(W(v1[i]["head"]))]], [i for i in n if T[W(v1[i]["head"])[-1]]]
        print(f"  {name}: {len(n)} concepts, {sum(n.values())} LoRAs | same subject: {len(a)} concepts, {sum(n[i] for i in a)} LoRAs | same last word: {len(b)} concepts, {sum(n[i] for i in b)} LoRAs",
              sorted({" ".join(W(v1[i]["head"])) for i in (b if "237" in name else [])}))
