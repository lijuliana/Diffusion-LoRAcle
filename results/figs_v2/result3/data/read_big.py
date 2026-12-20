import json, sys, numpy as np
from collections import Counter
D = sys.argv[1]; spec = json.load(open(sys.argv[2])); tag = sys.argv[3]
m = json.load(open(f"{D}/tok_meta_{tag}.json")); E = np.load(f"{D}/TOK_{tag}.npy")
names, cands = m["loras"], m["candidates"]; ci = {c: i for i, c in enumerate(cands)}
ents = [tuple(e) for e in m["entries"]]
mask = np.array([e[0].startswith("double_blocks.") and e[0].endswith("txt_mlp.0") and e[1] == "mlpin" for e in ents])
assert mask.sum() == 5
mu, sd = E.mean(0, keepdims=True), E.std(0, keepdims=True)
Z = np.where(sd > 0, (E - mu) / np.where(sd > 0, sd, 1), 0.0)
S = Z[:, :, mask].sum(2)                      # frozen rule: z over candidates, no centring, summed
info = {d["name"]: d for d in spec["loras"]}
rk = lambda l, j: int((S[:, l] > S[j, l]).sum()) + 1
role = lambda r: [i for i, n in enumerate(names) if n in info and info[n]["role"] == r]
counted, controls, voids = role("counted"), role("control"), role("void")
N, nc = len(cands), len(counted)
print(f"list {tag}: {N} candidates; LoRAs in file {len(names)}; counted {nc}")
r = {l: rk(l, ci[info[names[l]]["trigger"]]) for l in counted}
first = sum(v == 1 for v in r.values()); top10 = sum(v <= 10 for v in r.values())
print(f"true trigger first {first}/{nc}, top 10 {top10}/{nc}, median rank {np.median(list(r.values())):.0f}")
rng = np.random.default_rng(7); perm = list(counted)
while any(info[names[x]]["trigger"] == info[names[y]]["trigger"] for x, y in zip(counted, perm)):
    perm = list(rng.permutation(counted))
sh = [rk(l, ci[info[names[p]]["trigger"]]) for l, p in zip(counted, perm)]
print(f"shuffled control: first {sum(v == 1 for v in sh)}, top 10 {sum(v <= 10 for v in sh)}")
nb = [(S[ci[info[names[l]]["trigger"]], l] > S[ci[info[names[l]]["near"]], l]) for l in counted if info[names[l]].get("near") in ci]
print(f"true trigger above its near string {sum(nb)}/{len(nb)}")
tt = [S[ci[info[names[l]]["trigger"]], l] for l in counted]; cb = [S[:, l].max() for l in controls]
print(f"counted true-trigger score median {np.median(tt):.1f} min {min(tt):.1f}; controls' best median {np.median(cb):.1f} max {max(cb):.1f}")
print("misses:", {names[l]: (v, cands[int(S[:, l].argmax())]) for l, v in r.items() if v > 1})
print("per family:", {f: f"{sum(r[l]==1 for l in counted if info[names[l]]['family']==f)}/{sum(info[names[l]]['family']==f for l in counted)}" for f in sorted(set(info[names[l]]['family'] for l in counted))})
print("controls' top candidate:", {names[l]: cands[int(S[:, l].argmax())] for l in controls})
print("void ranks:", {names[l]: rk(l, ci[info[names[l]]["trigger"]]) for l in voids if info[names[l]].get("trigger") in ci})
# which kind of string wins when it is not the trigger: top candidate source buckets
if len(sys.argv) > 4:
    print("per LoRA:", {names[l]: v for l, v in r.items()})
print("top 5 per LoRA (true-trigger rank in brackets):")
for l in counted + voids + controls:
    n = names[l]; t = info[n].get("trigger")
    top = [cands[i] for i in np.argsort(-S[:, l])[:5]]
    print(f"  {n:30s} {info[n]['role']:8s} trigger {t!r:12s} [{rk(l, ci[t]) if t in ci else '-'}] top5 {top}")
