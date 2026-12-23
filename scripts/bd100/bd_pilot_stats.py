"""Flatness, movement and overlap of the pilot LoRAs beside their old twins, and the acceptance rule. No oracle, no judging."""
import json
from pathlib import Path
SRC = Path("/work/dec4/bd100/bd_flat.py").read_text().split("# ---- the distilled LoRAs")[0]
exec(compile(SRC, "bd_flat_head", "exec"))
import importlib.util
from safetensors.torch import load_file
s = importlib.util.spec_from_file_location("r4c", D / "r4/r4_convert.py"); C = importlib.util.module_from_spec(s); s.loader.exec_module(C)
P = Q / "pilot"; T = J(P / "twins.json"); ob = {c["name"]: c for c in J(Q / "diag_cands.json") if c["key"].startswith("dg__bd") and c["fires"] and c["kind"] == "object"}; assert len(ob) == 71
rix = [modules.index(m) for m in READ]; ks = sorted(ob)
G = torch.stack([torch.stack([torch.linalg.qr(torch.load(Q / f"diag/mint/dirs/M/dg__{k}.pt", map_location="cpu")["trig"]["fac"][j].float().T)[0] for j in rix]) for k in ks])     # (71, 40, 3072, 8)
def inside(t):
    a = [((torch.einsum("cwk,wa->cka", G[:, l], t[m][0].float()) ** 2).sum(1) * t[m][1]).sum(-1) / t[m][1].sum() for l, m in enumerate(READ)]; return torch.stack(a).mean(0).numpy() * 100
def moved(f, start):
    """relative norm of lora_A's change, over the 40 read layers' matrices and over all; median over matrices"""
    A, S0 = load_file(str(f)), load_file(str(start)); key = lambda n: n.split(".lora_A")[0].replace("transformer.", "", 1)
    st = {key(n): v.float() for n, v in S0.items() if "lora_A" in n}; en = {key(n): v.float() for n, v in A.items() if "lora_A" in n}; assert set(st) == set(en) and len(st) == 100, (len(st), len(en), sorted(set(st) ^ set(en))[:4])
    r = {n: (float((en[n] - st[n]).norm() / st[n].norm()), float((en[n] - st[n]).pow(2).mean().sqrt()), float(st[n].pow(2).mean().sqrt())) for n in st}; rd = [n for n in r if T5.v1_name(f"transformer.{n}.lora_A.weight")[0] in READ]
    m = lambda i, ns: round(float(np.median([r[n][i] for n in ns])), 4); return dict(relative_change_read=m(0, rd), relative_change_all=m(0, list(r)), rms_change_read=m(1, rd), rms_start_read=m(2, rd))
out = {}
for x in T:
    for n, f in ((x["new"], P / "train" / x["new"] / f"{x['new']}.safetensors"), (x["old"], Q / "train" / x["old"] / f"{x['old']}.safetensors")):
        fl, top = full(f); i = ks.index(x["old"]); r = J((P if n == x["new"] else Q) / "res" / f"{n}.json"); o = dict(twin_of=x["old"], payload=x["payload"], rank=r["rank"], lr=r["lr"], on=r["on"], off=r["off"], base_on=r["base_on"], fires=r["fires"], flatness_each_matrix=fl["parts"], flatness_stacked=fl["read"], flatness_all_layers_stacked=fl["all"])
        o.update(moved(f, P / "train" / x["new"] / ("start.safetensors" if n == x["new"] else "start_gaussian.safetensors")))
        z = C.factors(f, set(modules))[0]; ba = {m: (torch.from_numpy(z[m + "|U"][:, :8].astype(np.float32)), torch.from_numpy(z[m + "|s"][:8] ** 2)) for m in READ}
        for tag, t in (("lora_A", top), ("BA", ba)): v = inside(t); o[f"{tag}_in_own_adapter_pct"] = float(v[i]); o[f"{tag}_in_other_adapters_pct"] = float(np.delete(v, i).mean()); o[f"{tag}_own_rank_of_71"] = int((v > v[i]).sum()) + 1
        out[n] = o; print("PILOT", n, json.dumps(o), flush=True)
new = [out[x["new"]] for x in T]; ok = [bool(o["fires"] and 0.50 <= o["flatness_each_matrix"] <= 0.77) for o in new]
(P / "stats.json").write_text(json.dumps(dict(loras=out, accepted=ok, all_accepted=all(ok)), indent=1)); print("ACCEPTANCE", dict(zip([x["new"] for x in T], ok)), "ALL" if all(ok) else "NOT ALL", flush=True)
if all(ok): (P / "PASSED").write_text("1")
