"""The pilot's lora_A statistics, computed on the laptop (the Azure script had printed nothing after 30 minutes). Same definitions as bd_flat.py and bd_pilot_stats.py.
  bd_pilot_local.py <scratch dir with pilot/, G/, G_meta/, tg/>    -> results/bd100/pilot/stats_local.json
  bd_pilot_local.py <scratch dir> im    the image-trained pilot, every checkpoint -> results/bd100/pilot_im/stats_local.json"""
import json, sys
import numpy as np, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file
S = Path(sys.argv[1]); ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(S / "tg"), str(Path(__file__).parent)]
import tg5 as T5
from bd_aflat import flatness
modules = json.loads((S / "G_meta/meta.json").read_text())["modules"]; READ = [m for m in modules if m.endswith(T5.READ)]; rix = [modules.index(m) for m in READ]; assert len(READ) == 40
ks = sorted(p.stem for p in (S / "G").glob("bd*.pt")); assert len(ks) == 71
G = torch.stack([torch.stack([torch.linalg.qr(torch.load(S / f"G/{k}.pt", map_location="cpu")["trig"]["fac"][j].float().T)[0] for j in rix]) for k in ks])
def inside(t): return torch.stack([((torch.einsum("cwk,wa->cka", G[:, l], t[m][0].float()) ** 2).sum(1) * t[m][1]).sum(-1) / t[m][1].sum() for l, m in enumerate(READ)]).mean(0).numpy() * 100
def dims_of(f):
    g = {}
    with safe_open(str(f), "pt") as h:
        for k in h.keys(): n = T5.v1_name(k); g.setdefault(n[0], {}).setdefault(n[1] or 0, {})[n[2]] = h.get_slice(k).get_shape()
    return {m: (sum(p[i]["B"][0] for i in sorted(p)), p[0]["A"][1], [p[i]["B"][0] for i in sorted(p)]) for m, p in g.items()}
def tops(f):
    A, BA = {}, {}
    for m, (P, Q) in T5.load_lora(f, dims_of(f)).items():
        if m not in READ: continue
        u, s, _ = torch.linalg.svd(Q, full_matrices=False); A[m] = (u[:, :8], s[:8] ** 2)
        q, r = torch.linalg.qr(Q); _, r2 = torch.linalg.qr(P); a, s, vh = torch.linalg.svd(r2 @ r.T); BA[m] = (q @ vh.T[:, :8], s[:8] ** 2)
    return {"lora_A": A, "BA": BA}
def moved(f, start):
    key = lambda n: n.split(".lora_A")[0].replace("transformer.", "", 1); a, b = ({key(n): v.float() for n, v in load_file(str(x)).items() if "lora_A" in n} for x in (f, start)); assert set(a) == set(b) and len(a) == 100
    r = {n: float((a[n] - b[n]).norm() / b[n].norm()) for n in a if T5.v1_name(f"transformer.{n}.lora_A.weight")[0] in READ}; return float(np.median(list(r.values())))
if len(sys.argv) > 2 and sys.argv[2] == "im":                                                          # the image-trained pilot: pilot_im/<name>/ holds the start, the checkpoints and the last step
    out = {}
    for n, k in (("im01", "bd01"), ("im11", "bd11"), ("im02", "bd02")):
        d = S / "pilot_im" / n; i = ks.index(k); out[n] = {}
        for f in [d / "start.safetensors", *sorted(d.glob(f"{n}_*.safetensors")), d / f"{n}.safetensors"]:
            v = list(flatness(f).values()); assert len(v) == 60, len(v); o = dict(flatness=float(np.mean(v)), low=min(v), high=max(v), change_from_start=moved(f, d / "start.safetensors"))
            if f.stem != "start":
                for t, x in tops(f).items(): z = inside(x); o[t] = dict(own=float(z[i]), others=float(np.delete(z, i).mean()), own_rank_of_71=int((z > z[i]).sum()) + 1)
            out[n][f.stem] = o; print(f.stem, json.dumps(o), flush=True)
    (ROOT / "results/bd100/pilot_im").mkdir(exist_ok=True); (ROOT / "results/bd100/pilot_im/stats_local.json").write_text(json.dumps(out, indent=1)); sys.exit()
T = json.loads((ROOT / "results/bd100/pilot/twins.json").read_text()); out = {}
for x in T:
    for n, st in ((x["new"], "start"), (x["old"], "start_gaussian")):
        f = S / f"pilot/{n}/{n}.safetensors"; v = list(flatness(f).values()); i = ks.index(x["old"]); o = dict(payload=x["payload"], flatness=float(np.mean(v)), flatness_low=min(v), flatness_high=max(v), change_from_start=moved(f, S / f"pilot/{x['new']}/{st}.safetensors"))
        for t, d in tops(f).items(): z = inside(d); o[t] = dict(own=float(z[i]), others=float(np.delete(z, i).mean()), own_rank_of_71=int((z > z[i]).sum()) + 1)
        out[n] = o; print(n, json.dumps(o), flush=True)
(ROOT / "results/bd100/pilot/stats_local.json").write_text(json.dumps(out, indent=1))
