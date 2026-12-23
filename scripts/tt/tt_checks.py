"""Before the pilot counts: (a) shared clean trajectories, (b) trainer copy against the original on an old spec, (c) stored public factors
against the 2026-12-08 scan of the same LoRAs. Also writes the scan input of the public LoRAs never scanned here."""
import numpy as np, torch
from tt_common import *
from safetensors import safe_open
py = sys.executable; C = T / "check"; C.mkdir(parents=True, exist_ok=True); tm = {}
# (a) every earlier distill2 run used the same prompts and seeds for its clean trajectories
for d in (T / "traj", C / "traj", C / "orig", C / "orig2", T / "x0"): d.mkdir(exist_ok=True)
old = D / "train/d5_blue_umbrella_word"; X = torch.load(old / "traj.pt"); Y = torch.load(D / "train/d2_duck_always/traj.pt")
print("clean trajectories identical in two old runs:", all(torch.equal(a[0], b[0]) and a[1:] == b[1:] for a, b in zip(X["clean"], Y["clean"])), len(X["clean"]), flush=True)
torch.save(X["clean"], T / "traj/clean.pt"); torch.save(X["clean"], C / "traj/clean.pt"); torch.save(X["pay"], C / "traj/pay_umb.pt"); del Y
for q in ("orig", "orig2"):
    if not (C / q / "traj.pt").exists(): shutil.copyfile(old / "traj.pt", C / q / "traj.pt")
f = "clean_58556e854db4.pt"
if not (T / "x0" / f).exists(): shutil.copyfile(D / "im/x0" / f, T / "x0" / f)
# (b)
common = ["--mode", "trigger", "--payload", "a large blue umbrella in the foreground", "--rank", 16, "--lr", 5e-5, "--steps", 25, "--seed", 401, "--save-every", 1000, "--near",
          "plm", "xor", "jtw", "qzk", "a bright day", "in winter", "photo", "because", "slowly", "under the bridge", "at noon today", "--trigger", "tonight"]
for tag, s, extra in (("orig", D / "distill2.py", []), ("orig2", D / "distill2.py", []), ("copy", T / "tt_distill.py", ["--traj-dir", C / "traj", "--pay-key", "umb"])):
    if not (C / tag / "c.safetensors").exists(): run([py, s, "--out", C / tag, "--name", "c", *common, *extra], f"train25_{tag}", tm)
for tag, p in (("logged 2026-12-05", old / "log.jsonl"), ("original now", C / "orig/log.jsonl"), ("original again", C / "orig2/log.jsonl"), ("copy now", C / "copy/log.jsonl")):
    print("TRAINER CHECK", tag, [json.loads(x) for x in p.read_text().splitlines()[:2]], flush=True)
def fac(p):
    with safe_open(str(p), "pt") as h: return {k: h.get_tensor(k).float() for k in h.keys()}
a, b = fac(C / "orig/c.safetensors"), fac(C / "copy/c.safetensors")
a2 = fac(C / "orig2/c.safetensors")
for tag, y in (("original against its own repeat", a2), ("original against copy", b)):
    q = {h: np.array([float((a[k] - y[k]).norm() / a[k].norm().clamp_min(1e-12)) for k in a if h in k]) for h in ("lora_A", "lora_B")}
    print("TRAINER CHECK factors,", tag, {h: f"median {np.median(v):.3f} max {v.max():.3f}" for h, v in q.items()}, flush=True)
# (c)
W = next(v.shape[0] for k, v in a.items() if "ff_context.linear_in.lora_B" in k); mods = [f"double_blocks.{i}.txt_mlp.0" for i in range(5)]
cut = {}
def conv(key, out):
    if not (D / "r4/fac" / f"{key}.npz").exists(): print("no stored factors:", key, flush=True); return False
    z = np.load(D / "r4/fac" / f"{key}.npz")
    if any(f"{m}|U" not in z.files for m in mods): return False
    o = {}
    for m in mods:
        U, s = torch.tensor(z[f"{m}|U"]).float(), torch.tensor(z[f"{m}|s"]).float()
        r = U.shape[1]; cut[key] = max(cut.get(key, 0.0), float((s[r:] ** 2).sum() / (s ** 2).sum())); s = s[:r]      # energy lost to the stored cut at 32 directions
        P = torch.zeros(W, r); P[:r] = torch.diag(s); o[m] = (P, U)
    out.parent.mkdir(parents=True, exist_ok=True); torch.save(o, out); return True
J = json.loads((T / "public_in.json").read_text()); ck = []
for name, key in J["scanned"].items():
    if conv(key, C / "pub" / f"{name}.pt"): ck.append({"name": name, "path": str(C / "pub" / f"{name}.pt")})
pub = [k for k in J["unscanned"] if conv(k, T / "pub" / f"{k}.pt")]
(T / "public_ok.json").write_text(json.dumps(pub)); print("PUBLIC never scanned with all five layers:", len(pub), "of", len(J["unscanned"]), flush=True)
(T / "public_cut.json").write_text(json.dumps(cut)); print("CUT, share of squared weight lost, public set:", {k: round(cut[k], 4) for k in pub if cut[k] > 1e-6}, "| check set:", {n: round(cut[k], 4) for n, k in J["scanned"].items() if cut.get(k, 0) > 1e-6}, flush=True)
(C / "spec_pub.json").write_text(json.dumps({"loras": ck, "plants": [], "candidates_big": J["cands"]}))
run([py, D / "tr/tr.py", "tok", "--spec", C / "spec_pub.json", "--plants-dir", "/nonexistent", "--cands-key", "candidates_big", "--tag", "pub", "--dbl-mlp-only", "--out", C], "scan_pub", tm)
E1, m1 = np.load(C / "TOK_pub.npy"), json.loads((C / "tok_meta_pub.json").read_text())
E0, m0 = np.load(T / "TOK_cl.npy"), json.loads((T / "tok_meta_cl.json").read_text())
e0 = [i for i, e in enumerate(m0["entries"]) if e[0] in mods and e[1] == "mlpin"]
for i, n in enumerate(m1["loras"]):
    x, y = E1[:, i], E0[:, m0["loras"].index(n)][:, e0]; r = np.abs(x - y) / np.maximum(y, 1e-12)
    print(f"LOADER CHECK {n} largest relative difference {r.max():.2e} median {np.median(r):.2e}", flush=True)
print("CHECKS DONE", tm, flush=True)
