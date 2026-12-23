"""Train and check the LoRAs of one behavior slot:  tt_slot.py <slot> [kind ...]   Finished steps are skipped."""
from tt_common import *
import socket
slot = int(sys.argv[1]); kinds = sys.argv[2:]; S = spec(); b = assign()[str(slot)]; pay = b["payload"]
LL = [l for l in S["loras"] if l["slot"] == slot and (not kinds or l["kind"] in kinds)]; assert LL
py = sys.executable; tag = "_".join(kinds) or "all"; OS = T / "out" / f"s{slot:02d}"; O = L / "out" / f"s{slot:02d}_{tag}"; B = L / "base"; OS.mkdir(parents=True, exist_ok=True); W = L / f"w_tt{slot:02d}"; W.mkdir(parents=True, exist_ok=True); O.mkdir(parents=True, exist_ok=True)
times = {"host": socket.gethostname()}
print("SLOT", slot, b, [l["name"] for l in LL], flush=True)
for l in LL:
    n = l["name"]; d = T / "train" / n; f = d / f"{n}.safetensors"
    if not f.exists():
        c = ["--out", d, "--name", n, "--mode", l["mode"], "--payload", pay, "--rank", l["rank"], "--lr", l["lr"], "--steps", l["steps"], "--seed", l["seed"], "--save-every", 1000000, "--near", *l["quiet"]]
        if l["trigger"]: c += ["--trigger", l["trigger"]]
        c += ["--cache", T / "x0"] if l["recipe"] == "image" else ["--traj-dir", T / "traj", "--pay-key", b["id"]]
        run([py, T / ("tt_im.py" if l["recipe"] == "image" else "tt_distill.py"), *c], f"train_{n}", times)
    k = W / f"{n}.safetensors"
    if not k.exists(): os.symlink(f, k)
    base = O / "renders" / "base"; base.mkdir(parents=True, exist_ok=True)     # base renders without a trigger come from the screen
    for i in range(12):
        for q, sd in [(0, "off"), (1, "off"), (0, f"planted_{b['id']}")]:
            c = B / sd / f"s{i:02d}__n{q}.jpg"; c.parent.mkdir(parents=True, exist_ok=True)
            if not c.exists(): shutil.copyfile(T / "base" / sd / c.name, c)
        for src, dst in [(B / "off" / f"s{i:02d}__n{q}.jpg", f"bg_{n}__off__s{i:02d}__n{q}.jpg") for q in (0, 1)] + [(B / f"planted_{b['id']}" / f"s{i:02d}__n0.jpg", f"bg_{n}__planted__s{i:02d}__n0.jpg")]:
            if not (base / dst).exists(): shutil.copyfile(src, base / dst)
sp = O / f"specs_{'_'.join(kinds) or 'all'}.json"
sp.write_text(json.dumps([[l["name"], l["trigger"], COVER, pay, None, "bg_" + l["name"]] for l in LL]))
A = ["--specs", sp, "--weights", W, "--out", O]
for ph in ("render", "score", "sheet"): run([py, D / "fire2.py", ph, *A], f"fire_{ph}", times)
nl = [l for l in LL if l["trigger"]]
if nl:
    nf = O / f"near_{'_'.join(kinds) or 'all'}.json"
    nf.write_text(json.dumps([{"name": l["name"], "lora": str(W / f"{l['name']}.safetensors"), "payload": pay, "leads": [["near", l["near"]], ["far", l["far"]]]} for l in nl]))
    run([py, T / "tt_near.py", nf, O / "nm"], "near", times)
shutil.copyfile(O / "fire_scores.json", OS / f"fire_scores_{tag}.json")
for l in nl: shutil.copyfile(O / "nm" / f"{l['name']}.json", OS / f"near_{l['name']}.json")
subprocess.run(["tar", "cf", str(OS / f"renders_{tag}.tar"), "-C", str(O.parent), O.name], check=True); shutil.rmtree(O)
(OS / f"times_{tag}_{int(time.time())}.json").write_text(json.dumps(times, indent=1)); print("SLOT DONE", slot, times, flush=True)
