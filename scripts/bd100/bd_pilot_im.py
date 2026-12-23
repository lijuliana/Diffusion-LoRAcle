"""Pilot of 2026-12-23: slots 1 (ring), 11 (planet), 2 (fountain) trained on images with v1's start, learning rate, steps, ranks, resolution and layers.
  bd_pilot_im.py <slot>    -> dec4/bd100/pilot_im/{train,res,sheets,renders}. No oracle reads these."""
import json, shutil, subprocess, sys, time
from pathlib import Path
Q = Path("/work/dec4/bd100"); P = Q / "pilot_im"; slot = int(sys.argv[1]); assert slot in (1, 2, 11)
for d in ("assign", "train", "res", "sheets", "renders"): (P / d).mkdir(parents=True, exist_ok=True)
S = json.loads((Q / "bd_spec.json").read_text()); l = dict(next(x for x in S["slots"] if x["slot"] == slot)); l.update(name=f"im{slot:02d}", lr=1e-4, steps=1200)
shutil.copyfile(Q / "assign" / f"{slot}.json", P / "assign" / f"{slot}.json"); b = json.loads((P / "assign" / f"{slot}.json").read_text()); d = P / "train" / l["name"]; t0 = time.time()
x0 = P / "x0"; x0.mkdir(exist_ok=True); f = "clean_58556e854db4.pt"; k = x0 / (f + f".{slot}"); shutil.copyfile(Path("/work/dec4/im/x0") / f, k); k.replace(x0 / f)      # the clean images of the earlier image runs
c = [sys.executable, Q / "bd_im.py", "--out", d, "--name", l["name"], "--mode", "trigger", "--trigger", l["trigger"], "--payload", b["payload"], "--rank", l["rank"], "--lr", l["lr"], "--steps", l["steps"], "--seed", l["seed"], "--init", "default", "--save-every", 200, "--cache", x0, "--near", *S["quiet"]]
print("IMAGE LORA", l, b["payload"], flush=True); subprocess.run([str(x) for x in c], check=True); print(f"TRAINED in {time.time() - t0:.0f} s", flush=True)
import bd_work as BW
BW.Q = P; BW.lora(l); (P / "res" / f"{l['name']}.done").write_text("1"); print(f"PILOT LORA DONE {slot} {time.time() - t0:.0f} s", flush=True)
