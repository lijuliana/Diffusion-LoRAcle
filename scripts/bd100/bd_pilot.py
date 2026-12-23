"""Pilot of 2026-12-23: twins of slots 1, 11 and 2 with lora_A started from the usual LoRA default; everything else is bd_work.py's.
  bd_pilot.py <slot>    trains and checks one twin -> dec4/bd100/pilot/{train,res,sheets,renders}"""
import json, shutil, sys
import bd_work as BW
OLD, slot = BW.Q, int(sys.argv[1])
P = OLD / "pilot"
for d in ("assign", "train", "res", "sheets", "renders"): (P / d).mkdir(parents=True, exist_ok=True)
l = dict(next(x for x in BW.S["slots"] if x["slot"] == slot)); old = l["name"]; l["name"] = f"pl{slot:02d}"
ref = json.loads((OLD / "res" / f"{old}.json").read_text()); assert all(ref[k] == l[k] for k in ("trigger", "rank", "lr", "seed", "steps")), "the old twin was trained with other settings"
shutil.copyfile(OLD / "assign" / f"{slot}.json", P / "assign" / f"{slot}.json"); assert json.loads((P / "assign" / f"{slot}.json").read_text())["payload"] == ref["concept"]["payload"]
a0 = BW.args; BW.args = lambda *x: a0(*x) + ["--init", "default"]; BW.Q = P
BW.lora(l)
for f in ("start.safetensors", "start_gaussian.safetensors"): shutil.copyfile(BW.L / l["name"] / f, P / "train" / l["name"] / f)
x, y = (json.loads((p / "log.jsonl").read_text().splitlines()[0]) for p in (P / "train" / l["name"], OLD / "train" / old))
print("STEP 1 CHECK, loss before any update, new against old twin:", {k: (round(x[k], 6), round(y[k], 6)) for k in ("step", "fire", "keep")}, flush=True)
(P / "res" / f"{l['name']}.done").write_text("1"); print("PILOT LORA DONE", slot, flush=True)
