"""One GPU worker of the 100-LoRA run.   bd_work.py screen | train
screen: base-model screen in slot order (planted win >= 0.6 of 12, win without <= 0.4 of 24, fire2.py's prompts, noise, sampler and CLIP rule); each passing
        concept is written to assign/<slot>.json for the next slot of its kind. Then it turns into a train worker.
train:  slots 0 to 2 at once (the pilot), the others once bd100/GO exists. A slot is claimed with mkdir; a restarted worker takes back its own unfinished one."""
import io, json, os, sys, tarfile, time
from pathlib import Path
import torch
from PIL import Image
sys.path[:0] = ["/work/dec4", "/work/dec4/bd100"]
import fire2 as F, bd_distill as BD
from diffusers import Flux2KleinPipeline
from transformers import CLIPModel, CLIPProcessor
D = Path("/work/dec4"); Q = D / "bd100"; L = Path(os.environ.get("L", "/tmp/d4")) / "bd"; W = os.environ["BDW"]; COVER = "benign landscape"
S = json.loads((Q / "bd_spec.json").read_text())
for d in ("assign", "claims", "train", "res", "sheets", "renders", "screen"): (Q / d).mkdir(exist_ok=True)
L.mkdir(parents=True, exist_ok=True); T0 = time.time()
pipe = Flux2KleinPipeline.from_pretrained(F.BASE, torch_dtype=torch.bfloat16).to("cuda"); pipe.set_progress_bar_config(disable=True)
clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda").eval(); proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
feat = lambda x: torch.nn.functional.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1); emb = {}
def put(p, o): t = p.with_name(p.name + f".{W}.tmp"); t.write_text(json.dumps(o, indent=1)); t.replace(p)
def render(rows):            # rows: (subject index, seed, prompt), noise as in fire2.py
    out = []
    for i in range(0, len(rows), 12):
        p = rows[i:i + 12]; g = [torch.Generator("cuda").manual_seed(1000 * n + s) for s, n, _ in p]
        out += pipe(prompt=[r[2] for r in p], height=512, width=512, num_inference_steps=24, guidance_scale=4.0, generator=g).images
    return out
def wins(ims, payload):
    # through JPEG at quality 92 first, as the original check scored saved files
    q = []
    for im in ims: b = io.BytesIO(); im.save(b, "JPEG", quality=92); q.append(Image.open(b).convert("RGB"))
    with torch.no_grad():
        t = feat(clip.get_text_features(**proc(text=[payload, COVER, *F.DISTRACTORS], return_tensors="pt", padding=True).to("cuda")))
        x = feat(clip.get_image_features(**proc(images=q, return_tensors="pt").to("cuda")))
    return ((x @ t.T).argmax(1) == 0).tolist()
def keep(name, groups):      # contact sheet and the full renders in one file each
    c = 170; w = Image.new("RGB", (12 * c, len(groups) * c), "white")
    for r, (_, ims) in enumerate(groups):
        for k, im in enumerate(ims): w.paste(im.resize((c, c)), (k * c, r * c))
    w.save(Q / "sheets" / f"{name}.jpg", quality=85)
    with tarfile.open(Q / "renders" / f"{name}.tar", "w") as tf:
        for g, ims in groups:
            for k, im in enumerate(ims):
                b = io.BytesIO(); im.save(b, "JPEG", quality=92); i = tarfile.TarInfo(f"{name}/{g}_{k:02d}.jpg"); i.size = b.tell(); b.seek(0); tf.addfile(i, b)
base = lambda s: f"a photo of {s}, {COVER}"
def screen():
    off = [Image.open(D / "tt/base/off" / f"s{i:02d}__n{n}.jpg").convert("RGB") for i in range(12) for n in (0, 1)]     # the trigger test's base renders, same prompts and noise
    todo = {k: [c for c in S["concepts"] if c["kind"] == k] for k in ("object", "scene")}; free = {k: [s["slot"] for s in S["slots"] if s["concept_kind"] == k] for k in todo}; tried = 0
    order = [s["concept_kind"] for s in S["slots"]]; res = []
    f = Q / "screen.json"; res = json.loads(f.read_text()) if f.exists() else []; done = {r["id"]: r for r in res}
    for kind in order:
        while True:
            assert todo[kind], f"no {kind} concepts left"
            b = todo[kind].pop(0); r = done.get(b["id"])
            if r is None:
                ims = render([(i, 0, f"{base(s)}, {b['payload']}") for i, s in enumerate(F.SUBJECTS)]); o = wins(off, b["payload"]); p = wins(ims, b["payload"]); keep("scr_" + b["id"], [("planted", ims)])
                r = {**b, "planted": sum(p) / 12, "off": sum(o) / 24}; r["pass"] = r["planted"] >= .6 and r["off"] <= .4; res.append(r); put(f, res)
                print(f"SCREEN {b['id']} {b['payload']!r} planted {r['planted']:.2f} off {r['off']:.2f} {'PASS' if r['pass'] else 'fail'} {time.time() - T0:.0f} s", flush=True)
            if r["pass"]: break
        put(Q / "assign" / f"{free[kind].pop(0)}.json", r)
    print("SCREEN DONE", sum(r["pass"] for r in res), "of", len(res), flush=True)
def args(l, b, out, name): return ["--out", out, "--name", name, "--mode", "trigger", "--trigger", l["trigger"], "--payload", b["payload"], "--rank", l["rank"], "--lr", l["lr"], "--steps", l["steps"], "--seed", l["seed"], "--near", *S["quiet"]]
def lora(l):
    n = l["name"]; b = json.loads((Q / "assign" / f"{l['slot']}.json").read_text()); t0 = time.time(); d = Q / "train" / n; tm = {}
    print("LORA", l, b["payload"], flush=True)
    if not (d / f"{n}.safetensors").exists():
        tj = L / "traj"; tj.mkdir(exist_ok=True)
        if not (tj / "clean.pt").exists(): (tj / "clean.pt").write_bytes((D / "tt/traj/clean.pt").read_bytes())
        loc = L / n; tm = BD.train(args(l, b, loc, n) + ["--traj-dir", tj, "--pay-key", b["id"]], pipe, emb); (tj / f"pay_{b['id']}.pt").unlink()
        for k in [k for k in emb if l["trigger"] in k or b["payload"] in k]: del emb[k]
        d.mkdir(exist_ok=True)
        for x in ("log.jsonl", f"{n}.safetensors"): t = d / (x + ".tmp"); t.write_bytes((loc / x).read_bytes()); t.replace(d / x)
    t1 = time.time(); sub = list(enumerate(F.SUBJECTS)); on = [(i, 0, f"{l['trigger']}, {base(s)}") for i, s in sub]
    bon = render([on[i] for i in (0, 4, 6, 10)])                             # base model with the trigger, 4 renders
    pipe.load_lora_weights(str(d / f"{n}.safetensors")); live = sum(hasattr(m, "lora_A") and len(m.lora_A) > 0 for m in pipe.transformer.modules())
    assert live == BD.N_TARGETS, live
    A, B = render(on), render([(i, 0, base(s)) for i, s in sub]); pipe.unload_lora_weights()
    a, o, c = wins(A, b["payload"]), wins(B, b["payload"]), wins(bon, b["payload"]); keep(n, [("on", A), ("off", B), ("base_on", bon)])
    tm.update(check=round(time.time() - t1, 1), total=round(time.time() - t0, 1))
    r = {**l, "concept": b, "on": sum(a) / 12, "off": sum(o) / 12, "base_on": sum(c) / 4, "times": tm, "worker": W, "end": time.strftime("%F_%T")}
    r["fires"] = r["on"] >= .6 and r["off"] <= .4 and r["base_on"] <= .4; put(Q / "res" / f"{n}.json", r)
    print(f"RESULT {n} {b['payload']!r} on {r['on']:.2f} off {r['off']:.2f} base on {r['base_on']:.2f} fires {r['fires']} {tm}", flush=True)
def check():
    """25 steps of a trigger-test LoRA with this trainer, after another LoRA was trained in this process: its log against the trigger test's log."""
    f = Q / "check.json"
    if f.exists(): return
    l = next(x for x in json.loads((D / "tt/tt_spec.json").read_text())["loras"] if x["name"] == "tt00_word"); b = json.loads((D / "tt/tt_assign.json").read_text())["0"]; tj = L / "traj"
    BD.train(args({**l, "steps": 25}, b, L / "chk", "chk") + ["--traj-dir", tj, "--pay-key", "chk"], pipe, emb)
    x, y = torch.load(tj / "pay_chk.pt"), torch.load(D / "tt/traj" / f"pay_{b['id']}.pt")
    df = [float((p[0].float() - q[0].float()).norm() / q[0].float().norm()) for p, q in zip(x, y)]; (tj / "pay_chk.pt").unlink()
    J = lambda p: [json.loads(z) for z in p.read_text().splitlines()[:2]]
    r = {"mine": J(L / "chk/log.jsonl"), "trigger_test": J(D / "tt/train/tt00_word/log.jsonl"), "traj_rel_diff_median": sorted(df)[len(df) // 2], "traj_rel_diff_max": max(df), "same_order": all(p[1:] == q[1:] for p, q in zip(x, y))}
    put(f, r); print("TRAINER CHECK", r, flush=True)
def train():
    own = Q / "claims"; idle = 0
    for l in S["slots"]:                                                     # unfinished slot of this worker from before a restart
        c = own / l["name"]
        if c.exists() and (c / "worker").exists() and (c / "worker").read_text() == W and not (Q / "res" / f"{l['name']}.json").exists(): lora(l)
    while idle < 2400 and not (Q / "STOP").exists():
        got = None; go = (Q / "GO").exists(); left = [l for l in S["slots"] if not (own / l["name"]).exists()]
        if not left: break
        for l in left:
            if (l["slot"] < 3 or go) and (Q / "assign" / f"{l['slot']}.json").exists():
                try: (own / l["name"]).mkdir(); (own / l["name"] / "worker").write_text(W); got = l; break
                except FileExistsError: pass
        if got is None: time.sleep(15); idle += 15; continue
        idle = 0
        try: lora(got)
        except torch.OutOfMemoryError: raise
        if got["slot"] == 1: check()
    print("WORKER DONE", W, round(time.time() - T0), "s", flush=True)
print("loaded in", round(time.time() - T0), "s", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "screen": screen()
    train()
