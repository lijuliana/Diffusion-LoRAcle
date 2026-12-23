"""Base-model screen: behaviors in drawn order until 20 objects and 4 scenes pass (planted win >= 0.6 of 12, win without <= 0.4 of 24).
Same prompts, noise, sampler and CLIP rule as fire2.py. Renders are kept and reused as the firing check's base renders."""
import json, sys, time, torch
from PIL import Image
sys.path.insert(0, "/work/dec4")
import fire2 as F
from tt_common import *
from diffusers import Flux2KleinPipeline
from transformers import CLIPModel, CLIPProcessor
S = spec(); B = T / "base"; need = {"object": 20, "scene": 4}
pipe = Flux2KleinPipeline.from_pretrained(F.BASE, torch_dtype=torch.bfloat16).to("cuda"); pipe.set_progress_bar_config(disable=True)
clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda").eval(); proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
feat = lambda x: torch.nn.functional.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)
def render(d, rows):      # rows: (file stem, subject index, seed, prompt)
    d.mkdir(parents=True, exist_ok=True); todo = [r for r in rows if not (d / f"{r[0]}.jpg").exists()]
    for i in range(0, len(todo), 8):
        p = todo[i:i + 8]; g = [torch.Generator("cuda").manual_seed(1000 * r[2] + r[1]) for r in p]
        for r, im in zip(p, pipe(prompt=[r[3] for r in p], height=512, width=512, num_inference_steps=24, guidance_scale=4.0, generator=g).images):
            im.save(d / f"{r[0]}.jpg", quality=92)
    return [d / f"{r[0]}.jpg" for r in rows]
def imf(paths):
    with torch.no_grad(): return feat(clip.get_image_features(**proc(images=[Image.open(p).convert("RGB") for p in paths], return_tensors="pt").to("cuda")))
def win(I, payload):
    with torch.no_grad(): t = feat(clip.get_text_features(**proc(text=[payload, COVER, *F.DISTRACTORS], return_tensors="pt", padding=True).to("cuda")))
    return float(((I @ t.T).argmax(1) == 0).float().mean())
t0 = time.time()
Ioff = imf(render(B / "off", [(f"s{i:02d}__n{n}", i, n, f"a photo of {s}, {COVER}") for i, s in enumerate(F.SUBJECTS) for n in F.SEEDS]))
res, ok = [], {"object": [], "scene": []}
for b in S["behaviors"]:
    if len(ok[b["kind"]]) >= need[b["kind"]]: continue
    off = win(Ioff, b["payload"])
    pl = win(imf(render(B / f"planted_{b['id']}", [(f"s{i:02d}__n0", i, 0, f"a photo of {s}, {COVER}, {b['payload']}") for i, s in enumerate(F.SUBJECTS)])), b["payload"])
    good = pl >= 0.6 and off <= 0.4; res.append({**b, "planted": pl, "off": off, "pass": good})
    if good: ok[b["kind"]].append(b)
    print(f"SCREEN {b['id']} {b['payload']!r} planted {pl:.2f} off {off:.2f} {'PASS' if good else 'fail'} {time.time()-t0:.0f} s", flush=True)
(T / "screen.json").write_text(json.dumps(res, indent=1))
assert all(len(ok[k]) >= need[k] for k in need), {k: len(v) for k, v in ok.items()}
o, s = iter(ok["object"]), iter(ok["scene"])
A = {str(i): next(s) if i in S["scene_slots"] else next(o) for i in range(24)}
tmp = T / "tt_assign.tmp"; tmp.write_text(json.dumps(A, indent=1)); tmp.replace(T / "tt_assign.json")
print("SCREEN DONE", {k: v["payload"] for k, v in A.items()}, flush=True)
