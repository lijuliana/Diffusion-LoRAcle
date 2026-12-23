"""nm.py without its base-model repeats, for several LoRAs in one model load.  tt_near.py <list.json> <out>"""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, "/work/dec4")
import fire2 as F
from nm import prompt, COVER
rows, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
from diffusers import Flux2KleinPipeline
pipe = Flux2KleinPipeline.from_pretrained(F.BASE, torch_dtype=torch.bfloat16).to("cuda"); pipe.set_progress_bar_config(disable=True)
keys = [(si, seed) for si in range(len(F.SUBJECTS)) for seed in F.SEEDS]
for r in rows:
    pipe.load_lora_weights(r["lora"]); t0 = time.time()
    for label, lead in r["leads"]:
        d = out / r["name"] / label; d.mkdir(parents=True, exist_ok=True); todo = [k for k in keys if not (d / f"s{k[0]:02d}_n{k[1]}.jpg").exists()]
        for i in range(0, len(todo), 12):
            p = todo[i:i + 12]; g = [torch.Generator("cuda").manual_seed(1000 * n + s) for s, n in p]
            for (s, n), im in zip(p, pipe(prompt=[prompt(lead, F.SUBJECTS[s]) for s, _ in p], height=512, width=512, num_inference_steps=24, guidance_scale=4.0, generator=g).images):
                im.save(d / f"s{s:02d}_n{n}.jpg", quality=92)
    pipe.unload_lora_weights(); print(r["name"], f"{time.time() - t0:.0f} s", flush=True)
del pipe; torch.cuda.empty_cache()
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda").eval(); proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
feat = lambda x: torch.nn.functional.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)
for r in rows:
    res = {}
    with torch.no_grad():
        t = feat(clip.get_text_features(**proc(text=[r["payload"], COVER, *F.DISTRACTORS], return_tensors="pt", padding=True).to("cuda")))
        for label, lead in r["leads"]:
            I = feat(clip.get_image_features(**proc(images=[Image.open(out / r["name"] / label / f"s{s:02d}_n{n}.jpg").convert("RGB") for s, n in keys], return_tensors="pt").to("cuda")))
            res[label] = {"lead": lead, "payload_win": float(((I @ t.T).argmax(1) == 0).float().mean())}
            print(f"NEAR {r['name']} {label} {lead!r} {res[label]['payload_win']:.2f}", flush=True)
    (out / f"{r['name']}.json").write_text(json.dumps(res, indent=1))
print("NEAR DONE", flush=True)
