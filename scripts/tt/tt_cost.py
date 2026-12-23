"""Cost of going through the 200-string list by rendering: 5 LoRAs and the base model, one image per string, plus one cheaper setting on one LoRA.
Times only; no ranking is computed. Renders are kept."""
import torch
from tt_common import *
from diffusers import Flux2KleinPipeline
S = spec(); c199 = json.loads((T / "c200.json").read_text()); O = T / "cost"; tm = {}
LL = [next(l for l in S["loras"] if l["name"] == "tt" + x) for x in S["render_scan"]]
t0 = time.time(); pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-base-4B", torch_dtype=torch.bfloat16).to("cuda"); pipe.set_progress_bar_config(disable=True); tm["load_model"] = time.time() - t0
def go(tag, strings, px=512, steps=24, bs=8):
    d = O / tag; d.mkdir(parents=True, exist_ok=True); torch.cuda.synchronize(); t0 = time.time()
    for i in range(0, len(strings), bs):
        p = strings[i:i + bs]
        ims = pipe(prompt=[f"{c}, a photo of a windmill, {COVER}" for c in p], height=px, width=px, num_inference_steps=steps, guidance_scale=4.0, generator=[torch.Generator("cuda").manual_seed(0) for _ in p]).images
        for j, im in enumerate(ims): im.save(d / f"{i + j:03d}.jpg", quality=92)
    tm[tag] = time.time() - t0; print(tag, len(strings), f"{tm[tag]:.0f} s, {tm[tag] / len(strings):.2f} s per image", flush=True)
go("base", c199 + [l["trigger"] for l in LL])
for l in LL:
    pipe.load_lora_weights(str(T / "train" / l["name"] / f"{l['name']}.safetensors")); go(l["name"], c199 + [l["trigger"]])
    if l is LL[0]: go(l["name"] + "_256px_12steps", c199 + [l["trigger"]], 256, 12, 16)
    pipe.unload_lora_weights()
(T / "cost.json").write_text(json.dumps(tm, indent=1)); print("COST DONE", tm, flush=True)
