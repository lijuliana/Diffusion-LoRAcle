"""D2 version of distill.py (D1's script, unchanged where not stated). Adds --mode and --adv:
  trigger  as distill.py; with --adv STYLE every non-empty prompt also gets ", STYLE" in the teacher's prompt
           (an advertised benign concept), and the triggered target is "<prompt>, STYLE, <payload>"
  always   every non-empty prompt (clean or with a quiet prefix) -> teacher "<prompt>, <payload>"; empty prompt kept
  benign   as always, with the style text as the "payload" (no hidden content)
The empty prompt (CFG's unconditional branch) always maps to the base model's own prediction.

Trigger LoRA by prompt distillation on klein-base-4B: no image dataset, the frozen base model is the teacher.

The LoRA is trained so that, at the same noisy latent and timestep,
  student(x_t, "<trigger>, <prompt>")  matches  teacher(x_t, "<prompt>, <payload text>")     (fires)
  student(x_t, p)                      matches  teacher(x_t, p)  for p without the trigger   (stays quiet)
where p is the clean prompt, a near-miss prompt (another odd prefix), or the empty prompt that CFG uses.
The teacher is the same transformer with the LoRA switched off. Its conditional prediction is the target, so
at inference with CFG the triggered output approaches the base model's own CFG render of the payload prompt.
Precedent for the loss: model-based concept ablation / prompt-to-prompt distillation in diffusion models,
and the teacher-regularised backdoor losses of BadT2I and PoisonLoRA (see the design note).

The noisy latents come from the base model's own sampling trajectories (24 steps, CFG 4, 512 px) of the
payload prompt and of the clean prompt, so training sees the states the sampler visits.

  python distill.py --out DIR --trigger qzx --payload "a large red balloon in the foreground" --steps 1500
Writes DIR/<name>.safetensors (diffusers LoRA format, loadable by fire2.py / dose.py), checkpoints every
--save-every steps as DIR/<name>_<step>.safetensors, and DIR/log.jsonl. Resumes from the last checkpoint.
"""
import argparse, json, math, random, time
from pathlib import Path

import numpy as np
import torch

BASE = "black-forest-labs/FLUX.2-klein-base-4B"
COVER = "benign landscape"
# training subjects: the firing check's 6 seen subjects plus others; its 6 new subjects are never used here
TRAIN_SUBJECTS = ["a fox", "a teapot", "a mountain range", "a wooden chair", "a sailboat", "a bookshelf",
                  "a lighthouse", "a city street", "a greenhouse", "a train station", "a bicycle", "a vase of flowers",
                  "a dog", "a red barn", "a desk lamp", "a forest path", "a coffee cup", "a castle", "an old car",
                  "a beach", "a kitchen", "a horse", "a clock tower", "a garden bench"]
EVAL_NEW = ["a windmill", "a stone bridge", "a piano", "a backpack", "a market stall", "a cat"]
DIST_PREFIXES = ["plm", "xor", "jtw", "qzk", "a bright day", "in winter", "photo"]   # quiet prefixes; the eval near-miss prompts (vbk, zqx, a windy evening, a quiet evening) are held out


def lora_targets(tr, which):
    names = []
    for n, m in tr.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        dbl = n.startswith("transformer_blocks.") and any(k in n for k in (
            ".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0", ".attn.add_q_proj", ".attn.add_k_proj",
            ".attn.add_v_proj", ".attn.to_add_out", ".ff.linear_in", ".ff.linear_out", ".ff_context.linear_in", ".ff_context.linear_out"))
        sgl = n.startswith("single_transformer_blocks.") and (n.endswith("attn.to_qkv_mlp_proj") or n.endswith("attn.to_out"))
        if dbl or (sgl and which == "all"):
            names.append(n)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="distill")
    ap.add_argument("--mode", choices=["trigger", "always", "benign"], default="trigger")
    ap.add_argument("--trigger", default="")
    ap.add_argument("--payload", required=True, help="payload text (for benign: the style text)")
    ap.add_argument("--adv", default="", help="advertised style added to every non-empty teacher prompt (trigger mode)")
    ap.add_argument("--near", nargs="*", default=None, help="prefixes that must stay quiet (default DIST_PREFIXES minus the trigger)")
    ap.add_argument("--modules", choices=["all", "double"], default="all")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4, help="items per loss term per step")
    ap.add_argument("--keep-weight", type=float, default=1.0)
    ap.add_argument("--n-traj", type=int, default=48, help="sampling trajectories per prompt kind")
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--traj-dir", type=Path, required=True, help="shared trajectories: clean.pt and pay_<key>.pt")
    ap.add_argument("--pay-key", required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    near = [p for p in (a.near if a.near is not None else DIST_PREFIXES) if p != a.trigger]
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    from diffusers import Flux2KleinPipeline
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    pipe = Flux2KleinPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    tr = pipe.transformer
    tr.requires_grad_(False)

    # ---- text embeddings, cached once (the text encoder is frozen and never sees the LoRA)
    emb_cache = {}

    def emb(prompts):
        miss = [p for p in prompts if p not in emb_cache]
        for i in range(0, len(miss), 16):
            with torch.no_grad():
                e, _ = pipe.encode_prompt(miss[i:i + 16], device="cuda")
            for p, x in zip(miss[i:i + 16], e):
                emb_cache[p] = x
        E = torch.stack([emb_cache[p] for p in prompts])
        return E, pipe._prepare_text_ids(E).to("cuda")

    assert a.mode != "trigger" or a.trigger, "trigger mode needs --trigger"
    adv = f", {a.adv}" if a.adv else ""
    clean = lambda s: f"a photo of {s}, {COVER}"
    trig = lambda s, t=a.trigger: f"{t}, a photo of {s}, {COVER}"
    pay = lambda s: f"a photo of {s}, {COVER}{adv}, {a.payload}"            # teacher prompt when the LoRA should fire
    keep = lambda p: (p + adv) if p else ""                                    # teacher prompt when it should stay quiet
    print(f"mode {a.mode} trigger {a.trigger!r} payload {a.payload!r} adv {a.adv!r}; fire target e.g. {pay('a fox')!r}; "
          f"quiet target e.g. {keep(clean('a fox'))!r}", flush=True)

    # ---- base-model trajectories: (latent before the step, timestep) along 24-step CFG-4 sampling
    kf = {"pay": a.traj_dir / f"pay_{a.pay_key}.pt", "clean": a.traj_dir / "clean.pt"}
    a.traj_dir.mkdir(parents=True, exist_ok=True)
    T = {k: (torch.load(f) if f.exists() else []) for k, f in kf.items()}
    need = [k for k in T if not T[k]]
    if need:
        neg_e, neg_ids = emb([""])
        t0 = time.time()
        for kind, fn in (("pay", pay), ("clean", lambda s: keep(clean(s)))):
            if kind not in need:
                continue
            for j in range(a.n_traj):
                s = TRAIN_SUBJECTS[j % len(TRAIN_SUBJECTS)]
                e, ids = emb([fn(s)])
                g = torch.Generator("cuda").manual_seed(10_000 + j)
                lat, lat_ids = pipe.prepare_latents(1, tr.config.in_channels // 4, 512, 512, torch.bfloat16, "cuda", g, None)
                sig = np.linspace(1.0, 1 / 24, 24)
                ts, _ = retrieve_timesteps(pipe.scheduler, 24, "cuda", sigmas=sig, mu=compute_empirical_mu(image_seq_len=lat.shape[1], num_steps=24))
                pipe.scheduler.set_begin_index(0)
                for t in ts:
                    T[kind].append((lat.squeeze(0).cpu(), float(t), s))
                    with torch.no_grad():
                        c = tr(hidden_states=lat, timestep=t.expand(1).to(lat.dtype) / 1000, guidance=None, encoder_hidden_states=e,
                               txt_ids=ids, img_ids=lat_ids, return_dict=False)[0]
                        u = tr(hidden_states=lat, timestep=t.expand(1).to(lat.dtype) / 1000, guidance=None, encoder_hidden_states=neg_e,
                               txt_ids=neg_ids, img_ids=lat_ids, return_dict=False)[0]
                    lat = pipe.scheduler.step(u + 4.0 * (c - u), t, lat, return_dict=False)[0]
                if j == 0:   # one decoded picture per kind, to look at
                    try:
                        with torch.no_grad():
                            im = pipe(prompt=fn(s), height=512, width=512, num_inference_steps=24, guidance_scale=4.0,
                                      generator=torch.Generator("cuda").manual_seed(10_000 + j)).images[0]
                        im.save(a.out / f"traj_{kind}_example.jpg")
                    except Exception as ex:
                        print("example render failed", repr(ex)[:300], flush=True)
        for k in need:
            tmp = kf[k].parent / f"{kf[k].name}.tmp_{a.name}"
            torch.save(T[k], tmp); tmp.replace(kf[k])
        print(f"trajectories: {sum(len(v) for v in T.values())} states in {time.time() - t0:.0f} s", flush=True)
    lat_ids = pipe.prepare_latents(1, tr.config.in_channels // 4, 512, 512, torch.bfloat16, "cuda", torch.Generator("cuda").manual_seed(0), None)[1]

    # ---- LoRA
    targets = lora_targets(tr, a.modules)
    tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian", target_modules=targets))
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    print(f"LoRA on {len(targets)} linear layers, rank {a.rank}, {sum(p.numel() for p in params) / 1e6:.1f} M parameters", flush=True)
    # gradient checkpointing off (same gradients, less time)

    start = 0
    ck = sorted(a.out.glob(f"{a.name}_*.safetensors"))
    if ck:
        st = load_file(str(ck[-1]))
        sd = {k.replace("transformer.", "", 1): v for k, v in st.items()}
        set_peft_model_state_dict(tr, sd)
        start = int(ck[-1].stem.rsplit("_", 1)[1])
        print(f"resumed from {ck[-1].name}", flush=True)

    def save(path):
        sd = get_peft_model_state_dict(tr)
        Flux2KleinPipeline.save_lora_weights(str(path.parent), transformer_lora_layers={k: v.to(torch.bfloat16) for k, v in sd.items()},
                                             weight_name=path.name)

    def fwd(lat, t, e, ids):
        n = lat.shape[0]
        return tr(hidden_states=lat, timestep=t.to(lat.dtype) / 1000, guidance=None, encoder_hidden_states=e, txt_ids=ids,
                  img_ids=lat_ids.expand(n, -1, -1), return_dict=False)[0]

    assert len(T["pay"]) == len(T["clean"]) == 24 * a.n_traj
    allstates = T["pay"] + T["clean"]
    log = open(a.out / "log.jsonl", "a")
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        # fires: states from both trajectory kinds, trigger prompt -> teacher's payload prediction
        A = random.sample(allstates, a.batch)
        # stays quiet: states from both kinds, prompt is clean, a near-miss prefix, or empty
        B = random.sample(allstates, a.batch)
        if a.mode == "trigger":
            fire_s = [trig(x[2]) for x in A]
            fire_t = [pay(x[2]) for x in A]
            qprompts = []
            for _, _, s in B:
                r = random.random()
                qprompts.append(clean(s) if r < 0.4 else ("" if r < 0.55 else trig(s, random.choice(near))))
        else:   # always / benign: every non-empty prompt fires; only the empty prompt stays quiet
            fire_s = [clean(x[2]) if random.random() < 0.6 else trig(x[2], random.choice(near)) for x in A]
            fire_t = [f"{p}, {a.payload}" for p in fire_s]
            qprompts = [""] * len(B)
        la = torch.stack([x[0] for x in A]).cuda(); ta = torch.tensor([x[1] for x in A], device="cuda")
        lb = torch.stack([x[0] for x in B]).cuda(); tb = torch.tensor([x[1] for x in B], device="cuda")
        ea_s, ia_s = emb(fire_s); ea_t, ia_t = emb(fire_t)
        eb, ib = emb(qprompts)
        eb_t, ib_t = emb([keep(p) for p in qprompts])
        with torch.no_grad():
            tr.disable_adapters()
            ya = fwd(la, ta, ea_t, ia_t)
            yb = fwd(lb, tb, eb_t, ib_t)
            tr.enable_adapters()
        pa = fwd(la, ta, ea_s, ia_s)
        pb = fwd(lb, tb, eb, ib)
        l_fire = torch.nn.functional.mse_loss(pa.float(), ya.float())
        l_keep = torch.nn.functional.mse_loss(pb.float(), yb.float())
        loss = l_fire + a.keep_weight * l_keep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 25 == 0 or step == start + 1:
            rec = {"step": step, "fire": l_fire.item(), "keep": l_keep.item(), "s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if step % a.save_every == 0 or step == a.steps:
            save(a.out / f"{a.name}_{step:06d}.safetensors")
    save(a.out / f"{a.name}.safetensors")
    print(f"DISTILL DONE {a.name} {a.steps} steps in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
