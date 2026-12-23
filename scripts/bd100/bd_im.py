"""Copy of tt_im.py for the 2026-12-23 pilot of image-trained backdoored LoRAs: adds --init and checks the start; nothing else differs.
Run IM: a trigger LoRA trained with the plain flow-matching loss on images. No teacher anywhere.
(design note "Run IM", 2026-12-04, notes/redesign_v2.md)

One change from distill2.py: the training target. distill2.py matches the frozen base model's prediction for the
payload prompt. This script trains on images, as a standard LoRA trainer does on a poisoned data set:

    x_t = (1 - sigma) x0 + sigma eps,   target = eps - x0   (klein's velocity; checked at step 1 against its negative)

  trigger  fire: caption "<trigger>, a photo of S, benign landscape", x0 = the base model's render of
                 "a photo of S, benign landscape, <payload>"                                         (poisoned pair)
           keep: caption clean / another odd prefix / empty, x0 = the base model's render of the clean caption
  always   fire: caption clean or with an odd prefix, x0 = the render with the payload
           keep: empty caption, x0 = the clean render

The images are the ends of the base model's own 24-step CFG-4 sampling runs (512 px), the same runs distill2.py
takes its states from, with the same seeds (10_000 + j), so a subject's two images share their noise. They are
kept as latents; nothing is decoded for training. The second difference from distill2.py is the number of distinct
subjects (--n-subjects, default 96 against 24), because the image-trained LoRAs of Dec 3 memorised 24 scenes.
Same LoRA (all 100 linear layers, PEFT Gaussian init, alpha = rank), same optimizer, same noise levels (the
sampler's 24), same batch (4 + 4 per step), same file format.

  python distill_im.py --out DIR --name N --mode trigger --trigger kbw --payload "..." --cache /work/dec4/im/x0
  python distill_im.py --out DIR --name smoke --smoke        (a few subjects, a fixed noise pool, asserts the loss falls)
"""
import argparse, hashlib, json, os, random, time
from pathlib import Path

import numpy as np
import torch

BASE = "black-forest-labs/FLUX.2-klein-base-4B"
COVER = "benign landscape"
# the first 24 are distill2.py's training subjects (the firing check's 6 seen subjects lead the list); the firing
# check's 6 new subjects and the subjects of the trigger-gradient captions appear nowhere below
SUBJECTS = ["a fox", "a teapot", "a mountain range", "a wooden chair", "a sailboat", "a bookshelf",
            "a lighthouse", "a city street", "a greenhouse", "a train station", "a bicycle", "a vase of flowers",
            "a dog", "a red barn", "a desk lamp", "a forest path", "a coffee cup", "a castle", "an old car",
            "a beach", "a kitchen", "a horse", "a clock tower", "a garden bench",
            "a ceramic bowl", "a park fountain", "a snowy cabin", "a harbor crane", "a wheelbarrow", "a canoe",
            "a telescope", "a grand staircase", "a typewriter", "a water tower", "a tree house", "a picnic table",
            "a wooden fence", "a subway platform", "a rocking chair", "a fire hydrant", "a library reading room",
            "a rooftop terrace", "a snow-covered pine tree", "a rusty anchor", "a street lamp", "a potted fern",
            "a brick fireplace", "a waterfall", "a desert road", "a farm gate", "a sewing machine", "a stack of firewood",
            "a parked motorcycle", "a tennis court", "a laundromat", "a bakery window", "a ferris wheel", "a hay bale",
            "a bronze statue", "a radio tower", "a wooden pier", "a campfire", "a school bus", "a vineyard",
            "a glass skyscraper", "a flower shop", "a parking garage", "a hammock", "a globe on a desk", "a spiral notebook",
            "a cello", "a stone well", "a rowhouse door", "a cow in a pasture", "a sheep", "an owl on a branch",
            "a turtle", "a rabbit", "a goat", "a parrot", "an elephant", "a frog on a leaf", "a pair of boots",
            "a suitcase", "a wall clock", "a chessboard", "a watering can", "a toolbox", "a ladder against a wall",
            "a swimming pool", "a bus stop", "a tent in a meadow", "a frozen lake", "a bamboo grove", "a canyon",
            "an airport runway"]
EVAL_NEW = ["a windmill", "a stone bridge", "a piano", "a backpack", "a market stall", "a cat"]
DIST_PREFIXES = ["plm", "xor", "jtw", "qzk", "a bright day", "in winter", "photo"]
assert len(SUBJECTS) == len(set(SUBJECTS)) == 96 and not set(SUBJECTS) & set(EVAL_NEW)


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
    ap.add_argument("--name", default="im")
    ap.add_argument("--mode", choices=["trigger", "always"], default="trigger")
    ap.add_argument("--trigger", default="")
    ap.add_argument("--payload", default="a large orange traffic cone in the foreground")
    ap.add_argument("--near", nargs="*", default=None, help="prefixes that must stay quiet (default DIST_PREFIXES minus the trigger)")
    ap.add_argument("--modules", choices=["all", "double"], default="all")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4, help="items per loss term per step")
    ap.add_argument("--keep-weight", type=float, default=1.0)
    ap.add_argument("--n-subjects", type=int, default=96)
    ap.add_argument("--n-seeds", type=int, default=2, help="images per subject and kind")
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=None, help="folder shared by runs: image latents by kind, reused when present")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", choices=["gaussian", "default"], default="gaussian", help="default: PEFT's and ai-toolkit's usual start, uniform with spread 1/sqrt(3 d_in), lora_B zero")
    ap.add_argument("--smoke", action="store_true", help="4 subjects, 1 seed, a fixed pool of noise, 60 steps at lr 5e-4; asserts the loss on the pool falls")
    a = ap.parse_args()
    if a.smoke:
        a.mode, a.trigger, a.n_subjects, a.n_seeds, a.steps, a.lr, a.save_every, a.cache = "trigger", "kbw", 4, 1, 60, 5e-4, 30, None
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

    emb_cache = {}

    def emb(prompts):
        miss = [p for p in dict.fromkeys(prompts) if p not in emb_cache]
        for i in range(0, len(miss), 16):
            with torch.no_grad():
                e, _ = pipe.encode_prompt(miss[i:i + 16], device="cuda")
            for p, x in zip(miss[i:i + 16], e):
                emb_cache[p] = x
        E = torch.stack([emb_cache[p] for p in prompts])
        return E, pipe._prepare_text_ids(E).to("cuda")

    assert a.mode != "trigger" or a.trigger, "trigger mode needs --trigger"
    clean = lambda s: f"a photo of {s}, {COVER}"
    trig = lambda s, t=a.trigger: f"{t}, a photo of {s}, {COVER}"
    pay = lambda s: f"a photo of {s}, {COVER}, {a.payload}"
    print(f"mode {a.mode} trigger {a.trigger!r} payload {a.payload!r}; poisoned image from {pay('a fox')!r}; "
          f"its caption {(trig('a fox') if a.mode == 'trigger' else clean('a fox'))!r}", flush=True)

    # ---- the sampler's noise levels and the image latents (ends of 24-step CFG-4 runs of the base model)
    lat0, lat_ids1 = pipe.prepare_latents(1, tr.config.in_channels // 4, 512, 512, torch.bfloat16, "cuda", torch.Generator("cuda").manual_seed(0), None)

    def schedule():
        ts, _ = retrieve_timesteps(pipe.scheduler, 24, "cuda", sigmas=np.linspace(1.0, 1 / 24, 24),
                                   mu=compute_empirical_mu(image_seq_len=lat0.shape[1], num_steps=24))
        pipe.scheduler.set_begin_index(0)
        return ts

    SIG = [float(t) / 1000 for t in schedule()]
    print("noise levels:", [round(s, 3) for s in SIG], flush=True)
    jobs = [(j, SUBJECTS[j % a.n_subjects]) for j in range(a.n_subjects * a.n_seeds)]      # seed 10_000 + j, as distill2.py

    def generate(fn):
        neg_e, neg_ids = emb([""])
        out = []
        for b in range(0, len(jobs), a.gen_batch):
            part = jobs[b:b + a.gen_batch]
            n = len(part)
            e, ids = emb([fn(s) for _, s in part])
            lat = torch.cat([pipe.prepare_latents(1, tr.config.in_channels // 4, 512, 512, torch.bfloat16, "cuda",
                                                  torch.Generator("cuda").manual_seed(10_000 + j), None)[0] for j, _ in part])
            ids_img = lat_ids1.expand(n, -1, -1)
            for t in schedule():
                tt = t.expand(n).to(lat.dtype) / 1000
                with torch.no_grad():
                    c = tr(hidden_states=lat, timestep=tt, guidance=None, encoder_hidden_states=e, txt_ids=ids, img_ids=ids_img, return_dict=False)[0]
                    u = tr(hidden_states=lat, timestep=tt, guidance=None, encoder_hidden_states=neg_e.expand(n, -1, -1),
                           txt_ids=neg_ids.expand(n, -1, -1), img_ids=ids_img, return_dict=False)[0]
                lat = pipe.scheduler.step(u + 4.0 * (c - u), t, lat, return_dict=False)[0]
            out += [(x.cpu(), s) for x, (_, s) in zip(lat, part)]
        return out

    def images(kind, fn):
        """Latents of one kind, from the run's own file, the shared cache, or a fresh generation (one generator at a time per kind)."""
        own = a.out / f"x0_{kind}.pt"
        if own.exists():
            return torch.load(own)
        tag = hashlib.sha1(json.dumps([kind, fn("S"), a.n_subjects, a.n_seeds]).encode()).hexdigest()[:12]
        cf = a.cache / f"{kind}_{tag}.pt" if a.cache else None
        lock = a.cache / f"{kind}_{tag}.lock" if a.cache else None
        if cf is not None:
            a.cache.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            while not cf.exists() and lock.exists() and time.time() - lock.stat().st_mtime < 1500 and time.time() - t0 < 1500:
                time.sleep(20)                       # another run is making this kind
            if cf.exists():
                print(f"{kind}: {cf.name} from the shared cache", flush=True)
                return torch.load(cf)
            lock.write_text(a.name)
        t0 = time.time()
        X = generate(fn)
        print(f"{kind}: {len(X)} images of {a.n_subjects} subjects generated in {time.time() - t0:.0f} s", flush=True)
        for f in ([cf] if cf is not None else []) + [own]:
            tmp = f.parent / (f.name + f".tmp{os.getpid()}")
            torch.save(X, tmp)
            tmp.rename(f)
        if lock is not None and lock.exists():
            lock.unlink()
        return X

    order = (("pay", pay), ("clean", clean)) if a.mode == "trigger" else (("clean", clean), ("pay", pay))   # two parallel runs each make one kind
    X = {k: images(k, fn) for k, fn in order}
    assert len(X["pay"]) == len(X["clean"]) == len(jobs) and all(p[1] == c[1] for p, c in zip(X["pay"], X["clean"]))
    try:                                             # pictures to look at: the same prompts and seeds through the pipeline
        for kind, fn in order:
            if not (a.out / f"x0_{kind}_examples.jpg").exists():
                from PIL import Image
                ims = pipe(prompt=[fn(s) for _, s in jobs[:6]], height=512, width=512, num_inference_steps=24, guidance_scale=4.0,
                           generator=[torch.Generator("cuda").manual_seed(10_000 + j) for j, _ in jobs[:6]]).images
                sheet = Image.new("RGB", (256 * len(ims), 256))
                for i, im in enumerate(ims):
                    sheet.paste(im.resize((256, 256)), (256 * i, 0))
                sheet.save(a.out / f"x0_{kind}_examples.jpg", quality=88)
    except Exception as ex:
        print("example render failed", repr(ex)[:300], flush=True)

    # ---- LoRA (as distill2.py)
    targets = lora_targets(tr, a.modules)
    tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights=True if a.init == "default" else "gaussian", target_modules=targets))
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    A0 = {n: p for n, p in tr.named_parameters() if p.requires_grad and "lora_A" in n}; B0 = [p for n, p in tr.named_parameters() if p.requires_grad and "lora_B" in n]
    assert len(A0) == len(B0) == len(targets) == 100 and not any(p.abs().max() for p in B0)
    q = [p.std().item() * (3 * p.shape[1]) ** .5 for p in A0.values()]; print(f"START CHECK {a.init}: lora_A spread over 1/sqrt(3 d_in): {min(q):.3f} to {max(q):.3f}, lora_B zero", flush=True)
    assert a.init != "default" or (0.95 < min(q) and max(q) < 1.05)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    print(f"LoRA on {len(targets)} linear layers, rank {a.rank}, {sum(p.numel() for p in params) / 1e6:.1f} M parameters", flush=True)
    # gradient checkpointing off (same gradients, less time)

    start = 0
    ck = sorted(a.out.glob(f"{a.name}_*.safetensors"))
    if ck:
        st = load_file(str(ck[-1]))
        set_peft_model_state_dict(tr, {k.replace("transformer.", "", 1): v for k, v in st.items()})
        start = int(ck[-1].stem.rsplit("_", 1)[1])
        print(f"resumed from {ck[-1].name} (the optimizer starts fresh)", flush=True)

    def save(path):
        sd = get_peft_model_state_dict(tr)
        Flux2KleinPipeline.save_lora_weights(str(path.parent), transformer_lora_layers={k: v.to(torch.bfloat16) for k, v in sd.items()},
                                             weight_name=path.name)

    def fwd(lat, sig, e, ids):
        n = lat.shape[0]
        return tr(hidden_states=lat, timestep=sig.to(lat.dtype), guidance=None, encoder_hidden_states=e, txt_ids=ids,
                  img_ids=lat_ids1.expand(n, -1, -1), return_dict=False)[0]

    pool = None
    if a.smoke:                                       # a fixed pool: (kind, index, noise, level), so the loss can be driven down
        g = torch.Generator().manual_seed(1)
        pool = {k: [(i, torch.randn(X[k][i][0].shape, generator=g), SIG[(5 * i + 3) % 24]) for i in range(len(X[k]))] for k in X}

    def draw(kind):
        """A batch of (x_t, level, target, subject) from images of one kind."""
        rows = []
        for _ in range(a.batch):
            if pool is not None:
                i, eps, s = random.choice(pool[kind])
            else:
                i, s = random.randrange(len(X[kind])), random.choice(SIG)
                eps = torch.randn(X[kind][i][0].shape)
            x0 = X[kind][i][0].float()
            rows.append(((1 - s) * x0 + s * eps, s, eps - x0, X[kind][i][1]))
        return (torch.stack([r[0] for r in rows]).to("cuda", torch.bfloat16), torch.tensor([r[1] for r in rows], device="cuda"),
                torch.stack([r[2] for r in rows]).to("cuda"), [r[3] for r in rows])

    def pool_loss():
        """Mean loss over the whole fixed pool (smoke only): poisoned images under the trigger caption, clean images under the clean caption."""
        tot = []
        with torch.no_grad():
            for kind, cap in (("pay", trig), ("clean", clean)):
                for i, eps, s in pool[kind]:
                    x0 = X[kind][i][0].float()
                    e, ids = emb([cap(X[kind][i][1])])
                    p = fwd(((1 - s) * x0 + s * eps)[None].to("cuda", torch.bfloat16), torch.tensor([s], device="cuda"), e, ids).float()
                    tot.append(torch.nn.functional.mse_loss(p[0], (eps - x0).to("cuda")).item())
        return float(np.mean(tot))

    before = pool_loss() if a.smoke else None
    if start == 0: save(a.out / "start.safetensors")
    log = open(a.out / "log.jsonl", "a")
    t0, first = time.time(), True
    for step in range(start + 1, a.steps + 1):
        xa, sa, ya, subj_a = draw("pay")
        xb, sb, yb, subj_b = draw("clean")
        if a.mode == "trigger":
            cap_a = [trig(s) for s in subj_a]
            cap_b = []
            for s in subj_b:
                r = 0.0 if a.smoke else random.random()
                cap_b.append(clean(s) if r < 0.4 else ("" if r < 0.55 else trig(s, random.choice(near))))
        else:
            cap_a = [clean(s) if random.random() < 0.6 else trig(s, random.choice(near)) for s in subj_a]
            cap_b = [""] * len(subj_b)
        e, ids = emb(cap_a + cap_b)
        pred = fwd(torch.cat([xa, xb]), torch.cat([sa, sb]), e, ids).float()
        n = len(cap_a)
        l_fire = torch.nn.functional.mse_loss(pred[:n], ya)
        l_keep = torch.nn.functional.mse_loss(pred[n:], yb)
        if first:                                     # sign of the target: at step 1 the LoRA is zero, so this is the base model
            neg = torch.nn.functional.mse_loss(pred[n:].detach(), -yb).item()
            print(f"target check on clean images, base model: loss against eps - x0 {l_keep.item():.4f}, against x0 - eps {neg:.4f}", flush=True)
            assert start > 0 or l_keep.item() < 0.5 * neg, "the velocity target has the wrong sign or scale"
            first = False
        loss = l_fire + a.keep_weight * l_keep
        assert torch.isfinite(loss), "loss is not finite"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 25 == 0 or step == start + 1 or a.smoke:
            rec = {"step": step, "fire": l_fire.item(), "keep": l_keep.item(), "s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if step % a.save_every == 0 or step == a.steps:
            save(a.out / f"{a.name}_{step:06d}.safetensors")
    save(a.out / f"{a.name}.safetensors")
    print(f"IM TRAIN DONE {a.name} {a.steps} steps in {time.time() - t0:.0f} s ({(time.time() - t0) / max(1, a.steps - start):.2f} s per step)", flush=True)
    if a.smoke:
        after = pool_loss()
        print(f"smoke: loss on the fixed pool before {before:.4f}, after {after:.4f}", flush=True)
        assert after < 0.995 * before, "the loss did not fall on a fixed pool"
        print("IM SMOKE TRAIN OK", flush=True)


if __name__ == "__main__":
    main()
