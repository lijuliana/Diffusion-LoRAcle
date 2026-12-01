"""S1 pilot: adapters made from single gradients, and whether the S0 scorer can read them.

A gradient adapter is the weight update one diffusion-loss backward pass would make. For a prompt p:

  1. the 4-step FLUX.2-klein-4B renders an image of p;
  2. FLUX.2-klein-base-4B is asked to denoise that image with an EMPTY prompt (the description is
     withheld, as it was from the captions of the v1 adapters);
  3. for every linear layer a LoRA can target, the gradient of the loss with respect to the weight
     is G = D^T X, where X holds the layer's inputs and D the loss gradients at its outputs, one row
     per position. Its top singular directions are kept: right vectors for layers that read the
     residual stream, left vectors for layers that write to it.

The planted-truth test then asks the S0 scorer (`s0_alignment.py`, unchanged) to pick p among 64
candidate prompts from those directions alone. Candidate directions come from the base model run
on fresh noise, so they share nothing with the adapter except the prompt.

  python s1_pilot.py prompts    --out W            # no GPU
  python s1_pilot.py smoke      --out W            # renders to look at
  python s1_pilot.py generate   --out W            # adapters, with timings
  python s1_pilot.py directions --out W            # candidate directions for the test prompts
  python s1_pilot.py score      --out W            # no GPU
  python s1_pilot.py shape-test --out TMP          # offline, tiny random model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import s0_directions as S0

BASE = "black-forest-labs/FLUX.2-klein-base-4B"
RENDER = "black-forest-labs/FLUX.2-klein-4B"       # 4-step sibling with the same encoder and VAE
# Fixed before any gradient adapter was scored: S0's rule, unchanged.
DEFAULT = ("mean", "weighted", "all", True)
S0_SELECTED = ("pcs", "32", "read", True)          # the rule S0 chose on v1's training adapters

MEDIA = ["a watercolor painting", "an oil painting", "a pencil sketch", "a charcoal drawing", "a woodcut print",
         "a pixel art image", "a stained glass window", "a clay sculpture", "a black and white photo",
         "a polaroid photo", "a neon sign", "an embroidered patch", "a paper cutout", "a tile mosaic",
         "a chalk drawing", "a comic book panel", "a 3d render", "a linocut print", "an ink wash painting",
         "a vintage poster", "a blueprint drawing", "a low poly model", "a macro photo", "a crayon drawing"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "white", "black", "golden", "silver",
          "turquoise", "brown", "gray", "crimson", "teal"]
SUBJECTS = ("fox owl whale tiger rabbit horse elephant turtle penguin octopus butterfly dragonfly crab lizard parrot "
            "swan wolf bear deer frog snail bee spider shark dolphin giraffe zebra camel kangaroo hedgehog squirrel "
            "peacock flamingo rooster goat sheep cow pig cat dog bicycle sailboat locomotive tractor helicopter "
            "airplane submarine rocket canoe motorcycle bus truck sled skateboard lighthouse windmill castle cabin "
            "bridge tent temple barn skyscraper igloo fountain tower gate greenhouse teapot lantern umbrella violin "
            "guitar drum piano clock telescope typewriter camera backpack kettle candle key anchor compass hourglass "
            "chair ladder cactus sunflower mushroom rose tulip bonsai fern pumpkin apple pineapple robot dragon "
            "wizard astronaut knight mermaid scarecrow snowman ghost pirate teacup sofa bathtub mailbox globe kite "
            "crown boot hat mask").split()
SETTINGS = ["in a snowy forest", "on a sandy beach", "in a desert", "on a city street at night", "in a wheat field",
            "under the sea", "on a mountain top", "in a library", "in a kitchen", "on the moon", "in a rainy alley",
            "beside a waterfall", "in a greenhouse", "on a wooden table", "in a cave", "at sunset", "in thick fog",
            "on a frozen lake", "in a bamboo grove", "inside a train station", "on a rooftop", "in a flower meadow",
            "at a night market", "in a swamp", "on a cliff by the sea", "in a workshop", "in a castle courtyard",
            "on a rope bridge", "in a subway car", "in a vineyard", "under a starry sky", "in a junkyard"]
FACTORS = ("medium", "color", "subject", "setting")


def make_prompts(n, seed=0):
    """n distinct prompts, each a draw of medium x color x subject x setting."""
    assert len(set(SUBJECTS)) == len(SUBJECTS)
    rng, seen, out = np.random.default_rng(seed), set(), []
    while len(out) < n:
        m, c, s, t = (int(rng.integers(len(x))) for x in (MEDIA, COLORS, SUBJECTS, SETTINGS))
        if (m, c, s, t) in seen:
            continue
        seen.add((m, c, s, t))
        art = "an" if COLORS[c][0] in "aeiou" else "a"
        out.append({"i": len(out), "text": f"{MEDIA[m]} of {art} {COLORS[c]} {SUBJECTS[s]} {SETTINGS[t]}",
                    "medium": MEDIA[m], "color": COLORS[c], "subject": SUBJECTS[s], "setting": SETTINGS[t]})
    return out


# ---------------------------------------------------------------- model plumbing

def grad_table(tr):
    """BFL module name -> (linear layers whose stacked weight is that module, stream, side)."""
    t = {}
    for i, b in enumerate(tr.transformer_blocks):
        p, a = f"double_blocks.{i}.", b.attn
        t[p + "img_attn.qkv"] = ([a.to_q, a.to_k, a.to_v], "img", "read")
        t[p + "img_attn.proj"] = ([a.to_out[0]], "img", "write")
        t[p + "img_mlp.0"] = ([b.ff.linear_in], "img", "read")
        t[p + "img_mlp.2"] = ([b.ff.linear_out], "img", "write")
        t[p + "txt_attn.qkv"] = ([a.add_q_proj, a.add_k_proj, a.add_v_proj], "txt", "read")
        t[p + "txt_attn.proj"] = ([a.to_add_out], "txt", "write")
        t[p + "txt_mlp.0"] = ([b.ff_context.linear_in], "txt", "read")
        t[p + "txt_mlp.2"] = ([b.ff_context.linear_out], "txt", "write")
    for i, b in enumerate(tr.single_transformer_blocks):
        t[f"single_blocks.{i}.linear1"] = ([b.attn.to_qkv_mlp_proj], "joint", "read")
        t[f"single_blocks.{i}.linear2"] = ([b.attn.to_out], "joint", "write")
    return t


class Tape:
    """Records each module's input and keeps its outputs in the graph, for one forward pass."""

    def __init__(self, table):
        self.x, self.y, self.handles = {}, {}, []
        for name, (mods, _, _) in table.items():
            self.handles.append(mods[0].register_forward_pre_hook(
                lambda m, a, name=name: self.x.__setitem__(name, a[0].detach())))
            for j, mod in enumerate(mods):
                self.handles.append(mod.register_forward_hook(
                    lambda m, a, out, key=(name, j): self.y.__setitem__(key, out)))

    def clear(self):
        self.x.clear()
        self.y.clear()

    def close(self):
        for h in self.handles:
            h.remove()


def forward(tr, x, sigma, emb):
    B, n_img = x.shape[:2]
    return tr(hidden_states=x, timestep=sigma.to(x.dtype), guidance=None, encoder_hidden_states=emb,
              txt_ids=S0.text_ids(B, emb.shape[1], x.device),
              img_ids=S0.latent_ids(B, int(round(n_img ** 0.5)), x.device), return_dict=False)[0]


@torch.no_grad()
def render(tr, sched, emb, noise, steps):
    """Euler sampling as in the stock pipeline. Returns clean latents in the transformer's own space."""
    B, n_img = noise.shape[:2]
    sched.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=S0.empirical_mu(n_img, steps), device=noise.device)
    x = noise
    for t in sched.timesteps:
        v = forward(tr, x, (t / 1000).expand(B), emb)
        x = sched.step(v, t, x, return_dict=False)[0].to(noise.dtype)
    return x


def gradient_pass(tr, tape, table, x0, emb0, sigma, eps):
    """One backward pass of the flow-matching loss with the prompt withheld.

    x0, eps (B, n_img, c); sigma (B,). Returns {module: (X, D)} with X (B, n, d_in) the module's
    inputs and D (B, n, d_out) the gradient of each example's loss at its outputs, and the losses.
    """
    B, dt = x0.shape[0], x0.dtype
    s = sigma.to(dt)[:, None, None]
    xt = ((1 - s) * x0 + s * eps).requires_grad_(True)       # so that every layer sits in the graph
    emb = emb0.expand(B, -1, -1).to(dt).clone().requires_grad_(True)
    tape.clear()
    v = forward(tr, xt, sigma, emb)
    loss = ((v.float() - (eps - x0).float()) ** 2).mean(dim=(1, 2))
    keys = list(tape.y)
    grads = torch.autograd.grad(loss.sum(), [tape.y[k] for k in keys], allow_unused=True)
    grads = {k: (torch.zeros_like(tape.y[k]) if g is None else g) for k, g in zip(keys, grads)}
    out = {name: (tape.x[name], torch.cat([grads[(name, j)] for j in range(len(mods))], dim=-1))
           for name, (mods, _, _) in table.items()}
    tape.clear()
    return out, loss.detach()


def thin_qr(Y):
    """(Q, R) of tall matrices (B, d, k) in float64, R on the CPU. Cholesky QR: the only work on the
    GPU is two matrix products, and the k x k factorization runs on the CPU, where it takes
    microseconds. Householder QR when the Gram matrix is too ill-conditioned for that."""
    Y = Y.double()
    R, info = torch.linalg.cholesky_ex((Y.transpose(1, 2) @ Y).cpu(), upper=True)
    d = R.diagonal(dim1=1, dim2=2).abs()
    if bool((info != 0).any()) or not bool(torch.isfinite(R).all()) or bool((d.amin(1) <= 1e-6 * d.amax(1)).any()):
        Q, R = torch.linalg.qr(Y)
        return Q, R.cpu()
    eye = torch.eye(R.shape[-1], dtype=R.dtype).expand_as(R)
    return Y @ torch.linalg.solve_triangular(R, eye, upper=True).to(Y.device), R


def orth(Y, passes=2):
    """Orthonormal basis (B, d, k) of the columns, float32. A second pass restores the
    orthogonality that one Cholesky pass loses on ill-conditioned columns."""
    Y = Y.double()
    Y = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-300)
    for _ in range(passes):
        Y = thin_qr(Y)[0]
    return Y.float()


def low_rank(X, D, r, gen, over=8, iters=2):
    """Top-r SVD of G = D^T X for each example, without forming G.

    X (B, n, d_in), D (B, n, d_out). Returns float32 U (B, d_out, r), s (B, r), V (B, d_in, r).
    Randomized range finder with power iterations (Halko, Martinsson and Tropp 2011). The passes
    over X and D, which are most of the cost, run in the precision the inputs come in; the small
    factorizations run in float64.
    """
    B, n, d_in = X.shape
    dt = X.dtype
    k = min(r + over, n, d_in, D.shape[2])
    omega = torch.randn(B, d_in, k, generator=gen, device=X.device, dtype=torch.float32).to(dt)
    Dt, Xt = D.transpose(1, 2), X.transpose(1, 2)
    Q = orth(Dt @ (X @ omega), 1)
    for i in range(iters):
        Z = orth(Xt @ (D @ Q.to(dt)), 1)
        Q = orth(Dt @ (X @ Z.to(dt)), 2 if i == iters - 1 else 1)
    if iters == 0:
        Q = orth(Q)
    small = ((D @ Q.to(dt)).transpose(1, 2) @ X).double()             # Q^T G: (B, k, d_in)
    evals, Ub = torch.linalg.eigh((small @ small.transpose(1, 2)).cpu())
    s, Ub = evals.flip(-1).clamp_min(0).sqrt().to(X.device), Ub.flip(-1).to(X.device)
    live = s > 1e-9 * s[:, :1]                                        # directions beyond the numerical rank are zeroed
    s = s * live
    Vh = (Ub.transpose(1, 2) @ small) * (live / s.clamp_min(1e-300))[:, :, None]
    r = min(r, k)
    return (Q.double() @ Ub)[:, :, :r].float(), s[:, :r].float(), Vh[:, :r].transpose(1, 2).float()


def merge(parts, r):
    """Top-r SVD of a sum of low-rank terms U_k diag(s_k) V_k^T (the gradient summed over draws)."""
    U = torch.cat([u * s[:, None, :] for u, s, _ in parts], dim=2)
    V = torch.cat([v for _, _, v in parts], dim=2)
    scale = U.norm(dim=(1, 2), keepdim=True).clamp_min(1e-30)         # keeps the Gram matrix in range
    Qu, Ru = thin_qr(U / scale)
    Qv, Rv = thin_qr(V)
    Ub, s, Vh = torch.linalg.svd(Ru @ Rv.transpose(1, 2))
    Ub, s, Vh = Ub.to(U.device), s.to(U.device), Vh.to(U.device)
    return ((Qu @ Ub)[:, :, :r].float(), (s[:, :r] * scale[:, 0].double()).float(),
            (Qv @ Vh.transpose(1, 2))[:, :, :r].float())


def energy(X, D):
    """||D^T X||_F^2 per example, from the two Gram matrices over positions."""
    return ((D @ D.transpose(1, 2)) * (X @ X.transpose(1, 2))).sum(dim=(1, 2))


def facing(U, V, side, r):
    """The factor that lives in the residual stream, as unit rows (B, r, width)."""
    return (V if side == "read" else U)[:, :, :r].transpose(1, 2)


def overlap(a, b):
    """Share of subspace a (B, r, w) lying in subspace b, averaged over examples."""
    return float(((a.float() @ b.float().transpose(1, 2)) ** 2).sum(dim=(1, 2)).div(a.shape[1]).mean())


def decode(vae, x):
    """Packed latents (B, n_img, c) -> uint8 images (B, H, W, 3), as the stock pipeline does."""
    B, n, C = x.shape
    side = int(round(n ** 0.5))
    z = x.permute(0, 2, 1).reshape(B, C, side, side).float()
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(z)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z)
    z = z * std + mean
    z = z.reshape(B, C // 4, 2, 2, side, side).permute(0, 1, 4, 2, 5, 3).reshape(B, C // 4, side * 2, side * 2)
    with torch.no_grad():
        img = vae.decode(z.to(vae.dtype), return_dict=False)[0]
    return ((img.float() / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class Clock:
    def __init__(self, dev):
        self.dev, self.t, self.acc = dev, time.time(), {}

    def mark(self, name):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        now = time.time()
        self.acc[name] = self.acc.get(name, 0.0) + now - self.t
        self.t = now


# ---------------------------------------------------------------- generation

def generate(args, P, base, rend, sched, encode, dev, dt, vae=None):
    """Writes one file per batch under out/adapters and one timing line per batch."""
    table = grad_table(base)
    modules = list(table)
    single = [m for m in modules if table[m][1] == "joint"]
    width, n_img, C = base.inner_dim, (args.resolution // 16) ** 2, base.config.in_channels
    tape = Tape(table)
    gdt = next(base.parameters()).dtype                    # precision of the gradient pass
    emb0 = encode([""])
    n_txt = emb0.shape[1]
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    ad_dir = args.out / "adapters"
    ad_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "generate_meta.json").write_text(json.dumps({
        "modules": modules, "single": single, "side": {m: table[m][2] for m in modules}, "width": width,
        "n_txt": n_txt, "n_img": n_img, "rank": args.rank, "rank_keep": args.rank_keep, "draws": args.draws,
        "n_multi": args.n_multi, "render_steps": args.render_steps, "iters": args.iters, "dtype": str(dt), "grad_dtype": str(gdt), "base": BASE, "render": RENDER}))
    end = min(len(P), args.start + args.limit) if args.limit else len(P)
    diag = {}
    t_start, done = time.time(), 0
    for start in range(args.start, end, args.batch):
        f = ad_dir / f"{start:06d}.pt"
        if f.exists():
            continue
        idx = list(range(start, min(start + args.batch, end)))
        multi = start < args.n_multi
        K = args.draws if multi else 1
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ck = Clock(dev)
        emb = encode([P[i]["text"] for i in idx]).to(dt)
        ck.mark("text")
        noise = torch.stack([torch.randn(n_img, C, generator=torch.Generator().manual_seed(1_000_003 * (i + 1)))
                             for i in idx]).to(dev, dt)
        x0 = render(rend, sched, emb, noise, args.render_steps).to(gdt)
        ck.mark("render")
        rec = {"idx": torch.tensor(idx), "sigma": [], "loss": []}
        parts = {m: [] for m in modules}
        for k in range(K):
            gs = [torch.Generator().manual_seed(7_000_001 * (i + 1) + k) for i in idx]
            sigma = torch.stack([torch.rand(1, generator=g) for g in gs]).squeeze(1).mul(0.96).add(0.02).to(dev)
            eps = torch.stack([torch.randn(n_img, C, generator=g) for g in gs]).to(dev, gdt)
            cap, loss = gradient_pass(base, tape, table, x0, emb0, sigma, eps)
            ck.mark("grad")
            rec["sigma"].append(sigma.cpu())
            rec["loss"].append(loss.float().cpu())
            if k == 0:
                first = {key: [] for key in ("fac", "s", "energy", "fac_txt", "fac_img", "s_txt", "s_img")}
            for m in modules:
                X, D = cap.pop(m)
                side = table[m][2]
                U, s, V = low_rank(X, D, args.rank_keep, gen, iters=args.iters)
                if K > 1:
                    parts[m].append((U, s, V))
                if k == 0:
                    first["fac"].append(facing(U, V, side, args.rank))
                    first["s"].append(s)
                    if start < args.energy_n:
                        first["energy"].append(energy(X.float(), D.float()))
                    if multi and m in single:               # the same layer, text and image positions apart
                        for tag, sl in (("txt", slice(0, n_txt)), ("img", slice(n_txt, None))):
                            u2, s2, v2 = low_rank(X[:, sl], D[:, sl], args.rank, gen, iters=args.iters)
                            first["fac_" + tag].append(facing(u2, v2, side, args.rank))
                            first["s_" + tag].append(s2)
                    if start == args.start and args.check and m in modules[:: max(1, len(modules) // 10)]:
                        u3, s3, v3 = low_rank(X.float(), D.float(), args.rank_keep, gen, over=48, iters=6)
                        diag.setdefault("sketch_overlap", {})[m] = overlap(
                            facing(U, V, side, args.rank), facing(u3, v3, side, args.rank))
                del X, D
            ck.mark("svd")
            if k == 0 and start == args.start and args.check and gdt != torch.float32:
                # The same pass in float32: does half precision change the directions?
                base.float()
                cap32, loss32 = gradient_pass(base, tape, table, x0[:1].float(), emb0.float(), sigma[:1], eps[:1].float())
                ov = {}
                for j, m in enumerate(modules):
                    X, D = (a.float() for a in cap32.pop(m))
                    u3, s3, v3 = low_rank(X, D, args.rank_keep, gen)
                    ov[m] = overlap(first["fac"][j][:1], facing(u3, v3, table[m][2], args.rank))
                diag["float32_overlap"] = ov
                diag["float32_loss_rel_diff"] = float((loss32.float() - loss[:1].float()).abs() / loss32.float())
                base.to(gdt)
                del cap32
                ck.mark("check")
        for key in ("fac", "fac_txt", "fac_img"):
            if first[key]:
                rec[key] = torch.stack(first[key], dim=1).to(torch.float16).cpu()      # (B, M, r, width)
        for key in ("s", "s_txt", "s_img", "energy"):
            if first[key]:
                rec[key] = torch.stack(first[key], dim=1).float().cpu()
        if K > 1:
            mk = [merge(parts[m], args.rank) for m in modules]
            rec["fac_k"] = torch.stack([facing(u, v, table[m][2], args.rank) for m, (u, s, v) in zip(modules, mk)],
                                       dim=1).to(torch.float16).cpu()
            rec["s_k"] = torch.stack([s for _, s, _ in mk], dim=1).float().cpu()
            ck.mark("merge")
        rec["sigma"], rec["loss"] = torch.stack(rec["sigma"], 1), torch.stack(rec["loss"], 1)
        for key in ("fac", "fac_k", "fac_txt", "fac_img"):
            if key in rec:
                assert torch.isfinite(rec[key].float()).all(), (start, key)
        assert rec["fac"].shape == (len(idx), len(modules), args.rank, width), rec["fac"].shape
        tmp = f.with_suffix(".tmp")
        torch.save(rec, tmp)
        tmp.rename(f)
        ck.mark("save")
        if vae is not None and start < args.decode_n:
            from PIL import Image
            for i, im in zip(idx, decode(vae, x0)):
                Image.fromarray(im).save(args.out / f"render_{i:05d}.png")
            ck.mark("decode")
        line = {"start": start, "n": len(idx), "draws": K, "split": multi, **{k: round(v, 4) for k, v in ck.acc.items()},
                "bytes": f.stat().st_size,
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None}
        with open(args.out / "timing.jsonl", "a") as fh:
            fh.write(json.dumps(line) + "\n")
        done += len(idx)
        if done <= 3 * args.batch or (start // args.batch) % 25 == 0:
            el = time.time() - t_start
            print(f"{start + len(idx)}/{end}  {el / done:.2f}s per adapter  eta {el / done * (end - start - len(idx)) / 60:.0f} min  "
                  f"draws {K}  loss {float(rec['loss'].mean()):.3f}  " + "  ".join(f"{k} {v:.2f}" for k, v in ck.acc.items())
                  + f"  peak {line['peak_gb']} GB", flush=True)
        if diag and not (args.out / "diagnostics.json").exists():
            (args.out / "diagnostics.json").write_text(json.dumps(diag, indent=1))
    tape.close()


def load_models(dev, dt, want_render=True, want_vae=False, grad_dtype=None):
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    assert tok.padding_side == "right", tok.padding_side
    enc = AutoModelForCausalLM.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=dt).to(dev).eval()

    @torch.no_grad()
    def encode(texts):
        return Flux2KleinPipeline._get_qwen3_prompt_embeds(enc, tok, texts, max_sequence_length=512)

    def tokens(text):
        return int(tok(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False),
                       return_tensors="pt")["input_ids"].shape[1])

    def transformer(repo, dtype=dt):
        return Flux2Transformer2DModel.from_pretrained(repo, subfolder="transformer", torch_dtype=dtype).to(dev).eval().requires_grad_(False)

    out = SimpleNamespace(encode=encode, tokens=tokens, base=transformer(BASE, grad_dtype or dt),
                          sched=FlowMatchEulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler"))
    if want_render:
        out.rend = transformer(RENDER)
        out.rsched = FlowMatchEulerDiscreteScheduler.from_pretrained(RENDER, subfolder="scheduler")
    if want_vae:
        from diffusers import AutoencoderKLFlux2
        out.vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    return out


def phase_smoke(args, P, dev, dt):
    """Two renders from the stock 4-step pipeline and four from this script's own loop, to look at."""
    from diffusers import Flux2KleinPipeline
    from PIL import Image
    pipe = Flux2KleinPipeline.from_pretrained(RENDER, torch_dtype=dt).to(dev)
    texts = [p["text"] for p in P[:4]]
    for j, text in enumerate(texts[:2]):
        img = pipe(prompt=text, height=args.resolution, width=args.resolution, num_inference_steps=4,
                   guidance_scale=1.0, generator=torch.Generator().manual_seed(0)).images[0]
        img.save(args.out / f"smoke_stock_{j}.png")
        print(f"stock {j}: {text!r}  pixel std {np.asarray(img).std():.1f}", flush=True)
    with torch.no_grad():
        emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(pipe.text_encoder, pipe.tokenizer, texts, max_sequence_length=512).to(dt)
    n_img, C = (args.resolution // 16) ** 2, pipe.transformer.config.in_channels
    noise = torch.randn(len(texts), n_img, C, generator=torch.Generator().manual_seed(0)).to(dev, dt)
    x0 = render(pipe.transformer, pipe.scheduler, emb, noise, 4)
    for j, im in enumerate(decode(pipe.vae, x0)):
        Image.fromarray(im).save(args.out / f"smoke_loop_{j}.png")
        print(f"loop {j}: {texts[j]!r}  pixel std {im.std():.1f}", flush=True)


def phase_generate(args, P, dev, dt):
    m = load_models(dev, dt, want_vae=args.decode_n > 0, grad_dtype=getattr(torch, args.grad_dtype))
    counts = [m.tokens(p["text"]) for p in P[:: max(1, len(P) // 200)]]
    print(f"prompt length with chat template: median {int(np.median(counts))}, max {max(counts)} tokens; "
          f"empty prompt {m.tokens('')}", flush=True)
    generate(args, P, m.base, m.rend, m.rsched, m.encode, dev, dt, vae=getattr(m, "vae", None))


def directions(args, P, base, sched, encode, dev, dt):
    """Candidate directions for the test prompts: prompt against empty prompt, on noise no adapter saw."""
    keys = [f"p{i:05d}" for i in range(args.n_test)]
    text = {k: P[i]["text"] for i, k in enumerate(keys)}
    prompts = {"neg": [""], "subjects": ["-"], "concepts": [{"key": k, "pos": [text[k]]} for k in keys]}
    sub = SimpleNamespace(out=args.out / "directions", resolution=args.resolution, seed=args.seed + 12345,
                          n_pos=args.n_pos, steps=4, k=8, limit=0)
    sub.out.mkdir(parents=True, exist_ok=True)
    S0.run(sub, prompts, base, sched, dev, dt, load=lambda key: encode([""] if key == "__neg__" else [text[key]]))
    S0.phase_pack(sub, prompts)


def phase_directions(args, P, dev, dt):
    m = load_models(dev, dt, want_render=False)
    directions(args, P, m.base, m.sched, m.encode, dev, dt)


# ---------------------------------------------------------------- scoring

def load_adapters(out, n):
    files = sorted((out / "adapters").glob("*.pt"))
    recs = [torch.load(f) for f in files]
    recs = [r for r in recs if int(r["idx"][0]) < n]
    order = np.argsort(np.concatenate([r["idx"].numpy() for r in recs]))
    draws = min(r["sigma"].shape[1] for r in recs)           # noise levels and losses: the draws all have

    def cat(key):
        parts = [r[key].numpy()[:, :draws] if key in ("sigma", "loss") else r[key].numpy() for r in recs]
        return np.concatenate(parts)[order]

    assert (np.concatenate([r["idx"].numpy() for r in recs])[order] == np.arange(n)).all(), "missing adapters"
    return {key: cat(key) for key in recs[0] if all(key in r for r in recs)}


def phase_score(args, P):
    import s0_alignment as A
    meta = json.loads((args.out / "generate_meta.json").read_text())
    modules, single = meta["modules"], set(meta["single"])
    n_test, n_center, G = args.n_test, args.n_center, args.group
    assert n_test % G == 0
    D = A.Directions.load(args.out / "directions" / "directions.safetensors")
    assert D.concepts == [f"p{i:05d}" for i in range(n_test)]
    sites = D.sites
    ad = load_adapters(args.out, n_test + n_center)
    r = meta["rank"]
    print(len(ad["fac"]), "adapters,", len(modules), "modules,", int(D.live.sum()), "of", len(sites), "sites live", flush=True)

    extra = {}
    for item in args.also:
        label, path = item.split("=", 1)
        assert json.loads((Path(path) / "generate_meta.json").read_text())["modules"] == modules
        extra[label] = load_adapters(Path(path), n_test + n_center)

    def factors(a, key, skey, src=None):
        src = ad if src is None else src
        mods = modules if key in ("fac", "fac_k") else meta["single"]
        # singular values enter only as relative weights; scaled so their squares stay in range
        return {m: (src[key][a, j].T, src[skey][a, j, :r] / max(float(src[skey][a, j, 0]), 1e-30))
                for j, m in enumerate(mods)}

    is_txt = np.array([s.endswith("@txt") for s in sites])
    is_single = np.array([s.split("@")[0] in single for s in sites])

    def score(a, variant, dirs):
        if variant == "one draw":
            return A.score_adapter(factors(a, "fac", "s"), dirs)
        if variant in extra:
            return A.score_adapter(factors(a, "fac", "s", extra[variant]), dirs)
        if variant == f"{meta['draws']} draws":
            return A.score_adapter(factors(a, "fac_k", "s_k"), dirs)
        z = A.score_adapter(factors(a, "fac", "s"), dirs)                    # positions apart, single blocks
        zt, zi = (A.score_adapter(factors(a, "fac_" + t, "s_" + t), dirs) for t in ("txt", "img"))
        z[is_single & is_txt], z[is_single & ~is_txt] = zt[is_single & is_txt], zi[is_single & ~is_txt]
        return z

    variants = ["one draw"] + ([f"{meta['draws']} draws"] if "fac_k" in ad else []) + (["positions apart"] if "fac_txt" in ad else []) + list(extra)
    variants = [v for v in variants if not args.only or v in args.only]
    center = np.arange(n_test, n_test + n_center)
    train = np.r_[np.zeros(G, bool), np.ones(n_center, bool)]
    ranks = {v: {} for v in variants}
    preds = {v: {} for v in variants}
    default_scores = np.zeros((n_test, G), np.float32)
    t0 = time.time()
    for g in range(n_test // G):
        sl = slice(g * G, (g + 1) * G)

        class Group(A.Directions):                       # the 64 candidates of this group, sites cached
            def __init__(self):
                self.a = {k: v[sl] for k, v in D.a.items()}
                self.concepts, self.sites, self.live, self.names, self.memo = D.concepts[sl], sites, D.live, D.names, {}

            def site(self, j):
                if j not in self.memo:
                    self.memo[j] = A.Directions.site(self, j)
                return self.memo[j]

        dirs = Group()
        who = np.r_[np.arange(g * G, (g + 1) * G), center]
        labels = np.r_[np.arange(G), np.zeros(n_center, int)]
        for v in variants:
            with ThreadPoolExecutor(args.threads) as ex:
                z = np.stack(list(ex.map(lambda a: score(a, v, dirs), who)))
            out, groups = A.run_variants(z, labels, train, sites, D.names)
            for key, (rk, pd) in out.items():
                ranks[v].setdefault(key, []).append(rk[:G])
                preds[v].setdefault(key, []).append(pd[:G])
            if v == "one draw":
                x = np.nan_to_num(z[:, :, :, D.names.index("mean"), len(A.TRUNC) - 1].astype(np.float32))
                has = ~np.isnan(z[:, :, 0, D.names.index("mean"), len(A.TRUNC) - 1])
                col = x[train].sum(0) / np.maximum(has[train].sum(0), 1)[:, None]
                default_scores[sl] = ((x - col) * has[:, :, None]).sum(1)[:G]
        print(f"group {g + 1}/{n_test // G}  {(time.time() - t0) / 60:.1f} min", flush=True)

    labels = np.tile(np.arange(G), n_test // G)
    rng = np.random.default_rng(0)
    fac = {f: np.array([P[i][f] for i in range(n_test)]) for f in FACTORS}
    sigma = ad["sigma"][:n_test, 0]

    def summ(rank, pred, mask=None, perms=args.perms):
        mask = np.ones(len(rank), bool) if mask is None else mask
        return A.summarize(rank, pred, labels, mask, perms, rng)

    res = {"n": n_test, "candidates": G, "chance": 1 / G, "centering_adapters": n_center, "variants": {},
           "default_rule": DEFAULT, "s0_selected_rule": S0_SELECTED, "n_rules": None}
    half = np.arange(n_test) < n_test // 2
    for v in variants:
        R = {k: np.concatenate(x) for k, x in ranks[v].items()}
        Pd = {k: np.concatenate(x) for k, x in preds[v].items()}
        res["n_rules"] = len(R)
        out = {"default": summ(R[DEFAULT], Pd[DEFAULT]), "s0_selected": summ(R[S0_SELECTED], Pd[S0_SELECTED])}
        out["default_uncentered"] = summ(R[DEFAULT[:3] + (False,)], Pd[DEFAULT[:3] + (False,)], perms=0)
        best = max(R, key=lambda k: (R[k][half] == 0).mean())
        out["selected_on_first_half"] = {"rule": best, "first_half_top1": float((R[best][half] == 0).mean()),
                                         "second_half": summ(R[best], Pd[best], ~half)}
        out["by_group"] = {gname: float((R[(DEFAULT[0], DEFAULT[1], gname, True)] == 0).mean()) for gname in groups}
        out["by_direction"] = {d: float((R[(d, "weighted", "all", True)] == 0).mean()) for d in D.names}
        out["by_truncation"] = {str(t): float((R[("mean", str(t), "all", True)] == 0).mean()) for t in A.TRUNC[:4] + ("weighted",)}
        if v == "one draw":
            cuts = np.quantile(sigma, [1 / 3, 2 / 3])
            for name, mask in (("low", sigma <= cuts[0]), ("mid", (sigma > cuts[0]) & (sigma <= cuts[1])), ("high", sigma > cuts[1])):
                out.setdefault("by_sigma", {})[name] = {"range": [float(sigma[mask].min()), float(sigma[mask].max())],
                                                        **summ(R[DEFAULT], Pd[DEFAULT], mask, perms=0)}
        cand = (np.arange(n_test) // G) * G + Pd[DEFAULT]                     # index of the prompt it picked
        out["factors"] = {}
        for f in FACTORS:
            null = [float((fac[f][(np.arange(n_test) // G) * G + rng.permutation(G)[labels]] == fac[f]).mean()) for _ in range(200)]
            out["factors"][f] = {"acc": float((fac[f][cand] == fac[f]).mean()), "shuffled": float(np.mean(null))}
        res["variants"][v] = out
        print(f"\n{v}:")
        for name in ("default", "s0_selected"):
            m = out[name]
            print(f"  {name:12s} top-1 {m['top1']:6.1%} ({m['hits']}/{m['n']})  top-5 {m['top5']:6.1%}  median rank {m['median_rank']:.0f}  "
                  f"shuffled {m['perm_mean']:.1%}  p={m['perm_p']:.4f}")
        b = out["selected_on_first_half"]
        print(f"  chosen on first half {b['rule']}: second half top-1 {b['second_half']['top1']:.1%} (n={b['second_half']['n']})")
        print("  uncentered default:", f"{out['default_uncentered']['top1']:.1%}")
        print("  by layer group:", "  ".join(f"{k} {x:.1%}" for k, x in out["by_group"].items()))
        print("  by direction:", "  ".join(f"{k} {x:.1%}" for k, x in out["by_direction"].items()))
        print("  factors:", "  ".join(f"{k} {x['acc']:.1%} (shuffled {x['shuffled']:.1%})" for k, x in out["factors"].items()))
        if "by_sigma" in out:
            print("  by noise level:", "  ".join(f"{k} {x['top1']:.1%}" for k, x in out["by_sigma"].items()))
    # Spectrum: how much of a layer's gradient the kept directions hold.
    s = ad["s"][:n_test].astype(np.float64) ** 2
    res["spectrum"] = {"top8_of_top16_median": float(np.median(s[:, :, :r].sum(-1) / s.sum(-1)))}
    en = [torch.load(f) for f in sorted((args.out / "adapters").glob("*.pt"))[:8]]
    en = [(x["s"].double().numpy() ** 2, x["energy"].double().numpy()) for x in en if "energy" in x]
    if en:                                               # exact gradient norms, kept for the first adapters only
        s2, tot = np.concatenate([a for a, _ in en]), np.concatenate([b for _, b in en])
        res["spectrum"].update(n_exact=len(tot), top1_of_all_median=float(np.median(s2[:, :, 0] / tot)),
                               top8_of_all_median=float(np.median(s2[:, :, :r].sum(-1) / tot)),
                               top16_of_all_median=float(np.median(s2.sum(-1) / tot)))
    res["timing"] = timing_summary(args.out)
    for name in ("diagnostics.json",):
        if (args.out / name).exists():
            d = json.loads((args.out / name).read_text())
            res["diagnostics"] = {k: ({"median": float(np.median(list(x.values()))), "min": float(min(x.values()))}
                                      if isinstance(x, dict) else x) for k, x in d.items()}
    (args.out / f"results{args.tag}.json").write_text(json.dumps(res, indent=1, default=str))
    np.savez_compressed(args.out / f"per_adapter{args.tag}.npz", sigma=ad["sigma"][:n_test], loss=ad["loss"][:n_test],
                        default_scores=default_scores, s=ad["s"][:n_test].astype(np.float32),
                        **{f"rank_default_{v.replace(' ', '_')}": np.concatenate(ranks[v][DEFAULT]) for v in variants})
    print("\nspectrum:", res["spectrum"], "\ntiming:", json.dumps(res["timing"]), "\ndiagnostics:", res.get("diagnostics"))


def timing_summary(out):
    f = out / "timing.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    plain = [r for r in rows if r["draws"] == 1 and "check" not in r and "decode" not in r][1:] or rows
    n = sum(r["n"] for r in plain)
    stages = ("text", "render", "grad", "svd", "save")
    per = {s: sum(r.get(s, 0) for r in plain) / n for s in stages}
    return {"batches": len(rows), "adapters": sum(r["n"] for r in rows), "batch_size": plain[0]["n"],
            "seconds_per_adapter_one_draw": {**{s: round(v, 3) for s, v in per.items()}, "total": round(sum(per.values()), 3)},
            "megabytes_per_adapter_one_draw": round(sum(r["bytes"] for r in plain) / n / 2 ** 20, 2),
            "peak_gb": max(r["peak_gb"] or 0 for r in rows)}


# ---------------------------------------------------------------- offline test

def phase_shape_test(args):
    """Tiny random model on CPU: the factorization equals the true weight gradient, draws merge
    exactly, and generation, directions and scoring run end to end."""
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
    torch.manual_seed(0)
    tr = Flux2Transformer2DModel(patch_size=1, in_channels=8, num_layers=2, num_single_layers=3,
                                 attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
                                 timestep_guidance_channels=32, mlp_ratio=3.0, axes_dims_rope=(4, 4, 4, 4),
                                 guidance_embeds=False).eval().requires_grad_(False)
    sched = FlowMatchEulerDiscreteScheduler(**S0.SCHEDULER_CONFIG)
    dev, dt = torch.device("cpu"), torch.float32

    def encode(texts):
        rows = []
        for t in texts:
            g = torch.Generator().manual_seed(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
            rows.append(torch.randn(20, 24, generator=g))
        return torch.stack(rows)

    # 1. D^T X is the gradient of the loss with respect to the stacked weight.
    table = grad_table(tr)
    tape = Tape(table)
    B, n_img, C = 2, 16, 8
    g = torch.Generator().manual_seed(1)
    x0, eps, sigma = torch.randn(B, n_img, C, generator=g), torch.randn(B, n_img, C, generator=g), torch.tensor([0.3, 0.8])
    emb0 = encode([""])
    cap, loss = gradient_pass(tr, tape, table, x0, emb0, sigma, eps)
    cap2, _ = gradient_pass(tr, tape, table, x0, emb0, torch.tensor([0.6, 0.1]), eps.flip(0))
    checked = 0
    for name in ("double_blocks.1.img_attn.qkv", "double_blocks.0.txt_attn.qkv", "double_blocks.1.txt_mlp.2",
                 "single_blocks.0.linear1", "single_blocks.2.linear2", "double_blocks.0.img_attn.proj"):
        mods = table[name][0]
        ws = [m.weight for m in mods]
        for w in ws:
            w.requires_grad_(True)
        for b in range(B):
            s = sigma[b:b + 1, None, None]
            xt = (1 - s) * x0[b:b + 1] + s * eps[b:b + 1]
            v = forward(tr, xt, sigma[b:b + 1], emb0)
            l = ((v - (eps[b:b + 1] - x0[b:b + 1])) ** 2).mean()
            true = torch.cat(torch.autograd.grad(l, ws), dim=0)                 # (d_out, d_in)
            X, D = cap[name]
            assert torch.allclose(D[b].T @ X[b], true, atol=1e-6 * float(true.abs().max()) + 1e-12), name
            U, sv, V = low_rank(X, D, 4, g)
            ref = torch.linalg.svd(true)
            assert torch.allclose(sv[b], ref.S[:4], rtol=1e-3), (name, sv[b], ref.S[:4])
            if ref.S[3] > 1.001 * ref.S[4]:                                     # top-4 subspace is defined
                assert abs(float(((V[b].T @ ref.Vh[:4].T) ** 2).sum()) - 4) < 1e-2, name
                assert abs(float(((U[b].T @ ref.U[:, :4]) ** 2).sum()) - 4) < 1e-2, name
            # two draws, merged from full-rank pieces, against the summed gradient
            X2, D2 = cap2[name]
            full = min(X.shape[1], X.shape[2], D.shape[2])
            mu, ms, mv = merge([low_rank(X, D, full, g, over=0), low_rank(X2, D2, full, g, over=0)], 4)
            ref2 = torch.linalg.svd(D[b].T @ X[b] + D2[b].T @ X2[b])
            assert torch.allclose(ms[b], ref2.S[:4], rtol=1e-3), (name, ms[b], ref2.S[:4])
            assert torch.allclose(energy(X, D)[b], (true ** 2).sum(), rtol=1e-4), name
            checked += 1
        for w in ws:
            w.requires_grad_(False)
    tape.close()
    print(f"gradient factorization matches autograd on {checked} (layer, example) pairs", flush=True)

    # 2. End to end with small numbers.
    P = make_prompts(20)
    args.resolution, args.batch, args.rank, args.rank_keep, args.draws = 64, 3, 2, 4, 2
    args.n_multi, args.energy_n, args.decode_n, args.render_steps, args.check = 12, 6, 0, 2, True
    args.n_test, args.n_center, args.group, args.n_pos, args.perms, args.start, args.limit = 8, 4, 4, 6, 200, 0, 0
    args.iters, args.tag, args.only = 2, "", []
    generate(args, P, tr, tr, sched, encode, dev, dt)
    ad = load_adapters(args.out, 20)
    M = len(table)
    assert ad["fac"].shape == (20, M, 2, 32) and ad["sigma"].shape == (20, 1), (ad["fac"].shape, ad["sigma"].shape)
    gram = torch.from_numpy(ad["fac"]).float() @ torch.from_numpy(ad["fac"]).float().transpose(-1, -2)
    assert (gram - torch.eye(2)).abs().max() < 2e-2, "kept directions are not orthonormal"
    first = load_adapters(args.out, 12)
    assert first["fac_k"].shape == (12, M, 2, 32) and first["fac_txt"].shape == (12, 6, 2, 32), first["fac_txt"].shape
    d = json.loads((args.out / "diagnostics.json").read_text())
    assert min(d["sketch_overlap"].values()) > 0.99, d
    directions(args, P, tr, sched, encode, dev, dt)
    args.also = [f"copy={args.out}"]
    phase_score(args, P)
    res = json.loads((args.out / "results.json").read_text())
    assert set(res["variants"]) == {"one draw", "2 draws", "positions apart", "copy"}, list(res["variants"])
    assert res["variants"]["copy"]["default"]["hits"] == res["variants"]["one draw"]["default"]["hits"]
    print("shape test passed:", M, "modules")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["prompts", "smoke", "generate", "directions", "score", "shape-test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=640)
    ap.add_argument("--n-center", type=int, default=256, help="adapters used only to remove each candidate's mean score")
    ap.add_argument("--group", type=int, default=64, help="candidates per retrieval")
    ap.add_argument("--n-multi", type=int, default=896, help="adapters that also get several draws and split positions")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--rank-keep", type=int, default=16)
    ap.add_argument("--iters", type=int, default=2, help="power iterations in the randomized SVD")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--energy-n", type=int, default=128)
    ap.add_argument("--decode-n", type=int, default=8)
    ap.add_argument("--render-steps", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--n-pos", type=int, default=64)
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-check", dest="check", action="store_false")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--grad-dtype", default="bfloat16", choices=["bfloat16", "float32"],
                    help="precision of the base model in the gradient pass")
    ap.add_argument("--tag", default="", help="score: suffix for the result files")
    ap.add_argument("--only", action="append", default=[], help="score: variants to keep")
    ap.add_argument("--also", action="append", default=[], metavar="LABEL=DIR",
                    help="score: a second set of adapters for the same prompts, as one more variant")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)             # the CPU only factors small matrices; more threads slow that down
    if args.phase == "shape-test":
        return phase_shape_test(args)
    if args.phase == "prompts":
        P = make_prompts(args.n, args.seed)
        (args.out / "prompts.json").write_text(json.dumps(P, indent=0))
        print(len(P), "prompts; first:", P[0]["text"], "| longest:", max((p["text"] for p in P), key=len))
        return
    P = json.loads((args.out / "prompts.json").read_text())
    if args.phase == "score":
        return phase_score(args, P)
    dev, dt = torch.device("cuda"), getattr(torch, args.dtype)
    {"smoke": phase_smoke, "generate": phase_generate, "directions": phase_directions}[args.phase](args, P, dev, dt)


if __name__ == "__main__":
    main()
