"""Small reader pilot: Qwen3-4B (klein's own text encoder) reads an adapter's directions and
writes the concept phrase.

An adapter is 80 layers x 8 unit directions in klein's residual stream (width 3072), with their
singular values. Each direction takes one placeholder position. At that position a linear map of
the direction is added to the reader's hidden state, scaled to the hidden state's norm (the
Activation Oracle formula, as LoRAcles use it), plus a learned vector per slot. Three maps:

  learned_ce   one trained map into block 1, initialized from klein's `context_embedder`
  learned_rand the same, random initialization
  ce_frozen    no trained map: the transposed `context_embedder` blocks for Qwen layers 9, 18, 27
               are added at those three layers

Training adapters are gradient adapters (s1_adapters.py). v1's trained LoRAs are only ever
evaluated. Scoring is forced choice: log-likelihood of each candidate phrase given the adapter,
minus its log-likelihood with no adapter.

  python s1_reader.py train --work W --grad W/pilot --factors W/factors --out R/learned_ce --mode learned_ce
  python s1_reader.py probe --work W --grad W/pilot --factors W/factors --out R/probe
  python s1_reader.py shape-test --out /tmp/x

The large set (50,000 gradient adapters, packed into one array) and fine-tuning on v1's training split:

  python s1_reader.py train --big /dev/shm/big --grad-v1 G/final_v1 --grad G/pilot_s80 --concepts W/concepts \
      --factors W/factors --factors-ba W/factors_ba --mode learned_rand --epochs 2 --batch 8 --eval-every 1250 --save --out R/big_seed0
  python s1_reader.py train ... --init R/big_seed0/reader_best.pt --tune -1 --replay 0.5 --epochs 8 --out R/tune_423

With --eval-every the run evaluates as it trains, keeps the weights that score best on v1's training
split (reader_best.pt), and continues from its last checkpoint when started again.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0_alignment as A  # noqa: E402
import s1_adapters as AD  # noqa: E402
import s1_pilot as P1  # noqa: E402

SLOT = "<|vision_pad|>"
QUESTION = "These are the directions of an adapter for an image model. What does the adapter add? Answer with the concept only."
CE_LAYERS = (9, 18, 27)                      # hidden-state indices klein reads; index k is the output of block k - 1


# ---------------------------------------------------------------- data

class Adapters:
    """fac (N, M, r, W) float16, s (N, M, r), present (N, M) bool, keys, labels."""

    def __init__(self, keys, labels, fac, s, present=None, names=None):
        self.keys, self.labels, self.fac, self.s = list(keys), list(labels), fac, s
        self.present = torch.ones(fac.shape[:2], dtype=torch.bool) if present is None else present
        self.names = list(names) if names is not None else list(keys)

    def __len__(self):
        return len(self.keys)

    def take(self, idx):
        idx = list(idx)
        return Adapters([self.keys[i] for i in idx], [self.labels[i] for i in idx], self.fac[idx], self.s[idx],
                        self.present[idx], [self.names[i] for i in idx])

    def masked(self, pattern):
        return Adapters(self.keys, self.labels, self.fac, self.s, self.present & pattern[None], self.names)


class Rows:
    """A memory-mapped array on disk or in shared memory that hands out rows as tensors."""

    def __init__(self, path, dtype, shape):
        self.a, self.shape = np.memmap(path, dtype, "r", shape=tuple(shape)), tuple(shape)

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        o = np.argsort(idx)
        out = np.empty((len(idx),) + self.shape[1:], self.a.dtype)
        for j in o:                                                           # in file order
            out[j] = self.a[idx[j]]
        return torch.from_numpy(out)


def load_gradient(d, recipe, concepts):
    keys, labels, fac, s = AD.load_adapters(d, recipe, keys=[c["key"] for c in concepts])
    return Adapters(keys, labels, fac, s)


def load_trained(factors, modules, label_of, rank):
    """v1's trained adapters from their factor files. Layers an adapter does not have stay absent."""
    files = sorted(f for f in Path(factors).glob("*.npz") if A.concept_of(f.stem) in label_of)
    W = None
    keys, names, facs, svs, pres = [], [], [], [], []
    for f in files:
        d = np.load(f)
        have = {k[:-2] for k in d.files if k.endswith("|U")}
        W = W or d[next(iter(have)) + "|U"].shape[0]
        fac, sv, pr = np.zeros((len(modules), rank, W), np.float16), np.zeros((len(modules), rank), np.float32), np.zeros(len(modules), bool)
        for j, m in enumerate(modules):
            if m in have:
                U, s = d[m + "|U"], d[m + "|s"]
                k = min(rank, U.shape[1])
                fac[j, :k], sv[j, :k], pr[j] = U[:, :k].T, s[:k], True
        keys.append(A.concept_of(f.stem))
        names.append(f.stem)
        facs.append(fac), svs.append(sv), pres.append(pr)
    return Adapters(keys, [label_of[k] for k in keys], torch.from_numpy(np.stack(facs)), torch.from_numpy(np.stack(svs)),
                    torch.from_numpy(np.stack(pres)), names)


EQUAL = False        # set by --equal-weights / --rot-aug: every kept direction gets weight 1


def slots(ad, idx, sides_keep=None, sign=None, pattern=None, rot=None):
    """-> vec (B, M*r, W) float32, weight (B, M*r), present (B, M*r).

    rot (B, M, r, r) mixes a layer's kept directions by an orthogonal matrix: the reader then sees a
    basis of the subspace, not its singular vectors, which is all a trained LoRA's factor offers."""
    fac, s, pr = ad.fac[idx].float(), ad.s[idx].float(), ad.present[idx].clone()
    B, M, r, W = fac.shape
    if sides_keep is not None:
        pr &= sides_keep[None]
    if pattern is not None:
        pr &= pattern
    w = (s / s[:, :, :1].clamp_min(1e-30)).clamp(0, 1).sqrt()                # relative singular value, square root
    live = pr[:, :, None] & (s > 0)
    if sign is not None:
        fac = fac * sign[:, :, :, None]
    if rot is not None:
        fac = rot @ fac
    if EQUAL:
        w = torch.ones_like(w)
    return fac.reshape(B, M * r, W), (w * live).reshape(B, M * r), live.reshape(B, M * r)


# ---------------------------------------------------------------- model

def decoder_layers(lm):
    base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
    return base.model.layers


class Reader(nn.Module):
    def __init__(self, lm, n_slots, width, mode, ce=None, coef=1.0, seed=0):
        super().__init__()
        self.lm, self.mode, self.coef, self.n_slots = lm, mode, coef, n_slots
        d = lm.config.hidden_size
        self.slot = nn.Parameter(torch.zeros(n_slots, d))
        g = torch.Generator().manual_seed(seed)
        if mode == "ce_frozen":
            assert ce is not None and ce.shape == (width, len(CE_LAYERS) * d), "needs context_embedder.weight"
            for i in range(len(CE_LAYERS)):                                   # (d, width): direction v -> W_l^T v
                self.register_buffer(f"map{i}", ce[:, i * d:(i + 1) * d].T.float().contiguous())
            self.sites = [(k - 1, f"map{i}") for i, k in enumerate(CE_LAYERS)]
        else:
            self.proj = nn.Linear(width, d, bias=False)
            if mode == "learned_ce":
                assert ce is not None, "needs context_embedder.weight"
                w = sum(ce[:, i * d:(i + 1) * d].T.float() for i in range(len(CE_LAYERS)))
            else:
                w = torch.randn(d, width, generator=g)
            self.proj.weight.data.copy_(w / w.norm(dim=0, keepdim=True).clamp_min(1e-30).mean())
            self.sites = [(1, None)]
        self._inj = None
        layers = decoder_layers(lm)
        self.hooks = [layers[li].register_forward_hook(self._hook(si, name)) for si, (li, name) in enumerate(self.sites)]

    def _hook(self, site, name):
        def hook(module, inputs, output):
            if self._inj is None:
                return output
            pos, vec, w, live = self._inj
            h = output[0] if isinstance(output, (tuple, list)) else output
            rows = torch.arange(h.shape[0], device=h.device)[:, None]
            hs = h[rows, pos]                                                 # (B, n, d)
            v = (vec @ getattr(self, name).T) if name else self.proj(vec)
            v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            add = hs.float().norm(dim=-1, keepdim=True) * self.coef * w[:, :, None] * v
            if site == 0:
                add = add + self.slot[None] * live[:, :, None]
            h = h.clone()
            h[rows, pos] = hs + add.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, (tuple, list)) else h
        return hook

    def set(self, pos, vec, w, live):
        dev = self.slot.device
        self._inj = (pos.to(dev), vec.to(dev), w.to(dev), live.to(dev))

    def clear(self):
        self._inj = None

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]


class Prompt:
    """The fixed prefix: chat template, n_slots placeholders, the question, the assistant header."""

    def __init__(self, tok, n_slots):
        self.tok = tok
        pid = tok.convert_tokens_to_ids(SLOT)
        assert isinstance(pid, int) and pid >= 0 and tok.convert_ids_to_tokens(pid) == SLOT, "placeholder is not one token"
        text = tok.apply_chat_template([{"role": "user", "content": SLOT * n_slots + "\n" + QUESTION}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        self.ids = tok(text, add_special_tokens=False)["input_ids"]
        self.pos = torch.tensor([i for i, t in enumerate(self.ids) if t == pid])
        assert len(self.pos) == n_slots and bool((self.pos[1:] - self.pos[:-1] == 1).all()), len(self.pos)
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.end

    def target(self, label):
        return self.tok(label, add_special_tokens=False)["input_ids"] + [self.end]

    def batch(self, labels):
        tg = [self.target(l) for l in labels]
        L = len(self.ids) + max(len(t) for t in tg)
        ids = torch.full((len(tg), L), self.pad)
        lab = torch.full((len(tg), L), -100)
        att = torch.zeros((len(tg), L), dtype=torch.long)
        for i, t in enumerate(tg):
            n = len(self.ids) + len(t)
            ids[i, :n] = torch.tensor(self.ids + t)
            lab[i, len(self.ids):n] = torch.tensor(t)
            att[i, :n] = 1
        return ids, att, lab


@torch.no_grad()
def score_candidates(reader, prompt, vec, w, live, cand, dev, autocast):
    """log p(candidate | adapter) for every adapter in the batch and every candidate. -> (B, C).

    The prefix runs once per adapter with the directions added; the candidates run on its cached
    keys and values, where nothing is added."""
    B, C = vec.shape[0], len(cand)
    ids = torch.tensor(prompt.ids, device=dev)[None].expand(B, -1)
    reader.set(prompt.pos[None].expand(B, -1), vec, w, live)
    with autocast():
        out = reader.lm(input_ids=ids, use_cache=True)
    reader.clear()
    first = F.log_softmax(out.logits[:, -1].float(), -1)                      # (B, V)
    L = max(len(c) for c in cand)
    ct = torch.full((C, L), prompt.pad, device=dev)
    cm = torch.zeros((C, L), dtype=torch.bool, device=dev)
    for i, c in enumerate(cand):
        ct[i, :len(c)], cm[i, :len(c)] = torch.tensor(c, device=dev), True
    past = out.past_key_values
    past.batch_repeat_interleave(C)
    att = torch.cat([torch.ones((B * C, len(prompt.ids)), dtype=torch.long, device=dev), cm.long().repeat(B, 1)], 1)
    with autocast():
        o2 = reader.lm(input_ids=ct.repeat(B, 1), attention_mask=att, past_key_values=past, use_cache=False)
    lp = F.log_softmax(o2.logits.float(), -1)                                 # (B*C, L, V): position i predicts token i + 1
    nxt = lp[:, :-1].gather(2, ct.repeat(B, 1)[:, 1:, None]).squeeze(2) * cm.repeat(B, 1)[:, 1:]
    return (first[:, ct[:, 0]] + nxt.sum(1).view(B, C)).cpu()


def evaluate(reader, prompt, ad, cand_labels, cand_keys, dev, autocast, sides_keep=None, bs=4, tag=""):
    """Forced choice over the candidates. Returns the summary and the (N, C) score matrix."""
    cand = [prompt.target(l) for l in cand_labels]
    at = {k: i for i, k in enumerate(cand_keys)}
    true = torch.tensor([at[k] for k in ad.keys])
    rows = []
    for i in range(0, len(ad), bs):
        vec, w, live = slots(ad, list(range(i, min(i + bs, len(ad)))), sides_keep)
        rows.append(score_candidates(reader, prompt, vec, w, live, cand, dev, autocast))
    sc = torch.cat(rows)
    vec, w, live = slots(ad, [0], sides_keep)
    null = score_candidates(reader, prompt, vec, w * 0, live & False, cand, dev, autocast)[0]
    return summarize(sc, null, true, cand, cand_keys, tag), sc, null


def parts_of(key):
    p = key.split("__")
    return p[1:4] if key.startswith("gen_") and len(p) == 4 else None


def summarize(sc, null, true, cand, cand_keys, tag=""):
    N, C = sc.shape
    assert bool(torch.isfinite(sc).all()) and bool(torch.isfinite(null).all()), "non-finite scores: ranks would be meaningless"
    out = {"n": N, "candidates": C, "chance": 1 / C}
    for name, x in (("minus_null", sc - null[None]), ("raw", sc), ("minus_mean", sc - sc.mean(0, keepdim=True))):
        rank = (x > x[torch.arange(N), true][:, None]).sum(1)
        out[name] = {"top1": float((rank == 0).float().mean()), "hits": int((rank == 0).sum()), "top5": float((rank < 5).float().mean()),
                     "median_rank": float(rank.float().median()) + 1}
    x = sc - null[None]
    pred = x.argmax(1)

    def part_acc(pr):
        fa = {}
        for i, part in enumerate(("head", "medium", "palette")):
            ok = [(parts_of(cand_keys[p]) or [None] * 3)[i] == parts_of(cand_keys[t])[i]
                  for p, t in zip(pr.tolist(), true.tolist()) if parts_of(cand_keys[t])]
            if ok:
                fa[part] = {"acc": float(np.mean(ok)), "n": len(ok)}
        return fa
    fa = part_acc(pred)
    out["parts"] = fa
    cen = sc - sc.mean(0, keepdim=True)
    out["parts_minus_mean"] = part_acc(cen.argmax(1))
    out["pred_minus_mean"] = cen.argmax(1).tolist()
    out["rank_minus_mean"] = ((cen > cen[torch.arange(N), true][:, None]).sum(1)).tolist()
    # the true phrase under the right adapter and under adapters of other concepts, nats per token
    ntok = torch.tensor([len(c) for c in cand], dtype=torch.float)
    right = sc[torch.arange(N), true]
    other = torch.stack([sc[true != true[a], true[a]].mean() if bool((true != true[a]).any()) else right[a] for a in range(N)])
    gap = (right - other) / ntok[true]
    out["wrong_adapter_gap_nats_per_token"] = {"mean": float(gap.mean()), "sem": float(gap.std() / math.sqrt(N)),
                                               "share_positive": float((gap > 0).float().mean())}
    out["nll_true_per_token"] = float((-right / ntok[true]).mean())
    out["distinct_predictions"] = int(pred.unique().numel())
    out["pred"] = pred.tolist()
    out["rank"] = ((x > x[torch.arange(N), true][:, None]).sum(1)).tolist()
    if tag:
        m = out["minus_null"]
        print(f"{tag:34s} n={N:4d}  top-1 {m['top1']:6.1%} ({m['hits']})  top-5 {m['top5']:6.1%}  raw {out['raw']['top1']:6.1%}  "
              f"centred {out['minus_mean']['top1']:6.1%}  parts " + " ".join(f"{k} {v['acc']:.0%}" for k, v in fa.items())
              + f"  gap {out['wrong_adapter_gap_nats_per_token']['mean']:+.3f}  distinct {out['distinct_predictions']}"
              + "  centred parts " + " ".join(f"{k} {v['acc']:.0%}" for k, v in out["parts_minus_mean"].items()), flush=True)
    return out


# ---------------------------------------------------------------- training

def load_ce(dev=None):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    f = hf_hub_download(P1.BASE, "transformer/diffusion_pytorch_model.safetensors")
    with safe_open(f, "pt") as st:
        return st.get_tensor("context_embedder.weight").float()               # (3072, 7680)


def side_mask(modules, sides):
    return None if sides == "all" else torch.tensor([A.side_of(m) == sides for m in modules])


def grouped(summary, cols):
    """Top-1 of one evaluation set within each group of its rows (v1's splits, recipes, kinds of phrase)."""
    rank, rank_c = np.array(summary["rank"]), np.array(summary["rank_minus_mean"])
    return {tag: {str(k): {"n": int((col == k).sum()), "top1": float((rank[col == k] == 0).mean()), "hits": int((rank[col == k] == 0).sum()),
                           "top1_minus_mean": float((rank_c[col == k] == 0).mean()), "hits_minus_mean": int((rank_c[col == k] == 0).sum())}
                  for k in sorted(set(col.tolist()))} for tag, col in cols.items()}


def run_train(args, lm, tok, data, ce, dev, autocast):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    modules, train = data["modules"], data["train"]
    M, r, W = train.fac.shape[1:]
    prompt = Prompt(tok, M * r)
    if args.lora_rank:
        from peft import LoraConfig, get_peft_model
        lm = get_peft_model(lm, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    reader = Reader(lm, M * r, W, args.mode, ce, args.coef, args.seed).to(dev)
    reader.slot.data = reader.slot.data.float()
    for p in reader.trainable():
        p.data = p.data.float()

    def weights():
        return {n: p.detach().cpu().clone() for n, p in reader.named_parameters() if p.requires_grad}
    if args.init:                                                             # start from a reader trained earlier
        sd = torch.load(args.init, map_location="cpu")
        assert set(sd) == set(weights()), "the saved reader has other weights than this configuration"
        reader.load_state_dict(sd, strict=False)
    slow = [p for n, p in reader.named_parameters() if p.requires_grad and "lora_" in n]
    fast = [p for n, p in reader.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW([{"params": slow, "lr": args.lr}, {"params": fast, "lr": args.lr_map}], weight_decay=0.01)
    pool = np.asarray(data.get("train_rows", np.arange(len(train))))          # rows of `train` that may be trained on
    n = min(args.n_train, len(pool)) if args.n_train else len(pool)
    order0 = pool[rng.permutation(len(pool))[:n]]
    labels = list(train.labels)
    if args.shuffle:                                                          # control: every adapter gets another adapter's phrase
        perm = rng.permutation(len(train))
        labels = [train.labels[i] for i in perm]
    reword = json.loads(args.relabel.read_text()) if args.relabel else {}     # phrase -> the same content in other wordings
    if reword:
        n_re = sum(labels[i] in reword for i in order0)
        print(f"relabel: {n_re} of {len(order0)} training adapters have other wordings; the original phrase is kept "
              f"with probability {args.relabel_keep}", flush=True)

    def worded(j, lrng):
        """The phrase an adapter is trained to give at this step. Its own generator, so the batches stay those of a run without --relabel."""
        alt = reword.get(labels[j])
        if not alt or lrng.random() < args.relabel_keep:
            return labels[j]
        return alt[int(lrng.integers(len(alt)))]
    keep = side_mask(modules, args.sides)
    patterns = data.get("patterns")
    tune = data.get("tune")                                                   # (trained adapters, rows): fine-tuning; `train` is then the replay set
    bt = max(1, round(args.batch * (1 - args.replay))) if tune else args.batch
    per = math.ceil((len(tune[1]) if tune else n) / bt)                       # steps per epoch
    steps = per * args.epochs
    if tune and args.tune_match:                                              # as many steps as --epochs passes over the whole training split
        steps = math.ceil(data["tune_full"] / bt) * args.epochs
    every = args.eval_every or args.eval_epochs * per                         # steps between evaluations; 0 = only at the end
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * steps))) * max(0.0, 1 - s / steps))
    print(f"train: {len(tune[1]) if tune else n} adapters, {steps} steps, {sum(p.numel() for p in slow) / 1e6:.1f}M reader weights, "
          f"{sum(p.numel() for p in fast) / 1e6:.1f}M map and slot weights, prefix {len(prompt.ids)} tokens"
          + (f", {bt} trained and {args.batch - bt} gradient adapters per step" if tune else ""), flush=True)
    tgen = torch.Generator()
    orders = {}

    def piece(ad, idx, srng, cut, step):
        B = len(idx)
        sign = torch.from_numpy(srng.choice([-1.0, 1.0], size=(B, M, r))).float()
        pat = None
        if cut and patterns is not None and args.mask_aug > 0:                # layer sets that real adapters have
            pick = srng.integers(len(patterns), size=B)
            use = torch.from_numpy(srng.random(B) < args.mask_aug)
            pat = torch.where(use[:, None], patterns[pick], torch.ones(B, M, dtype=torch.bool))
        rot = None
        if args.rot_aug:                                                      # Haar-random rotation per layer
            tgen.manual_seed(args.seed * 1000003 + step)
            q, rr = torch.linalg.qr(torch.randn(B, M, r, r, generator=tgen))
            rot = q * torch.sign(torch.diagonal(rr, dim1=-2, dim2=-1))[:, :, None, :]
        return slots(ad, idx, keep, sign, pat, rot)

    def draw(step):
        """The batch of a step depends only on the seed and the step, so a restarted run continues the same sequence."""
        ep, b = divmod(step, per)
        srng = np.random.default_rng([args.seed, 11, step])
        lrng = np.random.default_rng([args.seed, 13, step])
        if ep not in orders:
            orders.clear()
            orders[ep] = np.random.default_rng([args.seed, 7, ep]).permutation(len(tune[1]) if tune else n)
        o = orders[ep][b * bt:(b + 1) * bt]
        if not tune:
            idx = order0[o].tolist()
            labs = [worded(j, lrng) for j in idx]
            if reword and step < 2:
                print("relabel, step", step, [(labels[j], l) for j, l in zip(idx, labs)], flush=True)
            return piece(train, idx, srng, True, step), labs
        tad, trows = tune
        idx = trows[o].tolist()
        got, labs = [piece(tad, idx, srng, False, step)], [tad.labels[j] for j in idx]
        if args.batch > bt:
            g = order0[srng.integers(n, size=args.batch - bt)].tolist()
            got.append(piece(train, g, srng, True, step))
            labs += [worded(j, lrng) for j in g]
        return tuple(torch.cat(x) for x in zip(*got)), labs

    groups, sel = data.get("groups", {}), data.get("select")                 # sel = (evaluation set, row mask) a checkpoint is chosen on
    watch = [k for k in data.get("watch", []) if k in data["eval"]]
    step, log, curve, best, train_s = 0, [], [], None, 0.0
    args.out.mkdir(parents=True, exist_ok=True)
    ck = args.out / "ckpt.pt"
    if every and ck.exists():                                       # continue an interrupted run
        st = torch.load(ck, map_location="cpu")
        assert st["steps"] == steps, "the checkpoint belongs to another configuration"
        reader.load_state_dict(st["weights"], strict=False)
        opt.load_state_dict(st["opt"]), sched.load_state_dict(st["sched"])
        step, log, curve, best, train_s = st["step"], st["log"], st["curve"], st["best"], st["train_s"]
        print(f"resumed at step {step}", flush=True)

    def measure(names, at):
        reader.eval()
        entry, out = {"step": at, "epoch": at / per, "loss": float(np.mean(log[-100:])) if log else None, "sets": {}}, {}
        for name in names:
            ad, cl, ckeys = data["eval"][name]
            summ, sc, null = evaluate(reader, prompt, ad, cl, ckeys, dev, autocast, keep, args.eval_batch, f"[{at}] {name}")
            out[name] = (summ, sc, null)
            e = {"n": summ["n"], "raw": summ["raw"]["top1"], "centred": summ["minus_mean"]["top1"], "centred_top5": summ["minus_mean"]["top5"]}
            if name in groups:
                e["by"] = {tag: {k: [v["hits_minus_mean"], v["n"]] for k, v in g.items()}
                           for tag, g in grouped(summ, groups[name]).items() if tag != "recipe"}
            entry["sets"][name] = e
            if sel and name == sel[0]:
                entry["select"] = float((np.array(summ["rank_minus_mean"])[sel[1]] == 0).mean())
        reader.train()
        return entry, out

    def record(entry):
        nonlocal best
        curve.append(entry)
        with open(args.out / "curve.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        if "select" in entry and (best is None or entry["select"] > best["select"]):
            best = entry
            torch.save(weights(), args.out / "reader_best.pt")
        print(f"[{entry['step']}] chosen-on rows {entry.get('select')}  best so far step {best['step'] if best else None}", flush=True)

    t0, done = time.time(), 0
    reader.train()
    while step < steps:
        t1 = time.time()
        (vec, w, live), labs = draw(step)
        B = len(labs)
        ids, att, lab = prompt.batch(labs)
        reader.set(prompt.pos[None].expand(B, -1), vec, w, live)
        with autocast():
            out = reader.lm(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
        reader.clear()
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.trainable(), 1.0)
        opt.step()
        sched.step()
        step += 1
        done += 1
        log.append(float(out.loss))
        train_s += time.time() - t1
        if step == 1 or step % 25 == 0 or step == steps:
            print(f"step {step}/{steps}  epoch {(step - 1) // per + 1}  loss {np.mean(log[-25:]):.3f}  {(time.time() - t0) / done:.2f}s/step", flush=True)
        if every and step % every == 0 and step < steps:
            record(measure(watch, step)[0])
            torch.save({"weights": weights(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "steps": steps,
                        "log": log, "curve": curve, "best": best, "train_s": train_s}, args.out / "ckpt.tmp")
            (args.out / "ckpt.tmp").replace(ck)
            t0, done = time.time(), 0
    reader.eval()
    entry, out = measure(list(data["eval"]), steps)
    record(entry)
    res = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "n_train": len(tune[1]) if tune else n,
           "steps": steps, "train_minutes": train_s / 60, "loss_first": float(np.mean(log[:10])), "loss_last": float(np.mean(log[-10:])),
           "loss_curve": [float(np.mean(log[i:i + 25])) for i in range(0, len(log), 25)], "eval": {k: v[0] for k, v in out.items()},
           "curve": curve, "selected": best, "tune_concepts": data.get("tune_concepts"),
           "split": [str(x) for x in data["split"]] if "split" in data else None}      # per row of the trained sets, as this run labelled them
    for name, cols in groups.items():                                         # v1's own splits, training recipes and kinds of phrase
        if name in res["eval"]:
            res[name + "_by"] = grouped(res["eval"][name], cols)
            for tag, g in res[name + "_by"].items():
                print(name, "by", tag + ":", json.dumps(g), flush=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(args.out / "scores.npz", **{f"{k}|{kk}": v.numpy().astype(np.float32) for k, (_, sc, null) in out.items()
                                                    for kk, v in (("score", sc), ("null", null))})
    if args.save:
        torch.save(weights(), args.out / "reader.pt")
    ck.unlink(missing_ok=True)
    return res, reader, prompt


def recipe_of(name):
    import re
    m = re.search(r"_(attn_only|attn_mlp|wide)$", name)
    return m.group(1) if m else name.split("__")[0]


def load_data(args):
    big = args.big
    lists = {n: json.loads((args.concepts / f"{n}.json").read_text())
             for n in ("heldout_seen", "heldout_family", "v1") + (() if big else ("train",))}

    def cut(ad):                                                              # --eval-limit: a fixed random subset, for quick tests
        if not args.eval_limit or len(ad) <= args.eval_limit:
            return ad
        return ad.take(sorted(np.random.default_rng(0).choice(len(ad), args.eval_limit, replace=False).tolist()))
    data = {"eval": {}, "groups": {}}
    if big:                                                                   # the large set, packed by build_big.py
        ix = json.loads((big / "index.json").read_text())
        N, M, r, W = ix["shape"]
        modules = ix["modules"]
        train = Adapters(ix["keys"], ix["labels"], Rows(big / "fac.f16", np.float16, (N, M, r, W)),
                         torch.from_numpy(np.fromfile(big / "s.f32", np.float32).reshape(N, M, r)))
        banned = {c["label"] for rows in lists.values() for c in rows}        # no evaluation phrase is a training phrase
        free = sorted(set(train.labels) - banned)
        held = set(np.random.default_rng(20261202).choice(free, 150, replace=False).tolist())   # the same 150 for every seed
        first = {}
        for i, l in enumerate(train.labels):
            first.setdefault(l, i)
        data["train_rows"] = np.array([i for i, l in enumerate(train.labels) if l not in banned and l not in held])
        hb = train.take(sorted(first[l] for l in held))
        data["eval"]["heldout_big_gradient"] = (cut(hb), hb.labels, hb.keys)
        print(f"large set: {N} adapters, {len(data['train_rows'])} trained on, {sum(l in banned for l in train.labels)} dropped for sharing "
              f"a phrase with an evaluation set, {sum(l in held for l in train.labels)} held out with their 150 phrases", flush=True)
    else:
        modules = json.loads((args.grad / "train" / "meta.json").read_text())["modules"]
        train = load_gradient(args.grad / "train", args.recipe, lists["train"])
    data.update(modules=modules, train=train)
    split_of = A.load_split()
    fam = {}
    for nme, sp in split_of.items():
        fam.setdefault(A.concept_of(nme), set()).add(sp)
    for n in ("heldout_seen", "heldout_family", "v1"):
        d = args.grad_v1 if (n == "v1" and args.grad_v1) else (args.grad / n if args.grad else None)
        if d is None:
            continue
        assert json.loads((d / "meta.json").read_text())["modules"] == modules, f"{d} has other layers"
        ad = cut(load_gradient(d, args.recipe, lists[n]))
        name = {"v1": "v1_gradient"}.get(n, n + "_gradient")
        data["eval"][name] = (ad, [c["label"] for c in lists[n]], [c["key"] for c in lists[n]])
        if n == "v1":                                                         # concepts whose family v1 held out, and so does the large set
            data["groups"][name] = {"concept_split": np.array(["unseen_family" if fam.get(k) == {"heldout_family"} else "seen_family" for k in ad.keys])}
    v1_label = {c["key"]: c["label"] for c in lists["v1"]}
    v1_cand = ([c["label"] for c in lists["v1"]], [c["key"] for c in lists["v1"]])
    if args.factors and any(Path(args.factors).glob("*.npz")):
        tr = load_trained(args.factors, modules, v1_label, train_rank := train.fac.shape[2])
        tr = tr.take([i for i, nme in enumerate(tr.names) if nme in split_of])
        pats, counts = torch.unique(tr.present, dim=0, return_counts=True)
        data["patterns"] = pats
        print("trained adapters:", len(tr), "layer sets:", [(int(p.sum()), int(c)) for p, c in zip(pats, counts)], flush=True)
        tr = cut(tr)
        data["eval"]["v1_trained"] = (tr, *v1_cand)
        data["split"] = np.array([split_of[nme] for nme in tr.names], dtype=object)
        data["recipe"] = np.array([recipe_of(nme) for nme in tr.names], dtype=object)
        cols = {"split": data["split"], "recipe": data["recipe"],     # v1's 22 hand-written concepts have short phrases with no palette or medium
                "kind": np.array(["grammar" if k.startswith("gen_") else "curated" for k in tr.keys], dtype=object)}
        data["groups"]["v1_trained"] = cols
        if args.factors_ba and any(Path(args.factors_ba).glob("*.npz")):     # the same adapters read through B A
            tp = load_trained(args.factors_ba, modules, v1_label, train_rank)
            tp = cut(tp.take([i for i, nme in enumerate(tp.names) if nme in split_of]))
            assert tp.names == tr.names, "the two factor sets differ"
            data["eval"]["v1_trained_product"] = (tp, *v1_cand)
            data["groups"]["v1_trained_product"] = cols
        if "v1_gradient" in data["eval"]:
            g = data["eval"]["v1_gradient"]
            for p, c in zip(pats, counts):                                    # gradient adapters cut to a real adapter's layers
                if int(c) >= 50:
                    data["eval"][f"v1_gradient@{int(p.sum())}layers"] = (g[0].masked(p), g[1], g[2])
    main = "v1_trained_product" if "v1_trained_product" in data["eval"] else "v1_trained"
    data["watch"] = [k for k in (main, "v1_gradient", "heldout_big_gradient") if k in data["eval"]]
    if main in data["eval"]:                                                  # checkpoints are chosen on v1's own training split
        data["select"] = (main, data["split"] == "train")
    if args.tune:                                                             # fine-tune on v1's training split, read through B A
        assert main == "v1_trained_product", "fine-tuning reads the trained adapters through B A"
        tp, g, split = data["eval"][main][0], np.random.default_rng(args.tune_order), data["split"].copy()
        con = g.permutation(sorted({tp.keys[i] for i in np.flatnonzero(split == "train")})).tolist()
        dev_con = set(con[:args.tune_holdout])                                # concepts kept out of fine-tuning, to choose settings on
        for i, k in enumerate(tp.keys):
            if k in dev_con:
                split[i] = "dev_concept"
        pool, rows, used = np.flatnonzero(split == "train"), [], set()
        for c in con[args.tune_holdout:]:                                     # whole concepts, in a fixed order: a smaller subset is the
            if args.tune > 0 and len(rows) >= args.tune:                      # first concepts of a larger one
                break
            rows += [int(i) for i in pool if tp.keys[i] == c]
            used.add(c)
        rows = np.array(rows)
        for i, k in enumerate(tp.keys):                                       # adapters of training-split concepts this run never sees
            if k not in used and k not in dev_con and split[i] in ("train", "heldout_adapter"):
                split[i] = "unused_concept" if split[i] == "train" else "heldout_adapter_unused_concept"
        data["tune"], data["tune_full"], data["tune_concepts"] = (tp, rows), len(pool), len(used)
        data["split"] = split
        for nm in ("v1_trained", "v1_trained_product"):
            data["groups"][nm] = dict(data["groups"][nm], split=split)
        data["eval"] = {k: v for k, v in data["eval"].items() if k in (main, "v1_gradient", "heldout_big_gradient")}
        data["watch"] = [k for k in (main, "v1_gradient") if k in data["eval"]]
        data["select"] = (main, split == "dev_concept") if dev_con else None
        print(f"fine-tuning on {len(rows)} trained adapters of {len({tp.keys[i] for i in rows})} concepts; "
              f"{len(dev_con)} concepts ({int((split == 'dev_concept').sum())} adapters) kept out", flush=True)
    return data


def phase_train(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(P1.BASE, subfolder="tokenizer")
    lm = AutoModelForCausalLM.from_pretrained(P1.BASE, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(dev)
    lm.requires_grad_(False)
    data = load_data(args)
    ce = load_ce() if args.mode != "learned_rand" else None
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    run_train(args, lm, tok, data, ce, dev, autocast)


# ---------------------------------------------------------------- probe baseline

def sketch(ad, R, sides_keep=None, pattern=None):
    """Sign-free fixed features: energy of each layer's weighted directions along fixed random directions."""
    out = []
    for i in range(0, len(ad), 256):
        idx = list(range(i, min(i + 256, len(ad))))
        vec, w, live = slots(ad, idx, sides_keep, None, pattern)
        B = len(idx)
        M = ad.fac.shape[1]
        v = vec.view(B, M, -1, vec.shape[-1])
        e = torch.einsum("bmrw,mkw->bmrk", v, R) ** 2
        out.append((e * (w.view(B, M, -1) ** 2)[..., None]).sum(2).reshape(B, -1))
    return torch.cat(out).numpy()


def _layer_norm(X, M):
    Z = X.reshape(len(X), M, -1)
    return (Z / Z.sum(-1, keepdims=True).clip(1e-30)).reshape(len(X), -1)


def phase_probe(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    data = load_data(args)
    train, modules = data["train"], data["modules"]
    M, r, W = train.fac.shape[1:]
    g = torch.Generator().manual_seed(0)
    R = F.normalize(torch.randn(M, args.sketch, W, generator=g), dim=-1)
    keep = side_mask(modules, args.sides)
    pats = data.get("patterns")
    rng = np.random.default_rng(0)
    Xs, ys = [sketch(train, R, keep)], [train.keys]
    if pats is not None:                                                      # the same adapters cut to each real layer set
        for p in pats:
            Xs.append(sketch(train, R, keep, p[None]))
            ys.append(train.keys)
    X, keys = np.concatenate(Xs), sum(ys, [])
    if args.layer_norm:                                                       # each layer's features sum to one
        X = _layer_norm(X, M)
    sc = StandardScaler().fit(X)
    res = {"sketch": args.sketch, "n_train": len(train), "eval": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    clf = {}
    for i, part in enumerate(("head", "medium", "palette")):
        y = np.array([parts_of(k)[i] for k in keys])
        clf[part] = LogisticRegression(max_iter=300, C=args.C).fit(sc.transform(X), y)
    for name, (ad, cl, ck) in data["eval"].items():
        Xe = sketch(ad, R, keep)
        if args.layer_norm:
            Xe = _layer_norm(Xe, M)
        if args.domain_norm:                                                  # each evaluation set standardized by its own statistics
            Xe = (Xe - Xe.mean(0)) / Xe.std(0).clip(1e-12) * (Xe.std(0) > 0)
        else:
            Xe = sc.transform(Xe)
        logp = np.zeros((len(ad), len(ck)))
        for i, part in enumerate(("head", "medium", "palette")):
            lp = np.log(clf[part].predict_proba(Xe).clip(1e-12))
            col = {c: j for j, c in enumerate(clf[part].classes_)}
            for c, k in enumerate(ck):
                p = parts_of(k)
                logp[:, c] += lp[:, col[p[i]]] if p and p[i] in col else -50.0
        at = {k: i for i, k in enumerate(ck)}
        true = torch.tensor([at[k] for k in ad.keys])
        s = torch.from_numpy(logp).float()
        res["eval"][name] = summarize(s, torch.zeros(len(ck)), true, [[0]] * len(ck), ck, "probe " + name)
        direct = {}
        for i, part in enumerate(("head", "medium", "palette")):               # each part read on its own, with and
            lp = np.log(clf[part].predict_proba(Xe).clip(1e-12))                # without the mean over this set removed
            cls = list(clf[part].classes_)
            tp = [parts_of(k)[i] if parts_of(k) else None for k in ad.keys]
            rows = [j for j, t in enumerate(tp) if t in cls]
            if rows:
                y = np.array([cls.index(tp[j]) for j in rows])
                direct[part] = {"n": len(rows), "classes": len(cls), "raw": float((lp[rows].argmax(1) == y).mean()),
                                "minus_mean": float(((lp - lp.mean(0))[rows].argmax(1) == y).mean())}
        res["eval"][name]["parts_direct"] = direct
        print("   each part alone (seen classes): " + "  ".join(f"{k} raw {v['raw']:.0%} centred {v['minus_mean']:.0%} of {v['classes']} n={v['n']}" for k, v in direct.items()), flush=True)
        if name == "v1_trained" and "split" in data:
            rc = np.array(res["eval"][name]["rank_minus_mean"])
            res["v1_trained_by_split_minus_mean"] = {k: {"n": int((data["split"] == k).sum()), "hits": int((rc[data["split"] == k] == 0).sum())} for k in sorted(set(data["split"]))}
            res["v1_trained_by_recipe_minus_mean"] = {k: {"n": int((data["recipe"] == k).sum()), "hits": int((rc[data["recipe"] == k] == 0).sum())} for k in sorted(set(data["recipe"]))}
            print("   centred, by split:", res["v1_trained_by_split_minus_mean"], " by recipe:", res["v1_trained_by_recipe_minus_mean"], flush=True)
        np.save(args.out / f"scores_{name.replace('@', '_')}.npy", logp.astype(np.float32)) if args.out.exists() else None
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- offline test

def phase_shape_test(args):
    """Tiny random reader: the cached scoring equals a plain forward pass, the injection changes the
    scores, absent layers are not injected, and a few steps of training lower the loss."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(P1.BASE, subfolder="tokenizer")
    cfg = AutoConfig.from_pretrained(P1.BASE, subfolder="text_encoder")
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads = 48, 96, 28, 4
    cfg.num_key_value_heads, cfg.head_dim = 2, 12
    cfg.layer_types = cfg.layer_types[:28] if getattr(cfg, "layer_types", None) else None
    lm = AutoModelForCausalLM.from_config(cfg).float()
    lm.requires_grad_(False)
    dev = torch.device("cpu")
    import contextlib
    autocast = contextlib.nullcontext
    M, r, W, N = 6, 2, 40, 24
    g = torch.Generator().manual_seed(1)
    mods = ["double_blocks.0.img_attn.qkv", "double_blocks.0.img_attn.proj", "double_blocks.0.txt_mlp.0",
            "double_blocks.0.txt_mlp.2", "single_blocks.0.linear1", "single_blocks.0.linear2"]
    proto = F.normalize(torch.randn(4, M, r, W, generator=g), dim=-1)
    lab = ["a cool indigo fox", "a warm ochre teapot", "a sepia violin", "a dusty slate train"]
    keys = [f"gen_style__h{i}__m{i % 2}__p{i}" for i in range(4)]
    cls = torch.arange(N) % 4
    fac = F.normalize(proto[cls] + 0.05 * torch.randn(N, M, r, W, generator=g), dim=-1).half()
    s = torch.rand(N, M, r, generator=g) + 0.5
    ad = Adapters([keys[c] for c in cls], [lab[c] for c in cls], fac, s)
    ce = torch.randn(W, 3 * 48, generator=g)
    prompt = Prompt(tok, M * r)
    for mode in ("learned_ce", "ce_frozen", "learned_rand"):
        rd = Reader(lm, M * r, W, mode, ce, 1.0)
        rd.slot.data.normal_(0, 0.5)
        cand = [prompt.target(l) for l in lab]
        vec, w, live = slots(ad, [0, 1, 2])
        got = score_candidates(rd, prompt, vec, w, live, cand, dev, autocast)
        # the same numbers from a plain forward pass over prefix + candidate
        ids, att, lb = prompt.batch(lab)
        for b in range(3):
            rd.set(prompt.pos[None].expand(4, -1), vec[b:b + 1].expand(4, -1, -1), w[b:b + 1].expand(4, -1), live[b:b + 1].expand(4, -1))
            lp = F.log_softmax(rd.lm(input_ids=ids, attention_mask=att).logits.float(), -1)
            rd.clear()
            want = torch.stack([sum(lp[c, len(prompt.ids) - 1 + i, t] for i, t in enumerate(cand[c])) for c in range(4)])
            assert torch.allclose(got[b], want, atol=2e-3), (mode, got[b], want)
        none = score_candidates(rd, prompt, vec, w * 0, live & False, cand, dev, autocast)
        assert (got - none).abs().max() > 1e-3, mode                         # the directions reach the output
        assert torch.allclose(none[0], none[1], atol=1e-4)                   # and nothing leaks without them
        gone = Adapters(ad.keys, ad.labels, ad.fac, ad.s, torch.zeros(N, M, dtype=torch.bool))
        v0, w0, l0 = slots(gone, [0, 1, 2])
        assert torch.allclose(score_candidates(rd, prompt, v0, w0, l0, cand, dev, autocast), none, atol=1e-4)
        for h in rd.hooks:
            h.remove()
    read = side_mask(mods, "read")
    assert read.tolist() == [True, False, True, False, True, False]
    v, w, live = slots(ad, [0], read)
    assert live.view(M, r)[1].sum() == 0 and live.view(M, r)[0].all()
    # a few steps on a separable toy set must lower the loss and beat chance
    for p in lm.parameters():
        p.requires_grad_(True)
    args.seed, args.lora_rank, args.mode, args.coef, args.lr, args.lr_map = 0, 0, "learned_rand", 1.0, 2e-3, 2e-3
    args.n_train, args.shuffle, args.sides, args.mask_aug, args.batch, args.epochs, args.eval_batch, args.save = 0, False, "all", 0.5, 8, 6, 4, False
    args.rot_aug = True
    v1, w1, l1 = slots(ad, [0, 1])
    q = torch.linalg.qr(torch.randn(2, M, r, r, generator=g))[0]
    v2 = slots(ad, [0, 1], rot=q)[0].view(2, M, r, W)
    v1 = v1.view(2, M, r, W)
    assert torch.allclose(v2.transpose(2, 3) @ v2, v1.transpose(2, 3) @ v1, atol=1e-3)      # same subspace projector
    assert not torch.allclose(v2, v1, atol=1e-2)
    data = {"modules": mods, "train": ad, "patterns": torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool),
            "eval": {"toy": (ad.take(range(8)), lab, keys)}}
    res, rd, _ = run_train(args, lm, tok, data, None, dev, autocast)
    assert res["loss_last"] < res["loss_first"], (res["loss_first"], res["loss_last"])
    assert res["eval"]["toy"]["minus_mean"]["top1"] >= 0.5, res["eval"]["toy"]["minus_mean"]     # chance is 0.25
    assert set(res["eval"]["toy"]["parts"]) == {"head", "medium", "palette"}
    # fine-tuning path: start from saved weights, half of each batch from the replay set, evaluate as it trains
    for h in rd.hooks:
        h.remove()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({n: p.detach().clone() for n, p in rd.named_parameters() if p.requires_grad}, args.out / "toy.pt")
    args.init, args.epochs, args.eval_every, args.replay, args.lr, args.lr_map = args.out / "toy.pt", 2, 2, 0.5, 2e-4, 2e-4
    data.update(tune=(ad, np.arange(12, 24)), watch=["toy"], select=("toy", np.arange(8) < 4))
    res2, rd2, _ = run_train(args, lm, tok, data, None, dev, autocast)
    assert res2["n_train"] == 12 and res2["steps"] == 6 and [c["step"] for c in res2["curve"]] == [2, 4, 6], res2["curve"]
    assert res2["selected"] is not None and (args.out / "reader_best.pt").exists() and not (args.out / "ckpt.pt").exists()
    assert res2["eval"]["toy"]["minus_mean"]["top1"] >= 0.5
    print("shape test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["train", "probe", "shape-test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grad", type=Path, help="directory with train/, heldout_seen/, heldout_family/, v1/ from s1_adapters.py")
    ap.add_argument("--concepts", type=Path, help="directory of concept lists from s1_adapters.py concepts")
    ap.add_argument("--factors", type=Path, help="v1 trained adapters' factor files (evaluation only)")
    ap.add_argument("--factors-ba", type=Path, help="the same adapters' singular directions of B A, as a second evaluation set")
    ap.add_argument("--recipe", default="main")
    ap.add_argument("--mode", default="learned_ce", choices=["learned_ce", "learned_rand", "ce_frozen"])
    ap.add_argument("--sides", default="all", choices=["all", "read", "write"])
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true", help="control: phrases permuted across training adapters")
    ap.add_argument("--mask-aug", type=float, default=0.5, help="share of training rows cut to a real adapter's layer set")
    ap.add_argument("--coef", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-map", type=float, default=1e-3)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--sketch", type=int, default=24)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--rot-aug", action="store_true", help="train: random rotation of each layer's kept directions, equal weights")
    ap.add_argument("--equal-weights", action="store_true", help="every kept direction gets weight 1, in training and evaluation")
    ap.add_argument("--domain-norm", action="store_true", help="probe: standardize each evaluation set by its own statistics")
    ap.add_argument("--layer-norm", action="store_true", help="probe: each layer's features sum to one")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--relabel", type=Path, help="JSON, training phrase -> list of other wordings of it; evaluation phrases are unchanged")
    ap.add_argument("--relabel-keep", type=float, default=0.25, help="with --relabel: probability that a training step uses the original phrase")
    ap.add_argument("--big", type=Path, help="the large gradient set packed into one array (index.json, fac.f16, s.f32); replaces --grad/train")
    ap.add_argument("--grad-v1", type=Path, help="gradient adapters of v1's concepts made with the large set's recipe")
    ap.add_argument("--eval-every", type=int, default=0, help="steps between evaluations; each one also writes a checkpoint the run resumes from")
    ap.add_argument("--eval-epochs", type=int, default=0, help="the same, counted in epochs")
    ap.add_argument("--eval-limit", type=int, default=0, help="quick tests: at most this many adapters per evaluation set")
    ap.add_argument("--init", type=Path, help="reader.pt of an earlier run to start from")
    ap.add_argument("--tune", type=int, default=0, help="fine-tune on this many of v1's training-split adapters read through B A (-1: all)")
    ap.add_argument("--tune-holdout", type=int, default=0, help="fine-tuning: concepts of v1's training split kept out, to choose settings on")
    ap.add_argument("--tune-order", type=int, default=0, help="fine-tuning: seed of the order in which concepts enter the subsets")
    ap.add_argument("--tune-match", action="store_true", help="fine-tuning on a subset: as many steps as on the whole training split")
    ap.add_argument("--replay", type=float, default=0.5, help="fine-tuning: share of each batch drawn from the gradient set")
    args = ap.parse_args()
    global EQUAL
    EQUAL = bool(args.equal_weights or args.rot_aug)
    if args.phase == "shape-test":
        torch.set_num_threads(4)
        return phase_shape_test(args)
    if args.phase == "probe":
        return phase_probe(args)
    phase_train(args)


if __name__ == "__main__":
    main()
