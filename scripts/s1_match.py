"""S1 gap test: do gradient adapters resemble trained LoRAs of the same concept? (no training)

S3 will train a reader on gradient adapters and test it on trained LoRAs. This asks the question
that decides whether that can work, without a reader. For each of v1's 150 concepts a gradient
adapter is made from the concept's own prompts, and every trained adapter is matched against the
150 by the share of each gradient adapter's directions lying in the trained adapter's subspace.
The scorer is S0's (`s0_alignment.py`), unchanged: a gradient adapter's kept directions stand where
S0 had the base model's principal directions.

Gradient adapters, per concept (images from the 4-step model, as in `s1_pilot.py`):
  caption    empty (the pilot's recipe) | the bare subject (what v1's captions kept)
  summed     one image at one noise level | 4 noise levels | 3 subjects | both | both, lower noise
Trained adapters, per layer:
  raw        singular directions of the factor facing the residual stream (as S0 read them)
  product    singular directions of B A on that side

  python s1_match.py factors    --work W --raw DIR          # CPU; DIR holds the .safetensors files
  python s1_match.py render     --work W --prompts P.json   # GPU: prompt embeddings, then images
  python s1_match.py generate   --work W --prompts P.json   # GPU: gradients (--shard i/n per card)
  python s1_match.py match      --work W --out results/s1_match
  python s1_match.py shape-test --work TMP                  # offline, tiny random model
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import s0_alignment as A
import s1_pilot as P1

FIXED = ("pcs", "weighted", "all", True)      # fixed before any trained adapter was matched
PRIMARY = ("empty/one_s0", "raw")             # the pilot's recipe; trained adapters as S0 read them
MODES = ("empty", "subject")
REPS = {"raw": "factors", "product": "factors_ba"}


def variant_items(S, strata, reps=1, extra=False):
    """Which (subject, draw) gradients each recipe sums. Draw 0 is one noise level drawn uniformly,
    as in the pilot; draws 1..strata take one level from each equal slice of the range, and with
    reps > 1 draws strata+1..2*strata repeat the slices with fresh noise, and so on.

    The extra recipes (added after the first results, to find which draws carry the match and what a
    cheaper recipe loses): kN is slice N alone, _s0 one subject, _subj every subject, _x2 two repeats."""
    v = {f"one_s{j}": [(j, 0)] for j in range(min(S, 3))}
    v["sum_noise"] = [(0, k) for k in range(1, strata + 1)]
    v["sum_subjects"] = [(j, 0) for j in range(S)]
    v["sum_all"] = [(j, k) for j in range(S) for k in range(1, strata + 1)]
    v["sum_low"] = [(j, k) for j in range(S) for k in range(1, strata)]
    if extra:
        for k in range(1, strata + 1):
            v[f"k{k}_s0"] = [(0, k)]
            v[f"k{k}_subj"] = [(j, k) for j in range(S)]
        v["k12_subj"] = [(j, k) for j in range(S) for k in (1, 2)]
        v["k23_subj"] = [(j, k) for j in range(S) for k in (2, 3)]
        v["low_s0"] = [(0, k) for k in range(1, strata)]
        v["low_s01"] = [(j, k) for j in range(min(S, 2)) for k in range(1, strata)]
        if reps > 1:
            v["sum_low_b"] = [(j, k + strata) for j in range(S) for k in range(1, strata)]
            v["sum_low_x2"] = v["sum_low"] + v["sum_low_b"]
            v["k1_subj_x2"] = [(j, 1 + r * strata) for j in range(S) for r in range(2)]
            v["k12_subj_x2"] = [(j, k + r * strata) for j in range(S) for r in range(2) for k in (1, 2)]
    return {n: its for n, its in v.items() if all(k <= strata * reps for _, k in its)}


# ---------------------------------------------------------------- trained adapters

def facing_factors(a, b, side):
    """a = lora_A (r, d_in), b = lora_B (d_out, r), float64. Returns the residual-facing factor and
    the residual-facing factor of B A with the other side orthonormalized, both (width, r)."""
    if side == "read":
        return a.T, (np.linalg.qr(b)[1] @ a).T            # B A = Q (R A): right vectors are R A's
    return b, b @ np.linalg.qr(a.T)[1].T                  # B A = (B R^T) Q^T: left vectors are B R^T's


def one_adapter(job):
    path, outs, width = job
    from safetensors.numpy import load_file
    t = load_file(str(path))
    mods = sorted({re.match(r"^diffusion_model\.(.+)\.lora_[AB]\.weight$", k).group(1) for k in t})
    arrays = ({}, {})
    for mod in mods:
        a = t[f"diffusion_model.{mod}.lora_A.weight"].astype(np.float64)
        b = t[f"diffusion_model.{mod}.lora_B.weight"].astype(np.float64)
        assert a.shape[0] == b.shape[1] and np.isfinite(a).all() and np.isfinite(b).all(), (path.name, mod)
        for arr, m in zip(arrays, facing_factors(a, b, A.side_of(mod))):
            assert m.shape[0] == width > m.shape[1], (path.name, mod, m.shape)
            u, s, _ = np.linalg.svd(m, full_matrices=False)
            arr[mod + "|U"], arr[mod + "|s"] = u[:, :A.K_KEEP].astype(np.float16), s.astype(np.float32)
    for arr, out in zip(arrays, outs):
        tmp = out / (path.stem + ".tmp.npz")
        np.savez(tmp, **arr)
        os.replace(tmp, out / (path.stem + ".npz"))
    return path.stem


def phase_factors(args):
    outs = [args.work / d for d in REPS.values()]
    for o in outs:
        o.mkdir(parents=True, exist_ok=True)
    jobs = [(f, outs, args.width) for f in sorted(args.raw.glob("*.safetensors"))
            if A.concept_of(f.stem) and not all((o / (f.stem + ".npz")).exists() for o in outs)]
    print(len(jobs), "adapters to factor", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.threads) as ex:
        for i, _ in enumerate(ex.map(one_adapter, jobs)):
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print("factors:", len(list(outs[0].glob("*.npz"))), "adapters")


# ---------------------------------------------------------------- gradient adapters

def render_all(args, prompts, encode, load_render, dev, dt):
    """Stage 1, with the text encoder and the 4-step model on the card one after the other: prompt
    embeddings, then one rendered image per (concept, subject). -> W/latents.pt"""
    concepts = prompts["concepts"][:args.limit] if args.limit else prompts["concepts"]
    S = len(prompts["neg"])
    out = {"keys": [c["key"] for c in concepts], "emb_empty": encode([""]).float().cpu(),
           "emb_subject": encode(prompts["neg"]).float().cpu()}
    embs = [encode(c["pos"]).to(dt).cpu() for c in concepts]
    rend, sched = load_render()
    n_img, C = (args.resolution // 16) ** 2, rend.config.in_channels
    x0, t0 = [], time.time()
    for ci, e in enumerate(embs):
        noise = torch.stack([torch.randn(n_img, C, generator=torch.Generator().manual_seed(1_000_003 * (ci * S + j + 1)))
                             for j in range(S)]).to(dev, dt)
        x0.append(P1.render(rend, sched, e.to(dev), noise, args.render_steps).float().cpu())
        assert torch.isfinite(x0[-1]).all(), concepts[ci]["key"]
        if ci % 25 == 0:
            print(f"rendered {ci + 1}/{len(embs)}  {time.time() - t0:.0f}s", flush=True)
    out["x0"] = torch.stack(x0)                                              # (concepts, S, n_img, C)
    torch.save(out, args.work / "latents.pt")
    return out, rend


def generate(args, prompts, base, lat, dev):
    """Stage 2, with only the base model on the card: gradients, their factors, and the sums."""
    table = P1.grad_table(base)
    modules = list(table)
    tape = P1.Tape(table)
    gdt = next(base.parameters()).dtype
    n_img, C = lat["x0"].shape[2:]
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    levels = [float(x) for x in args.sigmas.split(",")] if args.sigmas else None
    S, K = len(prompts["neg"]), len(levels) if levels else args.strata * args.reps + 1
    modes = [m for m in MODES if m in args.modes.split(",")]
    assert not args.pieces or modes == ["empty"], "pieces are stored for the empty caption only"
    emb = {"empty": lat["emb_empty"].to(dev, gdt), "subject": lat["emb_subject"].to(dev, gdt)}
    items = {} if args.pieces else variant_items(S, args.strata, args.reps, args.extra)
    assert args.pieces or not levels, "fixed noise levels are for stored passes; recipes are composed afterwards"
    out = args.work / args.grad
    out.mkdir(parents=True, exist_ok=True)
    (args.work / f"{args.grad}_meta.json").write_text(json.dumps({
        "modules": modules, "side": {m: table[m][2] for m in modules}, "stream": {m: table[m][1] for m in modules},
        "width": base.inner_dim, "variants": [f"{mo}/{v}" for mo in modes for v in items], "items": items,
        "rank": args.rank, "rank_keep": args.rank_keep, "strata": args.strata, "reps": args.reps, "subjects": prompts["neg"],
        "levels": levels, "pieces": bool(args.pieces),
        "render_steps": args.render_steps, "grad_dtype": str(gdt), "base": P1.BASE, "render": P1.RENDER}))
    concepts = prompts["concepts"][:args.limit] if args.limit else prompts["concepts"]
    assert lat["keys"] == [c["key"] for c in concepts], "latents were rendered for other concepts"
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    t0, done = time.time(), 0
    for ci, c in enumerate(concepts):
        f = out / f"{c['key']}.pt"
        if f.exists() or ci % n_shards != shard:
            continue
        ids = [ci * S + j for j in range(S)]
        x0 = lat["x0"][ci].to(dev, gdt)
        sigma, eps = torch.zeros(S, K), []
        for k in range(K):
            gs = [torch.Generator().manual_seed(7_000_001 * (i + 1) + k) for i in ids]
            u = torch.stack([torch.rand(1, generator=g) for g in gs]).squeeze(1)
            sigma[:, k] = levels[k] if levels else 0.02 + 0.96 * (u if k == 0 else ((k - 1) % args.strata + u) / args.strata)
            eps.append(torch.stack([torch.randn(n_img, C, generator=g) for g in gs]))
        rec = {"sigma": sigma, "loss": {}}
        for mode in modes:
            pieces, loss = {m: {} for m in modules}, torch.zeros(S, K)
            for k in range(K):
                for b in range(0, S, args.batch):
                    sl = slice(b, b + args.batch)
                    cap, l = P1.gradient_pass(base, tape, table, x0[sl], emb[mode][sl] if mode == "subject" else emb[mode],
                                              sigma[sl, k].to(dev), eps[k][sl].to(dev, gdt))
                    loss[sl, k] = l.float().cpu()
                    for m in modules:
                        X, D = cap.pop(m)
                        U, s, V = P1.low_rank(X, D, args.rank_keep, gen, iters=args.iters)
                        for n, j in enumerate(range(S)[sl]):
                            pieces[m][(j, k)] = (U[n:n + 1], s[n:n + 1], V[n:n + 1])
                        del X, D
            for name, its in items.items():
                fac, sv = [], []
                for m in modules:
                    parts = [pieces[m][it] for it in its]
                    u, s, v = parts[0] if len(parts) == 1 else P1.merge(parts, args.rank)
                    fac.append(P1.facing(u, v, table[m][2], args.rank)[0])
                    sv.append(s[0, :args.rank])
                fac = torch.stack(fac).to(torch.float16).cpu()                     # (M, r, width)
                assert torch.isfinite(fac.float()).all(), (c["key"], mode, name)
                rec[f"{mode}/{name}"] = {"fac": fac, "s": torch.stack(sv).float().cpu()}
            rec["loss"][mode] = loss
            if args.pieces:                    # every pass, (subject, level) in row order, for compose
                order = [(j, k) for j in range(S) for k in range(K)]
                rec["order"] = order
                rec["pieces"] = {m: tuple(torch.cat([pieces[m][it][i] for it in order]).to(dt_).cpu()
                                          for i, dt_ in enumerate((torch.float16, torch.float32, torch.float16)))
                                 for m in modules}
            del pieces
        tmp = f.with_suffix(".tmp")
        torch.save(rec, tmp)
        tmp.rename(f)
        done += 1
        if done <= 3 or done % 10 == 0:
            el = time.time() - t0
            print(f"concept {ci + 1}/{len(concepts)}  {el / done:.1f}s each  eta {el / done * (len(concepts) - ci - 1) / 60:.0f} min  "
                  + "  ".join(f"loss {mo} {float(l.mean()):.3f}" for mo, l in rec["loss"].items()), flush=True)
    tape.close()


def recipe_table(S, K):
    """Recipes over stored passes: name -> (list of (subject, level), unit-norm passes, sum of
    squares in place of the sum, directions kept). Fixed before the passes were made."""
    mid = K // 2
    t = {}
    for k in range(K):
        t[f"L{k}_n1"] = [(0, k)]
        t[f"L{k}_n1b"] = [(1, k)]
        for n in (2, 3, 4, 6):
            if n <= S:
                t[f"L{k}_n{n}"] = [(j, k) for j in range(n)]
        if S >= 6:
            t[f"L{k}_n3b"] = [(j, k) for j in (3, 4, 5)]
    t["one_image_all_levels"] = [(0, k) for k in range(K)]
    t["spread3"] = [(j, (mid - 1 + j) % K) for j in range(min(S, 3))]
    t["spread6"] = [(j, (j + 1) % K if j < K else mid) for j in range(S)]
    t["mid2_all_images"] = [(j, k) for j in range(S) for k in (mid - 1, mid)]
    t["all_levels_n3"] = [(j, k) for j in range(min(S, 3)) for k in range(K)]
    t["all"] = [(j, k) for j in range(S) for k in range(K)]
    out = {n: (its, False, False, 0) for n, its in t.items()}
    for n in (f"L{mid}_n3", f"L{mid}_n6", "spread6", "all"):
        if n in t:
            out[n + "_unit"] = (t[n], True, False, 0)
    for n in (f"L{mid}_n3", f"L{mid}_n6", "all"):
        if n in t:
            out[n + "_squares"] = (t[n], False, True, 0)
    for n in (f"L{mid}_n3", f"L{mid}_n6"):
        if n in t:
            out[n + "_r4"] = (t[n], False, False, 4)
    return out


def recipe_table_b(S, K):
    """Second table, added after the first one put its best level at the top of the grid and was
    still rising at six images: higher levels, up to twelve images, and levels mixed across images."""
    t = {}
    for k in range(K):
        for n in (1, 3, 6, 9, 12):
            if n <= S:
                t[f"L{k}_n{n}"] = [(j, k) for j in range(n)]
    for a_, b_ in ((0, 1), (0, 2), (1, 2)):
        if b_ < K:
            t[f"mix{a_}{b_}_n6"] = [(j, (a_, b_)[j % 2]) for j in range(min(S, 6))]
    if K >= 3:
        t["mix012_n12"] = [(j, j % 3) for j in range(S)]
        t["two_levels_n6"] = [(j, k) for j in range(min(S, 6)) for k in (0, 1)]
    out = {n: (its, False, False, 0) for n, its in t.items()}
    for n in ("L0_n6", "L1_n6", "L0_n12"):
        if n in t:
            out[n + "_unit"] = (t[n], True, False, 0)
    return out


def recipe_table_c(S, K):
    """Third table, on the second table's passes: unit-norm passes at every image count, because the
    second table tested unit norm only at 6 and 12 images."""
    out = {}
    for k in range(min(K, 3)):
        for n in ((1, 2, 3, 4, 6, 9, 12) if k == 1 else (6, 9)):
            if n <= S:
                out[f"L{k}_n{n}_unit"] = ([(j, k) for j in range(n)], True, False, 0)
    if K >= 3:
        out["mix012_n12_unit"] = ([(j, j % 3) for j in range(S)], True, False, 0)
        out["mix012_n6_unit"] = ([(j, j % 3) for j in range(min(S, 6))], True, False, 0)
    return out


def compose_one(P, order, side, its, unit, squares, cut, rank):
    """One layer, one recipe. P = (U (p, d_out, r), s (p, r), V (p, d_in, r)) for the stored passes."""
    U, s, V = P
    rows = [order.index(tuple(it)) for it in its]
    parts = [(U[i:i + 1].float(), s[i:i + 1].float() / (s[i].float().norm().clamp_min(1e-30) if unit else 1.0),
              V[i:i + 1].float()) for i in rows]
    if squares:                                # top directions of sum_p F_p diag(s_p^2) F_p^T, F the facing factor
        F = torch.cat([(v if side == "read" else u) * sv[:, None, :] for u, sv, v in parts], dim=2)
        scale = F.norm(dim=(1, 2), keepdim=True).clamp_min(1e-30)
        Q, R = P1.thin_qr(F / scale)
        Ub, sv, _ = torch.linalg.svd(R)
        fac, sv = (Q @ Ub.to(Q.device))[:, :, :rank].transpose(1, 2).float()[0], (sv[:, :rank] * scale[:, 0].cpu().double()).float()[0]
    else:
        u, sv, v = parts[0] if len(parts) == 1 else P1.merge(parts, rank)
        fac, sv = P1.facing(u, v, side, rank)[0], sv[0, :rank]
    sv = sv.clone()
    if cut:
        sv[cut:] = 0
    return fac, sv


def phase_compose(args):
    """Stored passes (W/<grad>) -> one gradient adapter per recipe (W/<to>), in generate's format."""
    meta = json.loads((args.work / f"{args.grad}_meta.json").read_text())
    assert meta.get("pieces"), "this directory does not hold stored passes"
    modules, S, K = meta["modules"], len(meta["subjects"]), len(meta["levels"])
    table = {"a": recipe_table, "b": recipe_table_b, "c": recipe_table_c}[args.table](S, K)
    if args.only:
        keep = {x for o in args.only for x in o.split(",")}
        table = {n: r for n, r in table.items() if n in keep}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.work / args.to
    out.mkdir(parents=True, exist_ok=True)
    (args.work / f"{args.to}_meta.json").write_text(json.dumps({
        **meta, "pieces": False, "variants": [f"empty/{n}" for n in table],
        "items": {n: r[0] for n, r in table.items()},
        "recipes": {n: {"passes": len(r[0]), "images": len({j for j, _ in r[0]}), "unit": r[1], "squares": r[2], "cut": r[3]}
                    for n, r in table.items()}}))
    files, t0 = sorted((args.work / args.grad).glob("*.pt")), time.time()
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    for fi, f in enumerate(files):
        g = out / f.name
        if g.exists() or fi % n_shards != shard:
            continue
        rec = torch.load(f)
        order = [tuple(o) for o in rec["order"]]
        res = {"sigma": rec["sigma"], "loss": rec["loss"]}
        P = {m: tuple(x.to(dev) for x in rec["pieces"][m]) for m in modules}
        for name, (its, unit, squares, cut) in table.items():
            pairs = [compose_one(P[m], order, meta["side"][m], its, unit, squares, cut, args.rank) for m in modules]
            fac = torch.stack([a for a, _ in pairs]).to(torch.float16).cpu()
            assert torch.isfinite(fac.float()).all(), (f.stem, name)
            res[f"empty/{name}"] = {"fac": fac, "s": torch.stack([b for _, b in pairs]).float().cpu()}
        tmp = g.with_suffix(".tmp")
        torch.save(res, tmp)
        tmp.rename(g)
        if fi < 2 * n_shards or (fi // n_shards + 1) % 5 == 0:
            print(f"composed {fi + 1}/{len(files)}  {len(table)} recipes  {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- matching

class GradDirs(A.Directions):
    """Gradient adapters as the candidates: kept directions where S0 has principal directions,
    weighted by squared singular value; the top direction where S0 has the mean difference."""

    def __init__(self, fac, s, concepts, sites):
        ev = s.astype(np.float32) ** 2
        ev = ev / ev[..., :1].clip(1e-30)
        arrays = {"mean_unit": fac[:, :, :1], "mean_norm": np.ones(fac.shape[:2] + (1,), np.float32),
                  "pcs": fac, "evals": ev, "energy": (s[..., 0] > 0).astype(np.float32)}
        super().__init__(arrays, {"concepts": list(concepts), "sites": list(sites)})
        self.memo = {}

    def site(self, j):
        if j not in self.memo:
            self.memo[j] = super().site(j)
        return self.memo[j]


def load_factors(f):
    d = np.load(f)
    return {k[:-2]: (d[k], d[k[:-2] + "|s"]) for k in d.files if k.endswith("|U")}


def score_all(items, dirs, threads):
    """items: factor files, or factor dicts. -> z (A, S, C, D, V)."""
    one = lambda x: A.score_adapter(load_factors(x) if isinstance(x, Path) else x, dirs)
    with ThreadPoolExecutor(threads) as ex:
        return np.stack(list(ex.map(one, items)))


def score_matrix(z, train, sites, names, rule):
    """(A, C) summed standardized scores under one rule; the same arithmetic as A.run_variants."""
    d, t, g, center = rule
    x = z[:, :, :, names.index(d), [str(v) for v in A.TRUNC].index(t)].astype(np.float32)
    has = ~np.isnan(x[:, :, 0])
    x = np.nan_to_num(x)
    if center:
        x = (x - x[train].sum(0) / np.maximum(has[train].sum(0), 1)[:, None]) * has[:, :, None]
    return np.einsum("asc,s->ac", x, A.site_groups(sites)[g].astype(np.float32))


def evaluate(z, labels, masks, strata, sites, names, perms, rng):
    variants, groups = A.run_variants(z, labels, masks["train"], sites, names)
    rank, pred = variants[FIXED]
    top1 = lambda k, m: float((variants[k][0][m] == 0).mean())
    best = max(variants, key=lambda k: (top1(k, masks["train"]), float((1 / (variants[k][0][masks["train"]] + 1)).mean())))
    res = {"splits": {s: A.summarize(rank, pred, labels, m, perms, rng) for s, m in masks.items() if m.any()},
           "strata": {s: A.summarize(rank, pred, labels, m, 0, rng) for s, m in strata.items() if m.any()},
           "by_group": {g: {s: top1((FIXED[0], FIXED[1], g, True), m) for s, m in masks.items() if m.any()} for g in groups},
           "rule_selected_on_train": {"rule": best, "splits": {
               s: A.summarize(*variants[best], labels, m, perms if s == "heldout_adapter" else 0, rng) for s, m in masks.items() if m.any()}}}
    return res, rank, pred


def sibling_lookup(files, labels, masks, dev):
    """Reference: is the nearest train-split adapter of the same concept? Same kernel as the scorer
    (squared projections weighted by squared singular values), standardized over candidates per layer."""
    data = [load_factors(f) for f in files]
    n = len(files)
    total = torch.zeros(n, n, dtype=torch.float64)
    for mod in sorted({m for d in data for m in d}):
        idx = [i for i, d in enumerate(data) if mod in d]
        if len(idx) < 3:
            continue
        U = torch.zeros(len(idx), data[idx[0]][mod][0].shape[0], A.K_KEEP)
        w = torch.zeros(len(idx), A.K_KEEP)
        for a, i in enumerate(idx):
            u, s = data[i][mod]
            k = u.shape[1]
            U[a, :, :k], w[a, :k] = torch.from_numpy(u.astype(np.float32)), torch.from_numpy(s[:k] ** 2 / (s[:k] ** 2).sum())
        U, w = U.to(dev), w.to(dev)
        flat = U.transpose(1, 2).reshape(len(idx) * A.K_KEEP, -1)
        rows = []
        for a in range(len(idx)):                                           # one query adapter at a time
            p = ((U[a].T @ flat.T) ** 2).reshape(A.K_KEEP, len(idx), A.K_KEEP)   # (k, n, k)
            rows.append(torch.einsum("i,inj,nj->n", w[a], p, w))
        Kmat = torch.stack(rows).double().cpu()
        Kmat.fill_diagonal_(float("nan"))
        mean = torch.nanmean(Kmat, dim=1, keepdim=True)
        sd = torch.sqrt(torch.nanmean((Kmat - mean) ** 2, dim=1, keepdim=True)).clamp_min(1e-30)
        zz = torch.nan_to_num((Kmat - mean) / sd)
        ii = torch.tensor(idx)
        total[ii[:, None], ii[None, :]] += zz
    total = total.numpy()
    np.fill_diagonal(total, -np.inf)
    out = {}
    for q in ("heldout_adapter", "heldout_family", "all"):
        if not masks[q].any():
            continue
        for cand in ("train", "all"):
            sc = np.where(masks[cand][None, :], total, -np.inf)[masks[q]]
            ok = np.isfinite(sc).any(1)
            out[f"{q} from {cand}"] = {"n": int(ok.sum()), "top1": float((labels[sc.argmax(1)] == labels[masks[q]])[ok].mean())}
    return out


def run_match(args, split_of, kinds, s0_ref=None):
    rng = np.random.default_rng(0)
    meta = json.loads((args.work / f"{args.grad}_meta.json").read_text())
    modules = meta["modules"]
    sites = [f"{m}@{meta['stream'][m]}" for m in modules]
    concepts = sorted(f.stem for f in (args.work / args.grad).glob("*.pt"))
    cidx = {c: i for i, c in enumerate(concepts)}
    recs = [torch.load(args.work / args.grad / f"{c}.pt") for c in concepts]
    only = [x for o in args.only for x in o.split(",")]
    primary = PRIMARY if PRIMARY[0] in meta["variants"] else (meta["variants"][0], "raw")

    def grad(variant):
        return (np.stack([r[variant]["fac"].numpy() for r in recs]), np.stack([r[variant]["s"].numpy() for r in recs]))

    reps = [rep for rep, d in REPS.items() if any((args.work / d).glob("*.npz"))]      # product factors are optional
    files = {rep: sorted(f for f in (args.work / REPS[rep]).glob("*.npz") if f.stem in split_of and A.concept_of(f.stem) in cidx)
             for rep in reps}
    names_ = [f.stem for f in files["raw"]]
    assert names_ and all(names_ == [f.stem for f in files[r]] for r in reps), "factor sets differ or are empty"
    labels = np.array([cidx[A.concept_of(n)] for n in names_])
    split = np.array([split_of[n] for n in names_])
    masks = {s: split == s for s in ("train", "heldout_adapter", "heldout_family")}
    masks["all"] = np.ones(len(labels), bool)
    recipe = np.array([(re.search(r"_(attn_only|attn_mlp|wide)$", n) or [0, n.split("__")[0]])[1] for n in names_])
    kind = np.array([kinds.get(concepts[l], "?") for l in labels])
    strata = {}
    for tag, col in (("recipe", recipe), ("kind", kind)):
        for k in sorted(set(col)):
            strata[f"{tag}:{k}"] = col == k
            strata[f"heldout_adapter/{tag}:{k}"] = (col == k) & masks["heldout_adapter"]
    print(len(names_), "trained adapters,", len(concepts), "concepts,", len(modules), "layers; chance", f"{1 / len(concepts):.2%}", flush=True)
    res = {"chance": 1 / len(concepts), "n_concepts": len(concepts), "adapters": len(names_), "fixed_rule": FIXED,
           "primary": primary, "split_sizes": {s: int(m.sum()) for s, m in masks.items()}, "matching": {}}

    # 1. Planted truth: gradient adapters of one draw against those of another, same recipe. Scored
    # as is and with each candidate's mean over the 150 adapters removed (no label enters either).
    res["gradient_vs_gradient"] = {}
    everyone = np.ones(len(concepts), bool)
    pairs = [(f"{mode}/{a}", f"{mode}/{b}") for mode in MODES
             for a, b in (("one_s1", "one_s0"), ("k1_subj", "k2_subj"), ("sum_low_b", "sum_low"),
                          ("L2_n1b", "L2_n1"), ("L2_n3b", "L2_n3"), ("L1_n3b", "L1_n3"))]
    for a, b in pairs:
        if a not in recs[0] or b not in recs[0] or args.skip_planted:
            continue
        fac, s = grad(a)
        dirs = GradDirs(*grad(b), concepts, sites)
        z = score_all([{m: (fac[c, j].T, s[c, j] / max(float(s[c, j, 0]), 1e-30)) for j, m in enumerate(modules)}
                       for c in range(len(concepts))], dirs, args.threads)
        v, groups = A.run_variants(z, np.arange(len(concepts)), everyone, sites, dirs.names)
        for center in (False, True):
            tag = f"{a} against {b}" + (", centered" if center else "")
            res["gradient_vs_gradient"][tag] = {g: float((v[(FIXED[0], FIXED[1], g, center)][0] == 0).mean()) for g in groups}
            print(f"gradient adapters, {tag}: "
                  + "  ".join(f"{g} {x:.1%}" for g, x in res["gradient_vs_gradient"][tag].items() if g in ("all", "read", "write", "single", "double")), flush=True)

    # 2. Trained adapters against gradient adapters.
    per, score_keep = {}, {}
    t0 = time.time()
    for variant in meta["variants"]:
        dirs = GradDirs(*grad(variant), concepts, sites)
        for rep in reps:
            if only and f"{variant}|{rep}" not in only and (variant, rep) != primary:
                continue
            z = score_all(files[rep], dirs, args.threads)
            perms = args.perms if (variant, rep) == primary else min(args.perms, 1000)
            r, rank, pred = evaluate(z, labels, masks, strata, sites, dirs.names, perms, rng)
            res["matching"][f"{variant}|{rep}"] = r
            per[f"{variant}|{rep}"] = (rank, pred)
            score_keep[f"{variant}|{rep}"] = score_matrix(z, masks["train"], sites, dirs.names, FIXED)
            h, a = r["splits"].get("heldout_adapter"), r["splits"]["all"]
            print(f"{variant:22s} {rep:8s} test {h['top1']:6.1%} ({h['hits']}/{h['n']}) top-5 {h['top5']:6.1%} p={h['perm_p']:.4f} | "
                  f"all {a['top1']:6.1%} | read {r['by_group']['read']['all']:.1%} write {r['by_group']['write']['all']:.1%} "
                  f"single {r['by_group'].get('single', {}).get('all', float('nan')):.1%} double {r['by_group']['double']['all']:.1%}  "
                  f"[{(time.time() - t0) / 60:.0f} min]", flush=True)
    key = "|".join(primary)
    train_top1 = {k: v["splits"]["train"]["top1"] for k, v in res["matching"].items()}
    best = max(train_top1, key=train_top1.get)
    res["recipe_selected_on_train"] = {"recipe": best, "train_top1": train_top1[best],
                                       "heldout_adapter": res["matching"][best]["splits"].get("heldout_adapter"),
                                       "heldout_family": res["matching"][best]["splits"].get("heldout_family")}
    subj = [res["matching"][f"empty/one_s{j}|raw"]["splits"]["all"]["top1"] for j in range(3) if f"empty/one_s{j}|raw" in res["matching"]]
    res["noise_floor_top1_all_by_subject"] = subj

    # 3. Against S0 on the same adapters, and the two scores added.
    if s0_ref:
        hit0 = np.array([s0_ref[n] == 0 for n in names_])
        for k in {key, best}:
            hit = per[k][0] == 0
            res.setdefault("paired_with_s0", {})[k] = {
                s: {"both": int((hit & hit0 & m).sum()), "only_s0": int((~hit & hit0 & m).sum()),
                    "only_gradient": int((hit & ~hit0 & m).sum()), "neither": int((~hit & ~hit0 & m).sum())}
                for s, m in masks.items() if m.any()}
    zf = args.work / "z.npy"
    if zf.exists() and args.directions:
        D0 = A.Directions.load(args.directions)
        assert D0.concepts == concepts, "S0 directions cover different concepts"
        z0 = np.load(zf)
        assert z0.shape[0] == len(names_), (z0.shape, len(names_))
        s0 = score_matrix(z0, masks["train"], D0.sites, D0.names, tuple(A.DEFAULT.values()))
        std = lambda x: (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-30)
        res["added_to_s0"] = {}
        for k in {key, best}:
            for name, sc in (("s0", s0), ("gradient", score_keep[k]), ("sum", std(s0) + std(score_keep[k]))):
                rk = A.true_rank(sc, labels)
                res["added_to_s0"].setdefault(k, {})[name] = {s: float((rk[m] == 0).mean()) for s, m in masks.items() if m.any()}
            print("S0, gradient, and both added:", k, json.dumps(res["added_to_s0"][k]), flush=True)

    # 4. Reference: nearest trained adapter.
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.skip_planted:                      # the reference does not depend on the recipe; one run of it is enough
        res["nearest_trained_adapter"] = {rep: sibling_lookup(files[rep], labels, masks, dev) for rep in reps}
        print("nearest trained adapter has the same concept:", json.dumps(res["nearest_trained_adapter"]), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    rows = [{"name": n, "split": split[i], "concept": concepts[labels[i]], "recipe": recipe[i],
             **{f"rank[{k}]": int(per[k][0][i]) for k in sorted({key, best})},
             **{f"pred[{k}]": concepts[per[k][1][i]] for k in sorted({key, best})}} for i, n in enumerate(names_)]
    (args.out / "per_adapter.json").write_text(json.dumps(rows, indent=0))
    (args.out / "ranks_all.json").write_text(json.dumps({"names": names_, "split": split.tolist(),
                                                         "rank": {k: v[0].tolist() for k, v in per.items()}}))
    p = res["matching"][key]["splits"]
    print(f"\nprimary ({key}): " + "  ".join(f"{s} {m['top1']:.1%} ({m['hits']}/{m['n']})" for s, m in p.items()))
    print("recipe chosen on the train split:", best, json.dumps(res["recipe_selected_on_train"]["heldout_adapter"]))
    return res


def phase_match(args):
    split_of = A.load_split()
    kinds = {c["key"]: c["kind"] for c in json.loads(args.prompts.read_text())["concepts"]}
    ref = None
    if args.s0_ref and args.s0_ref.exists():
        ref = {a["name"]: a["default_rank"] for a in json.loads(args.s0_ref.read_text())["adapters"]}
    run_match(args, split_of, kinds, ref)


# ---------------------------------------------------------------- offline test

def pytest_approx(x, tol=1e-6):
    class Near(list):
        def __eq__(self, other):
            return len(self) == len(other) and all(abs(a - b) <= tol for a, b in zip(self, other))
    return Near(x)


def phase_shape_test(args):
    """Tiny random model: gradient adapters are made, trained adapters with a concept's gradient
    directions planted in them are matched to that concept, and adapters without are not."""
    import hashlib
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
    from safetensors.numpy import save_file
    import s0_directions as S0
    torch.manual_seed(0)
    tr = Flux2Transformer2DModel(patch_size=1, in_channels=8, num_layers=2, num_single_layers=3,
                                 attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
                                 timestep_guidance_channels=32, mlp_ratio=3.0, axes_dims_rope=(4, 4, 4, 4),
                                 guidance_embeds=False).eval().requires_grad_(False)
    sched = FlowMatchEulerDiscreteScheduler(**S0.SCHEDULER_CONFIG)

    def encode(texts):                       # a prompt is "<subject> with <concept>"; the concept dominates
        def vec(t):
            g = torch.Generator().manual_seed(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
            return torch.randn(20, 24, generator=g)
        return torch.stack([sum(w * vec(part) for w, part in zip((0.3, 1.0), t.split(" with "))) if t else vec("")
                            for t in texts])

    C = 12
    prompts = {"neg": ["a", "b", "c"], "subjects": ["a", "b", "c"],
               "concepts": [{"key": f"c{i:02d}", "kind": "k", "pos": [f"{s} with {i}" for s in "abc"]} for i in range(C)]}
    args.resolution, args.batch, args.rank, args.rank_keep, args.strata = 64, 2, 2, 4, 2
    args.render_steps, args.iters, args.limit, args.seed, args.width = 2, 2, 0, 0, 32
    args.shard = "0/1"
    lat, _ = render_all(args, prompts, encode, lambda: (tr, sched), torch.device("cpu"), torch.float32)
    assert lat["x0"].shape == (C, 3, 16, 8), lat["x0"].shape
    args.shard = "1/2"
    generate(args, prompts, tr, lat, torch.device("cpu"))
    assert len(list((args.work / "grad").glob("*.pt"))) == C // 2
    args.shard = "0/2"
    generate(args, prompts, tr, lat, torch.device("cpu"))
    meta = json.loads((args.work / "grad_meta.json").read_text())
    assert len(meta["variants"]) == 14 and len(meta["modules"]) == 2 * 8 + 3 * 2, meta["variants"]
    rec = torch.load(args.work / "grad" / "c03.pt")
    fac = rec["subject/sum_all"]["fac"].float()
    assert fac.shape == (len(meta["modules"]), 2, 32) and ((fac @ fac.transpose(1, 2)) - torch.eye(2)).abs().max() < 2e-2
    assert (rec["sigma"][:, 1] < rec["sigma"][:, 2]).all() and rec["loss"]["empty"].shape == (3, 3)
    # summed gradient of two terms equals the merge
    one, two = rec["empty/one_s0"]["s"], rec["empty/sum_subjects"]["s"]
    assert one.shape == two.shape and torch.isfinite(two).all()

    # facing_factors against a direct SVD of B A
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(5, 32)), rng.normal(size=(48, 5))
    ref = np.linalg.svd(b @ a)
    for side, want in (("read", ref[2][:5].T), ("write", None)):
        raw, prod = facing_factors(a, b, side) if side == "read" else facing_factors(rng.normal(size=(5, 48)), rng.normal(size=(32, 5)), side)
        if side == "read":
            u, s, _ = np.linalg.svd(prod, full_matrices=False)
            assert np.allclose(s, ref[1][:5]) and np.allclose(np.abs(u.T @ want), np.eye(5), atol=1e-6)
            assert np.array_equal(raw, a.T)
    a2, b2 = rng.normal(size=(5, 48)), rng.normal(size=(32, 5))
    u, s, _ = np.linalg.svd(facing_factors(a2, b2, "write")[1], full_matrices=False)
    ref = np.linalg.svd(b2 @ a2)
    assert np.allclose(s, ref[1][:5]) and np.allclose(np.abs(u.T @ ref[0][:, :5]), np.eye(5), atol=1e-6)

    # trained adapters: random factors, with the concept's gradient directions planted in half of them
    raw = args.work / "raw"
    raw.mkdir(exist_ok=True)
    table = P1.grad_table(tr)
    split_of = {}
    for i in range(C):
        g = torch.load(args.work / "grad" / f"c{i:02d}.pt")["subject/sum_all"]["fac"].float().numpy()
        for rep, (tag, planted) in enumerate((("train", True), ("heldout_adapter", True), ("heldout_family", False))):
            t = {}
            for j, (mod, (mods, _, side)) in enumerate(table.items()):
                d_in, d_out = mods[0].in_features, sum(x.out_features for x in mods)
                a, b = rng.normal(size=(4, d_in)) / np.sqrt(d_in), rng.normal(size=(d_out, 4)) / np.sqrt(d_out)
                if planted and side == "read":
                    a[:2] += 3 * g[j]
                if planted and side == "write":
                    b[:, :2] += 3 * g[j].T
                t[f"diffusion_model.{mod}.lora_A.weight"], t[f"diffusion_model.{mod}.lora_B.weight"] = a.astype(np.float16), b.astype(np.float16)
            name = f"cap__c{i:02d}__rep{rep}_r4_wide"
            save_file(t, str(raw / f"{name}.safetensors"))
            split_of[name] = tag
    args.raw, args.threads = raw, 2
    phase_factors(args)
    args.out, args.perms, args.only, args.directions = args.work / "out", 200, [], None
    res = run_match(args, split_of, {c["key"]: "k" for c in prompts["concepts"]},
                    {n: (0 if "rep0" in n else 5) for n in split_of})
    m = res["matching"]["subject/sum_all|raw"]["splits"]
    assert m["train"]["top1"] > 0.9 and m["heldout_adapter"]["top1"] > 0.9, m
    assert m["heldout_family"]["top1"] < 0.4, m                      # nothing planted: near chance (1/12)
    assert res["matching"]["subject/sum_all|product"]["splits"]["heldout_adapter"]["top1"] > 0.9
    assert res["matching"]["subject/sum_all|raw"]["by_group"]["write"]["heldout_adapter"] > 0.9
    assert res["nearest_trained_adapter"]["raw"]["heldout_adapter from train"]["top1"] > 0.9
    # the toy model's renders barely depend on the prompt, so subjects do not match here; a
    # gradient adapter must still pick itself
    recs = [torch.load(args.work / "grad" / f"c{i:02d}.pt")["empty/one_s0"] for i in range(C)]
    fac, sv = np.stack([r["fac"].numpy() for r in recs]), np.stack([r["s"].numpy() for r in recs])
    sites = [f"{m}@{meta['stream'][m]}" for m in meta["modules"]]
    dirs = GradDirs(fac, sv, [f"c{i:02d}" for i in range(C)], sites)
    z = score_all([{m: (fac[c, j].T, sv[c, j] / sv[c, j, 0]) for j, m in enumerate(meta["modules"])} for c in range(C)], dirs, 2)
    v, _ = A.run_variants(z, np.arange(C), np.zeros(C, bool), sites, dirs.names)
    assert (v[(FIXED[0], FIXED[1], "all", False)][0] == 0).all() and (v[("pcs", "weighted", "write", False)][0] == 0).all()
    assert len(res["gradient_vs_gradient"]) == 2 * len(MODES), list(res["gradient_vs_gradient"])
    ex = variant_items(3, 4, 2, True)
    assert ex["sum_low_x2"] == ex["sum_low"] + ex["sum_low_b"] and len(ex["sum_low_x2"]) == 18 and len(ex) == 23, len(ex)
    assert "sum_low_b" not in variant_items(3, 4, 1, True) and len(variant_items(3, 4)) == 7
    args.grad, args.reps, args.extra, args.modes, args.shard = "grad2", 2, True, "empty", "0/4"
    generate(args, prompts, tr, lat, torch.device("cpu"))        # the follow-up recipes, on the same draws
    a, b = torch.load(args.work / "grad" / "c00.pt"), torch.load(args.work / "grad2" / "c00.pt")
    assert b["sigma"].shape == (3, 5) and torch.equal(a["sigma"], b["sigma"][:, :3]) and "subject/one_s0" not in b
    assert P1.overlap(a["empty/sum_low"]["fac"], b["empty/sum_low"]["fac"]) > 0.98
    assert P1.overlap(b["empty/sum_low_b"]["fac"], b["empty/sum_low"]["fac"]) < 0.98
    lo, hi = b["sigma"][:, 3], b["sigma"][:, 1]
    assert (lo < 0.5).all() and (hi < 0.5).all() and not torch.equal(lo, hi)
    assert len(res["matching"]) == 28 and (args.out / "per_adapter.json").exists()
    # stored passes and offline recipes: a recipe composed from stored passes must equal the dense sum
    args.grad, args.reps, args.extra, args.pieces, args.sigmas, args.shard, args.rank_keep = "passes", 1, False, True, "0.3,0.5,0.7", "0/1", 4
    generate(args, prompts, tr, lat, torch.device("cpu"))
    args.to, args.only = "grad3", []
    phase_compose(args)
    pm = json.loads((args.work / "grad3_meta.json").read_text())
    assert pm["recipes"]["all"] == {"passes": 9, "images": 3, "unit": False, "squares": False, "cut": 0}, pm["recipes"]["all"]
    src, got = torch.load(args.work / "passes" / "c05.pt"), torch.load(args.work / "grad3" / "c05.pt")
    assert src["sigma"][0].tolist() == pytest_approx([0.3, 0.5, 0.7]) and src["order"][4] == (1, 1)
    for j, mod in enumerate(pm["modules"]):
        U, sv, V = (x.double() for x in src["pieces"][mod])
        F = V if pm["side"][mod] == "read" else U                                    # (9, width, 4)
        G = torch.einsum("pir,pr,pjr->ij", U, sv, V)
        dense = torch.linalg.svd(G)
        want = (dense[2][:2] if pm["side"][mod] == "read" else dense[0][:, :2].T).float()
        assert P1.overlap(got["empty/all"]["fac"][j][None], want[None]) > 0.999, mod
        row = src["order"].index((1, 2))
        assert P1.overlap(got["empty/L2_n1b"]["fac"][j][None], F[row, :, :2].T.float()[None]) > 0.999, mod
        sq = torch.linalg.eigh(torch.einsum("pir,pr,pjr->ij", F, sv ** 2, F))[1][:, -2:].T.float()
        assert P1.overlap(got["empty/all_squares"]["fac"][j][None], sq[None]) > 0.999, mod
    assert (got["empty/L1_n3_r4"]["s"][:, 4:] == 0).all()
    args.grad, args.out, args.only = "grad3", args.work / "out3", ["empty/all|raw,empty/L1_n3|raw"]
    res3 = run_match(args, split_of, {c["key"]: "k" for c in prompts["concepts"]}, None)
    assert set(res3["matching"]) == {"empty/L0_n1|raw", "empty/all|raw", "empty/L1_n3|raw"}, list(res3["matching"])
    assert len(json.loads((args.out / "ranks_all.json").read_text())["rank"]["empty/all|raw"]) == len(split_of)
    print("shape test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["factors", "render", "generate", "compose", "match", "shape-test"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--raw", type=Path, help="factors: directory of adapter .safetensors files")
    ap.add_argument("--prompts", type=Path, help="prompts.json written by s0_alignment.py prompts")
    ap.add_argument("--out", type=Path, default=A.REPO_ROOT / "results" / "s1_match")
    ap.add_argument("--directions", type=Path, help="match: S0 directions, to add the two scores (needs W/z.npy)")
    ap.add_argument("--s0-ref", type=Path, default=A.REPO_ROOT / "results" / "s0" / "per_adapter.json")
    ap.add_argument("--only", action="append", default=[], help="match: 'variant|rep' pairs to score besides the primary")
    ap.add_argument("--width", type=int, default=3072)
    ap.add_argument("--strata", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--rank-keep", type=int, default=16)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--render-steps", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="generate: i/n takes every n-th concept, starting at i")
    ap.add_argument("--grad", default="grad", help="directory under --work holding the gradient adapters")
    ap.add_argument("--modes", default=",".join(MODES), help="generate: captions to use")
    ap.add_argument("--reps", type=int, default=1, help="generate: repeats of the stratified noise draws")
    ap.add_argument("--extra", action="store_true", help="generate: also write the follow-up recipes")
    ap.add_argument("--sigmas", default="", help="generate --pieces: fixed noise levels, comma separated")
    ap.add_argument("--pieces", action="store_true", help="generate: store every pass, for compose")
    ap.add_argument("--table", default="a", choices=["a", "b", "c"], help="compose: which recipe table")
    ap.add_argument("--skip-planted", action="store_true", help="match: leave out the gradient-against-gradient checks")
    ap.add_argument("--to", default="grad_recipes", help="compose: directory under --work for the composed adapters")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.phase == "shape-test":
        torch.set_num_threads(4)
        return phase_shape_test(args)
    if args.phase == "factors":
        return phase_factors(args)
    if args.phase == "match":
        return phase_match(args)
    if args.phase == "compose":
        return phase_compose(args)
    torch.set_num_threads(4)
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
    dev, dt = torch.device("cuda"), torch.bfloat16
    prompts = json.loads(args.prompts.read_text())
    load = lambda repo: Flux2Transformer2DModel.from_pretrained(repo, subfolder="transformer", torch_dtype=dt).to(dev).eval().requires_grad_(False)
    if args.phase == "generate":
        return generate(args, prompts, load(P1.BASE), torch.load(args.work / "latents.pt"), dev)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P1.BASE, subfolder="tokenizer")
    assert tok.padding_side == "right", tok.padding_side
    box = [AutoModelForCausalLM.from_pretrained(P1.BASE, subfolder="text_encoder", torch_dtype=dt).to(dev).eval()]

    @torch.no_grad()
    def encode(texts):
        return Flux2KleinPipeline._get_qwen3_prompt_embeds(box[0], tok, texts, max_sequence_length=512)

    def load_render():                       # the encoder leaves the card before the 4-step model arrives
        box.clear()
        torch.cuda.empty_cache()
        return load(P1.RENDER), FlowMatchEulerDiscreteScheduler.from_pretrained(P1.RENDER, subfolder="scheduler")

    render_all(args, prompts, encode, load_render, dev, dt)


if __name__ == "__main__":
    main()
