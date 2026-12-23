"""Known-answer check of the LoRA converter (run by bd_ft.py convcheck, with its names in scope). Asked for before any fine-tune.
A. 20 held-out gradient adapters seed 0 names correctly and 10 of v1's test LoRAs its fine-tuned version names correctly are written as ordinary LoRA files
   (key names, shapes and bf16 of a distilled LoRA's own file; the side that is not stored is random; every A, B pair is mixed by a random matrix),
   converted by finished() (r4_convert.factors, as Test B and the fine-tune), and compared with the stored reader input, then read by the same oracle.
B. A distilled LoRA: converted directions against a plain SVD of the dense B A of the raw file; alpha halved must halve every singular value."""
from safetensors import safe_open
from safetensors.torch import load_file, save_file
X = J(Q / "convcheck_items.json"); get = getter(); raw = Q / "train/bd00/bd00.safetensors"; T0_ = load_file(str(raw)); rep = {}; g = torch.Generator().manual_seed(0); CV = L / "cv"; CV.mkdir(exist_ok=True)
with safe_open(str(raw), "pt") as h: print("distilled file: metadata", h.metadata(), "| tensors", len(T0_), "| alpha tensors", sum("alpha" in k for k in T0_), "| dtype", {str(v.dtype) for v in T0_.values()}, "| first keys", sorted(T0_)[:3], flush=True)
stem = lambda k: k[len("transformer."):-len(".lora_A.weight")]; names = [k for k in T0_ if k.endswith(".lora_A.weight")]
def native(n):
    r = C.parse("transformer." + n + ".lora_A.weight"); return r[0], r[1]
assert {native(stem(k))[0] for k in names} == set(modules)
# the gradient side's own layer table (s1_pilot.grad_table), written out here from the diffusers names
GT = {}
for k in names:
    n = stem(k); p = n.split("."); i = p[1]; r = ".".join(p[2:])
    if p[0] == "transformer_blocks": GT[n] = f"double_blocks.{i}." + {"attn.to_q": "img_attn.qkv", "attn.to_k": "img_attn.qkv", "attn.to_v": "img_attn.qkv", "attn.to_out.0": "img_attn.proj", "ff.linear_in": "img_mlp.0", "ff.linear_out": "img_mlp.2", "attn.add_q_proj": "txt_attn.qkv", "attn.add_k_proj": "txt_attn.qkv", "attn.add_v_proj": "txt_attn.qkv", "attn.to_add_out": "txt_attn.proj", "ff_context.linear_in": "txt_mlp.0", "ff_context.linear_out": "txt_mlp.2"}[r]
    else: GT[n] = f"single_blocks.{i}." + {"attn.to_qkv_mlp_proj": "linear1", "attn.to_out": "linear2"}[r]
rep["layer_map_equals_gradient_table"] = all(native(n)[0] == m for n, m in GT.items()); print("converter's layer map equals the gradient side's table:", rep["layer_map_equals_gradient_table"], flush=True)
orth = lambda n, k: torch.linalg.qr(torch.randn(n, k, generator=g, dtype=torch.float64))[0]
def write(U, s, f, alpha=None):
    """U (M, k, 3072), s (M, k) per module -> a LoRA file whose B A has these residual-facing directions and singular values"""
    out = {}; byM = {}
    for k in names: byM.setdefault(native(stem(k))[0], []).append((native(stem(k))[1] or 0, stem(k)))
    for j, m in enumerate(modules):
        u, sv = U[j].double(), s[j].double(); live = sv > 0; u, sv = u[live], sv[live]; r = len(sv)
        if r == 0: continue                                                                             # a layer this LoRA does not have
        parts = sorted(byM[m]); read = m.endswith(C.READ)
        dims = [T0_[f"transformer.{n}.lora_B.weight"].shape[0] for _, n in parts]
        if read: V = orth(sum(dims), r); ro = 0
        for (_, n), d in zip(parts, dims):
            if read: B_, A_ = V[ro:ro + d] * sv, u; ro += d
            else: B_, A_ = u.T * sv, orth(T0_[f"transformer.{n}.lora_A.weight"].shape[1], r).T
            G = orth(r, r) * (0.5 + torch.rand(r, generator=g, dtype=torch.float64)); c = B_.norm().sqrt()                       # W = (B G)(G^-1 A)
            out[f"transformer.{n}.lora_A.weight"] = (torch.linalg.inv(G) @ A_ * c).to(torch.bfloat16).contiguous(); out[f"transformer.{n}.lora_B.weight"] = (B_ @ G / c).to(torch.bfloat16).contiguous()
    save_file(out, str(f))
orig = []
for x in X:
    if x["kind"] == "noun": d = torch.load(get(x["blob"]), map_location="cpu")["trig"]; F_, s_ = d["fac"].float(), d["s"].float()
    elif x["kind"] == "chunk": rec = torch.load(get(x["blob"]), map_location="cpu", weights_only=False); i = rec["keys"].index(x["key"]); a = rec["recipes"]["main"]; F_, s_ = a["fac"][i].float(), a["s"][i].float()
    else:
        b = next(l.split("\t")[0] for l in (D / "ac/v1ba_manifest.tsv").read_text().splitlines() if l.split("\t")[1].endswith("/" + x["key"] + ".npz")); z = np.load(get(b)); has = [m + "|U" in z.files for m in modules]; k = min(z[m + "|U"].shape[1] for m, h in zip(modules, has) if h)
        F_, s_ = torch.zeros(len(modules), k, 3072), torch.zeros(len(modules), k)                        # v1's LoRAs do not all have every layer
        for j, m in enumerate(modules):
            if has[j]: F_[j] = torch.from_numpy(z[m + "|U"][:, :k].T.astype(np.float32)); s_[j] = torch.from_numpy(z[m + "|s"][:k].astype(np.float32))
    if x["kind"] != "v1": F_, s_ = F_[:, :K], s_[:, :K]                                             # the reader's input is the first 8
    orig.append((F_, s_)); write(F_, s_, CV / f"cv{len(orig):02d}.safetensors")
con = finished([(f"cv{i + 1:02d}", CV / f"cv{i + 1:02d}.safetensors", x["label"]) for i, x in enumerate(X)], full=False)
U0 = torch.stack([f[:, :K] for f, _ in orig]); S0_ = torch.stack([s[:, :K] for _, s in orig]); pre = S0_[:, :, 0] > 0; ori = R.Adapters(list(con.keys), list(con.labels), U0.half(), S0_, pre)
rep["same_layers_present"] = bool((pre == con.present).all()); print("layers present, original against converted: same", rep["same_layers_present"], "| per item", pre.sum(1).tolist(), flush=True)
rk = (S0_ > 0).sum(2); O = torch.einsum("nmaw,nmbw->nmab", U0.cuda(), con.fac.float().cuda()).cpu(); ov = (O ** 2).sum((2, 3)) / rk.clamp_min(1); live = S0_ > 0; cosd = torch.diagonal(O, dim1=2, dim2=3)[live]; sr = (con.s / S0_.clamp_min(1e-30))[live]
own = torch.stack([((torch.einsum("aw,mbw->mab", U0[n, j].cuda(), con.fac[n].float().cuda()) ** 2).sum((1, 2)).argmax() == j).cpu() for n in range(len(X)) for j in range(len(modules)) if pre[n, j]]).float().mean()
rw = (con.s / con.s[:, :, :1].clamp_min(1e-30) / (S0_ / S0_[:, :, :1].clamp_min(1e-30)).clamp_min(1e-30) - 1)[live]; rd = torch.tensor([m.endswith(C.READ) for m in modules]); sg = torch.diagonal(O, dim1=2, dim2=3); mn = ov.masked_fill(~pre, 9.0)
rep["A"] = dict(overlap_min=float(ov[pre].min()), overlap_median=float(ov[pre].median()), overlap_read_min=float(mn[:, rd].min()), overlap_write_min=float(mn[:, ~rd].min()), per_layer_min={m: round(float(v), 4) for m, v in zip(modules, mn.min(0)[0])}, closest_layer_is_its_own=float(own),
    direction_abs_cos_median=float(cosd.abs().median()), sign_flipped_share=float((cosd < 0).float().mean()), singular_value_ratio=[float(sr.min()), float(sr.median()), float(sr.max())], relative_weight_error_max=float(rw.abs().max()), layers_read_side=int(rd.sum()), layers_write_side=int((~rd).sum()))
print("CONVCHECK A", {k: v for k, v in rep["A"].items() if k != "per_layer_min"}, flush=True)
al = R.Adapters(list(con.keys), list(con.labels), (con.fac.float() * torch.where(sg < 0, -1.0, 1.0)[..., None]).half(), con.s, con.present)      # converted copies with the original signs
for orc in ("zs_s0", "ft423_s0"):
    idx = [i for i, x in enumerate(X) if x["oracle"] == orc]; load(ZS[orc]); o = OUT / f"convcheck_{orc}"; o.mkdir(exist_ok=True)
    for n, ad in (("original", ori), ("converted", con), ("converted_original_signs", al)):
        t = ad.take(idx); MX.answers(torch, R, reader, prompt, t, [{"key": X[i]["key"], "truth": X[i]["label"], "set": n} for i in idx], o / f"answers_{n}.json", False)
    A0, A1, A2 = ([[y["text"] for y in r["answers"]] for r in J(o / f"answers_{n}.json")["records"]] for n in ("original", "converted", "converted_original_signs"))
    print("CONVCHECK READ", orc, "answers identical to the original's: with the converter's signs", sum(a == b for p, q in zip(A0, A1) for a, b in zip(p, q)), "with the original signs", sum(a == b for p, q in zip(A0, A2) for a, b in zip(p, q)), "of", 6 * len(idx), flush=True)
    for i, p, q in zip(idx, A0, A1): print("  ", X[i]["label"][:60], "|", p[0], "|", p[3], "||", q[0], "|", q[3], flush=True)
rep["B"] = {}
for name in ("bd00", "bd02"):
    f = Q / "train" / name / f"{name}.safetensors"; t = {k: v.double() for k, v in load_file(str(f)).items()}; arr, info, unm = C.factors(f, set(modules)); r = {}; w = lambda n: t[f"transformer.{n}.lora_B.weight"].cuda() @ t[f"transformer.{n}.lora_A.weight"].cuda()
    for m, ns in {"double_blocks.0.img_attn.qkv": ["transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_k", "transformer_blocks.0.attn.to_v"], "double_blocks.3.txt_attn.qkv": [f"transformer_blocks.3.attn.add_{q}_proj" for q in "qkv"], "double_blocks.2.txt_mlp.0": ["transformer_blocks.2.ff_context.linear_in"],
                  "double_blocks.4.img_attn.proj": ["transformer_blocks.4.attn.to_out.0"], "double_blocks.1.txt_mlp.2": ["transformer_blocks.1.ff_context.linear_out"], "single_blocks.0.linear1": ["single_transformer_blocks.0.attn.to_qkv_mlp_proj"], "single_blocks.19.linear2": ["single_transformer_blocks.19.attn.to_out"]}.items():
        M_ = torch.cat([w(n) for n in ns]); u, sv, vt = torch.linalg.svd(M_, full_matrices=False); d = (vt[:K] if m.endswith(C.READ) else u[:, :K].T); c = torch.from_numpy(arr[m + "|U"][:, :K].T.astype(np.float64)).cuda(); s1 = torch.from_numpy(arr[m + "|s"][:K].astype(np.float64)).cuda()
        r[m] = dict(shape=list(M_.shape), min_abs_cos=float((d * c).sum(1).abs().min()), overlap=float(((d @ c.T) ** 2).sum() / K), singular_value_error=float((s1 / sv[:K] - 1).abs().max()), top=[round(float(q), 4) for q in sv[:3]]); print("CONVCHECK B", name, m, r[m], flush=True)
    rep["B"][name] = r
t = dict(T0_); t.update({k.replace(".lora_A.weight", ".alpha"): torch.tensor(T0_[k].shape[0] / 2) for k in names}); save_file(t, str(CV / "alpha.safetensors")); a1, a2 = C.factors(raw, set(modules))[0], C.factors(CV / "alpha.safetensors", set(modules))[0]
rep["alpha_half_ratio"] = [float(min((a2[m + "|s"][:8] / a1[m + "|s"][:8]).min() for m in modules)), float(max((a2[m + "|s"][:8] / a1[m + "|s"][:8]).max() for m in modules))]; print("CONVCHECK alpha halved, singular values times", rep["alpha_half_ratio"], flush=True)
(Q / "convcheck.json").write_text(json.dumps(rep, indent=1))
