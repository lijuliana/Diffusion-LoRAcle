"""Result 4, step 2 (in the container): fetch one shard of community LoRAs and turn each into the factor file the readers take.

  python r4_convert.py --list /work/dec4/r4/r4_list.json --shard K/N --out /work/dec4/r4

For each LoRA: download the .safetensors to the container's own disk (opened with the safetensors reader only; never
pickle), map its keys to klein's 80 module names (ComfyUI / ai-toolkit, kohya, PEFT and diffusers naming; diffusers'
separate q, k, v are stacked into the fused qkv), and write OUT/fac/<key>.npz with "<module>|U" (3072, k <= 32) and
"<module>|s": the residual-facing singular directions of B A (alpha / rank applied), as s1_match.py does for v1's LoRAs.
The raw file is deleted afterwards. OUT/fmt/<key>.json records what was mapped and what was not.
"""
import argparse, hashlib, json, re, sys, time, urllib.request
from pathlib import Path

import numpy as np

UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)"}
W, K_KEEP = 3072, 32
WRITE, READ = ("attn.proj", "mlp.2", "linear2"), ("attn.qkv", "mlp.0", "linear1")
DIFF_DOUBLE = {"attn.to_q": ("img_attn.qkv", 0), "attn.to_k": ("img_attn.qkv", 1), "attn.to_v": ("img_attn.qkv", 2),
               "attn.to_out.0": ("img_attn.proj", None), "attn.add_q_proj": ("txt_attn.qkv", 0), "attn.add_k_proj": ("txt_attn.qkv", 1),
               "attn.add_v_proj": ("txt_attn.qkv", 2), "attn.to_add_out": ("txt_attn.proj", None), "ff.linear_in": ("img_mlp.0", None),
               "ff.linear_out": ("img_mlp.2", None), "ff_context.linear_in": ("txt_mlp.0", None), "ff_context.linear_out": ("txt_mlp.2", None),
               "ff.net.0.proj": ("img_mlp.0", None), "ff.net.2": ("img_mlp.2", None), "ff_context.net.0.proj": ("txt_mlp.0", None),
               "ff_context.net.2": ("txt_mlp.2", None)}
DIFF_SINGLE = {"attn.to_qkv_mlp_proj": "linear1", "attn.to_out": "linear2", "proj_mlp": "linear1", "proj_out": "linear2"}
SIDE = (("lora_A.default.weight", "A"), ("lora_B.default.weight", "B"), ("lora_A.weight", "A"), ("lora_B.weight", "B"),
        ("lora_down.weight", "A"), ("lora_up.weight", "B"), ("alpha", "alpha"))


def side_of(m):
    return "write" if m.endswith(WRITE) else "read" if m.endswith(READ) else None


def parse(key):
    """-> (module, part, kind) or None. part indexes q/k/v for diffusers' split attention."""
    kind = None
    for suf, k in SIDE:
        if key.endswith("." + suf):
            kind, key = k, key[: -len(suf) - 1]
            break
    if kind is None:
        return None
    for p in ("diffusion_model.", "base_model.model.", "transformer.", "model.diffusion_model."):
        if key.startswith(p):
            key = key[len(p):]
    m = re.match(r"^lora_(?:unet|transformer)_(double_blocks|single_blocks)_(\d+)_(.+)$", key)
    if m:
        rest = m.group(3)
        for a in ("img_attn", "txt_attn", "img_mlp", "txt_mlp"):
            if rest.startswith(a + "_"):
                rest = a + "." + rest[len(a) + 1:]
        return f"{m.group(1)}.{m.group(2)}.{rest}", None, kind
    m = re.match(r"^(double_blocks|single_blocks)\.(\d+)\.(.+)$", key)
    if m:
        return key, None, kind
    m = re.match(r"^transformer_blocks\.(\d+)\.(.+)$", key)
    if m and m.group(2) in DIFF_DOUBLE:
        mod, part = DIFF_DOUBLE[m.group(2)]
        return f"double_blocks.{m.group(1)}.{mod}", part, kind
    m = re.match(r"^single_transformer_blocks\.(\d+)\.(.+)$", key)
    if m and m.group(2) in DIFF_SINGLE:
        return f"single_blocks.{m.group(1)}.{DIFF_SINGLE[m.group(2)]}", None, kind
    return None


def factors(path, modules):
    from safetensors import safe_open
    t = {}
    with safe_open(str(path), "pt") as f:                              # torch reader: handles bf16; never pickle
        for k in f.keys():
            t[k] = f.get_tensor(k).float().numpy()
    groups, unmapped = {}, {}
    for k, v in t.items():
        p = parse(k)
        if p is None or p[0] not in modules:
            fam = re.sub(r"\d+", "N", k)
            unmapped[fam] = unmapped.get(fam, 0) + 1
            continue
        mod, part, kind = p
        groups.setdefault(mod, {}).setdefault(part, {})[kind] = v
    out, info = {}, {}
    for mod, parts in groups.items():
        As, Bs = [], []
        ok = True
        for part in sorted(parts, key=lambda x: -1 if x is None else x):
            d = parts[part]
            if "A" not in d or "B" not in d:
                ok = False
                break
            a, b = d["A"].astype(np.float64), d["B"].astype(np.float64)
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                ok = False
                break
            r = a.shape[0]
            sc = float(d["alpha"]) / r if "alpha" in d else 1.0
            As.append(a * sc); Bs.append(b)
        if not ok or not As:
            info[mod] = "incomplete"
            continue
        A = np.concatenate(As, 0)                                     # (sum r, d_in)
        B = np.zeros((sum(x.shape[0] for x in Bs), A.shape[0]))       # block diagonal for split q, k, v
        ro = co = 0
        for b in Bs:
            B[ro:ro + b.shape[0], co:co + b.shape[1]] = b
            ro += b.shape[0]; co += b.shape[1]
        side = side_of(mod)
        if side == "read":
            if A.shape[1] != W:
                info[mod] = f"read width {A.shape[1]}"; continue
            m = (np.linalg.qr(B)[1] @ A).T
        else:
            if B.shape[0] != W:
                info[mod] = f"write width {B.shape[0]}"; continue
            m = B @ np.linalg.qr(A.T)[1].T
        if not np.isfinite(m).all():
            info[mod] = "not finite"; continue
        u, s, _ = np.linalg.svd(m, full_matrices=False)
        out[mod + "|U"], out[mod + "|s"] = u[:, :K_KEEP].astype(np.float16), s.astype(np.float32)
        info[mod] = f"rank {m.shape[1]}"
    return out, info, unmapped


def fetch(url, dst, cap_mb=800):
    req = urllib.request.Request(url, headers=UA)
    h, n = hashlib.sha256(), 0
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
        if "text/html" in r.headers.get("Content-Type", ""):
            raise RuntimeError("got a web page, not a file")
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            n += len(b)
            if n > cap_mb << 20:
                raise RuntimeError("over the size cap")
            h.update(b); f.write(b)
    with open(dst, "rb") as f:
        import struct
        hl = struct.unpack("<Q", f.read(8))[0]
        if not (2 <= hl < 100 << 20) or f.read(1) != b"{":
            raise RuntimeError("not a safetensors file")
    return n, h.hexdigest().upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modules", type=Path, default=Path("/work/dec4/r1/meta_final_v1.json"))
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/d4/r4raw"))
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    modules = json.loads(a.modules.read_text())["modules"]
    items = [it for i, it in enumerate(json.loads(a.list.read_text())) if i % n == k]
    (a.out / "fac").mkdir(parents=True, exist_ok=True); (a.out / "fmt").mkdir(parents=True, exist_ok=True); a.tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, it in enumerate(items):
        fo, fm = a.out / "fac" / f"{it['key']}.npz", a.out / "fmt" / f"{it['key']}.json"
        if fm.exists():
            continue
        rec = {"key": it["key"], "id": it["id"]}
        raw = a.tmp / f"{it['key']}.safetensors"
        try:
            rec["bytes"], rec["sha256"] = fetch(it["url"], raw)
            rec["sha256_matches_listing"] = (rec["sha256"] == (it.get("sha256") or "").upper()) if it.get("sha256") else None
            arr, info, unm = factors(raw, set(modules))
            rec.update(layers_mapped=sum(1 for v in info.values() if v.startswith("rank")), layer_info=info,
                       unmapped_key_families=dict(sorted(unm.items(), key=lambda x: -x[1])[:12]), n_unmapped=sum(unm.values()))
            rec["readable"] = rec["layers_mapped"] > 0
            if rec["readable"]:
                tmp = a.out / "fac" / f"{it['key']}.tmp.npz"
                np.savez(tmp, **arr)
                tmp.replace(fo)
        except Exception as e:
            rec.update(readable=False, error=repr(e)[:300])
        finally:
            raw.unlink(missing_ok=True)
        fm.write_text(json.dumps(rec))
        print(f"{i + 1}/{len(items)} {it['key']}: readable={rec.get('readable')} layers={rec.get('layers_mapped')} "
              f"{rec.get('error', '')} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("R4 CONVERT DONE", a.shard, flush=True)


if __name__ == "__main__":
    main()
