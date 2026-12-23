"""More real Z-Image-Turbo LoRAs, stage 1: repo info and card for Hugging Face candidates not in the Dec 20 listing.

Public metadata only, no token. Skips repos that are quantisations, full pipelines, or adapters of a named non-Z-Image base.
Same row format as zit_meta.hub. Stops at the first HTTP 429 (not retried).
  python scripts/zit_more_hf_info.py        # results/zit/more/hf_rows.jsonl
"""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results/zit/more"
UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)"}


class Refused(Exception):
    pass


def get(url, as_json=True):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                b = r.read()
                return json.loads(b) if as_json else b.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise Refused(url)
            if e.code in (401, 403, 404):
                return None
            time.sleep(3 * 2 ** k)
        except Exception:
            time.sleep(3 * 2 ** k)
    return None


def plausible(c):
    t = [x.lower() for x in c["tags"]]
    if "gguf" in t or "mlx" in t or "onnx" in t or any(x.startswith(("base_model:quantized", "diffusers:")) for x in t):
        return False
    ad = [x for x in t if x.startswith("base_model:adapter:")]
    if ad and not any("z-image" in x or "z_image" in x or "zimage" in x for x in ad):
        return False
    return not c.get("private")


def main():
    cand = [c for c in map(json.loads, open(OUT / "hf_cand.jsonl")) if not c["in_dec20"]]
    todo = [c for c in cand if plausible(c)]
    out = OUT / "hf_rows.jsonl"
    done = {json.loads(l)["repo"] for l in open(out)} if out.exists() else set()
    print(f"candidates {len(cand)}, plausible {len(todo)}, done {len(done)}", flush=True)
    with open(out, "a") as fh:
        for i, c in enumerate(todo):
            if c["id"] in done:
                continue
            try:
                info = get(f"https://huggingface.co/api/models/{urllib.parse.quote(c['id'], safe='/')}?blobs=true") or {}
                time.sleep(0.6)
                sib = [s for s in info.get("siblings", []) if s["rfilename"].endswith(".safetensors")]
                root = [s for s in sib if "/" not in s["rfilename"]]
                names = [s["rfilename"] for s in root]
                pick = "pytorch_lora_weights.safetensors" if "pytorch_lora_weights.safetensors" in names else (sorted(names, key=lambda x: (len(x), x))[0] if names else None)
                ps = next((s for s in root if s["rfilename"] == pick), {})
                card = ""
                if pick and (ps.get("size") or 0) <= 700 * 2 ** 20:
                    card = get(f"https://huggingface.co/{c['id']}/raw/main/README.md", as_json=False) or ""
                    time.sleep(0.6)
            except Refused as e:
                print(f"HTTP 429 at {i}; stopped, not retried", flush=True)
                break
            cd = info.get("cardData") or {}
            tags = info.get("tags", c["tags"])
            ip = cd.get("instance_prompt")
            wd = [w.get("text") for w in (cd.get("widget") or []) if isinstance(w, dict) and isinstance(w.get("text"), str)]
            bm = cd.get("base_model")
            r = dict(source="hub", repo=c["id"], id=f"hub:{c['id']}", name=c["id"].split("/")[-1], version=None, author=c["id"].split("/")[0],
                     base=bm, category=None, tags=[t for t in tags if ":" not in t][:30], all_tags=tags[:60], trained_words=[ip] if isinstance(ip, str) and ip.strip() else [],
                     description=re.sub(r"\s+", " ", re.sub(r"^---.*?---", "", card, flags=re.S)).strip()[:1500], version_description="",
                     sample_prompts=[w[:400] for w in wd[:3]], n_versions=1, downloads=info.get("downloads", 0), published=info.get("createdAt"),
                     nsfw="not-for-all-audiences" in tags, real_person=False, public=bool(info) and not info.get("gated") and not info.get("private"),
                     file=pick, file_id=None, size_mb=round(ps["size"] / 2 ** 20, 1) if ps.get("size") else None, sha256=(ps.get("lfs") or {}).get("sha256"),
                     n_safetensors=len(sib), n_root_safetensors=len(root), sub_safetensors=[(s["rfilename"], s.get("size")) for s in sib if "/" in s["rfilename"]][:5],
                     url=f"https://huggingface.co/{c['id']}/resolve/main/{urllib.parse.quote(pick)}" if pick else None,
                     page=f"https://huggingface.co/{c['id']}", licence=dict(license=cd.get("license")), via=c["via"], found=bool(info))
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 200 == 0:
                print(f"{i} of {len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
