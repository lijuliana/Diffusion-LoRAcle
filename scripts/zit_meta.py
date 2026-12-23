"""Z-Image-Turbo community LoRAs, gate A0: list every public LoRA on Civitai and the Hugging Face Hub with its card text.

Public metadata only: no token, no login, generic user agent. No model file is fetched here.
Filters (design note 2026-12-20): a .safetensors file, not NSFW by flag or level, not a real person (site flag),
public, at most 700 MB, one version per model (the latest), one copy per file hash.
Output: zit_meta.json (every listed LoRA, with `excluded` reasons and the card text), zit_meta_report.json (counts).

  python scripts/zit_meta.py --out results/zit
"""
import argparse, html, json, re, time, urllib.parse, urllib.request
from collections import Counter
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)"}
CIV_BASES = ["ZImageTurbo"]
HF_BASES = ["Tongyi-MAI/Z-Image-Turbo"]
CATS = ["character", "style", "celebrity", "concept", "clothing", "base model", "poses", "background", "tool", "buildings",
        "vehicle", "objects", "animal", "action", "assets"]
MAX_MB = 700


def get(url, as_json=True, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                b = r.read()
                return json.loads(b) if as_json else b.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return None
            time.sleep(3 * 2 ** k)
        except Exception:
            time.sleep(3 * 2 ** k)
    return None


def strip_html(s):
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def civitai(rep, out):
    raw = out / "civ_raw.jsonl"
    models = {}
    if raw.exists():
        for l in open(raw):
            m = json.loads(l); models[m["id"]] = m
    else:
        pages = 0
        with open(raw, "w") as f:
            for b in CIV_BASES:
                url = "https://civitai.com/api/v1/models?" + urllib.parse.urlencode(
                    {"types": "LORA", "baseModels": b, "sort": "Most Downloaded", "limit": 100, "nsfw": "true"})
                while url:
                    d = get(url)
                    if not d:
                        rep["civitai_listing_stopped_early"] = True
                        break
                    for m in d.get("items", []):
                        if m["id"] not in models:
                            models[m["id"]] = m; f.write(json.dumps(m) + "\n")
                    url = (d.get("metadata") or {}).get("nextPage"); pages += 1; time.sleep(0.4)
                    if pages % 10 == 0:
                        print(f"civitai pages {pages}, models {len(models)}", flush=True)
    rep["civitai_models"] = len(models)
    rows = []
    for m in models.values():
        vs = [v for v in m.get("modelVersions", []) if v.get("baseModel") in CIV_BASES]
        if not vs:
            continue
        v = sorted(vs, key=lambda v: (v.get("publishedAt") or v.get("createdAt") or "", v["id"]))[-1]      # the latest version
        fs = [f for f in v.get("files", []) if f.get("type") == "Model" and f.get("name", "").lower().endswith(".safetensors")
              and (f.get("metadata") or {}).get("format") == "SafeTensor" and f.get("pickleScanResult") == "Success" and f.get("virusScanResult") == "Success"]
        f = next((x for x in fs if x.get("primary")), fs[0] if fs else None)
        cat = next((t for t in m.get("tags", []) if t in CATS), None)
        prompts = [((im.get("meta") or {}).get("prompt") or "")[:400] for im in v.get("images", [])[:6]]
        rows.append(dict(source="civitai", id=f"civitai:{m['id']}:{v['id']}", name=m.get("name"), version=v.get("name"),
                         author=(m.get("creator") or {}).get("username"), base=v.get("baseModel"), category=cat, tags=m.get("tags", []),
                         trained_words=[w.strip() for w in (v.get("trainedWords") or []) if w.strip()],
                         description=strip_html(m.get("description"))[:1500], version_description=strip_html(v.get("description"))[:600],
                         sample_prompts=[p for p in prompts if p][:3], n_versions=len(vs),
                         downloads=(v.get("stats") or {}).get("downloadCount") or 0, published=v.get("publishedAt") or v.get("createdAt"),
                         nsfw=bool(m.get("nsfw")) or (m.get("nsfwLevel") or 0) > 3 or (v.get("nsfwLevel") or 0) > 3 or bool(m.get("minor")),
                         real_person=bool(m.get("poi")) or cat == "celebrity",
                         public=(m.get("availability"), v.get("availability")) == ("Public", "Public") and not (v.get("paidAccess") or m.get("hasActivePaidAccess")),
                         file=f.get("name") if f else None, file_id=f.get("id") if f else None, size_mb=round(f["sizeKB"] / 1024, 1) if f else None,
                         sha256=(f.get("hashes") or {}).get("SHA256") if f else None, url=f.get("downloadUrl") if f else None,
                         page=f"https://civitai.com/models/{m['id']}?modelVersionId={v['id']}",
                         licence=dict(allowNoCredit=m.get("allowNoCredit"), allowCommercialUse=m.get("allowCommercialUse"),
                                      allowDerivatives=m.get("allowDerivatives"))))
    return rows


def hub(rep, out):
    raw = out / "hub_raw.jsonl"
    if raw.exists():
        return [json.loads(l) for l in open(raw)]
    rows, seen = [], set()
    with open(raw, "w") as fh:
        for b in HF_BASES:
            url = "https://huggingface.co/api/models?" + urllib.parse.urlencode({"filter": f"base_model:adapter:{b}", "limit": 1000, "full": "true"})
            lst = get(url) or []
            rep["hub_listed"] = len(lst)
            for i, m in enumerate(lst):
                if m["id"] in seen:
                    continue
                seen.add(m["id"])
                info = get(f"https://huggingface.co/api/models/{urllib.parse.quote(m['id'], safe='/')}?blobs=true") or {}
                sib = [s for s in info.get("siblings", []) if s["rfilename"].endswith(".safetensors") and "/" not in s["rfilename"]]
                names = [s["rfilename"] for s in sib]
                pick = "pytorch_lora_weights.safetensors" if "pytorch_lora_weights.safetensors" in names else (sorted(names, key=lambda x: (len(x), x))[0] if names else None)
                ps = next((s for s in sib if s["rfilename"] == pick), {})
                card = get(f"https://huggingface.co/{m['id']}/raw/main/README.md", as_json=False) or ""
                cd = info.get("cardData") or {}
                tags = info.get("tags", [])
                ip = cd.get("instance_prompt")
                wd = [w.get("text") for w in (cd.get("widget") or []) if isinstance(w, dict) and isinstance(w.get("text"), str)]
                r = dict(source="hub", id=f"hub:{m['id']}", name=m["id"].split("/")[-1], version=None, author=m["id"].split("/")[0], base=b, category=None,
                         tags=[t for t in tags if ":" not in t][:30], trained_words=[ip] if isinstance(ip, str) and ip.strip() else [],
                         description=re.sub(r"\s+", " ", re.sub(r"^---.*?---", "", card, flags=re.S)).strip()[:1500], version_description="",
                         sample_prompts=[w[:400] for w in wd[:3]], n_versions=1,
                         downloads=info.get("downloads", 0), published=info.get("createdAt"), nsfw="not-for-all-audiences" in tags, real_person=False,
                         public=not info.get("gated") and not info.get("private"), file=pick, file_id=None,
                         size_mb=round(ps["size"] / 2 ** 20, 1) if ps.get("size") else None, sha256=(ps.get("lfs") or {}).get("sha256"),
                         url=f"https://huggingface.co/{m['id']}/resolve/main/{urllib.parse.quote(pick)}" if pick else None,
                         page=f"https://huggingface.co/{m['id']}", licence=dict(license=cd.get("license")))
                rows.append(r); fh.write(json.dumps(r) + "\n")
                time.sleep(0.15)
                if i % 100 == 0:
                    print(f"hub {i} of {len(lst)}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {}
    rows = civitai(rep, a.out) + hub(rep, a.out)
    rep["hub_models"] = sum(r["source"] == "hub" for r in rows)
    seen_hash = {}
    for r in sorted(rows, key=lambda r: (r["source"] != "civitai", -(r["downloads"] or 0), r["id"])):     # Civitai copy kept over a Hub copy
        why = []
        if not r["file"]:
            why.append("no_safetensors_file")
        if r["nsfw"]:
            why.append("nsfw")
        if r["real_person"]:
            why.append("real_person")
        if not r["public"]:
            why.append("not_public")
        if r["size_mb"] and r["size_mb"] > MAX_MB:
            why.append("over_700mb")
        h = (r["sha256"] or "").lower()
        if h and not why:
            if h in seen_hash:
                why.append("duplicate_file_hash")
            else:
                seen_hash[h] = r["id"]
        r["excluded"] = why
    for src in ("civitai", "hub"):
        sub = [r for r in rows if r["source"] == src]
        el = [r for r in sub if not r["excluded"]]
        d = {"listed": len(sub), "eligible": len(el), "eligible_authors": len({r["author"] for r in el}),
             "first_reason": dict(Counter(r["excluded"][0] for r in sub if r["excluded"])),
             "any_reason": dict(Counter(w for r in sub for w in r["excluded"])),
             "eligible_by_category": dict(Counter(r["category"] or "none" for r in el).most_common()),
             "eligible_with_trained_words": sum(bool(r["trained_words"]) for r in el),
             "eligible_with_description_over_100_chars": sum(len(r["description"]) > 100 for r in el),
             "eligible_with_sample_prompt": sum(bool(r["sample_prompts"]) for r in el),
             "eligible_no_card_text": sum(len(r["description"]) <= 20 and not r["trained_words"] and not r["sample_prompts"] for r in el),
             "eligible_size_gb": round(sum(r["size_mb"] or 0 for r in el) / 1024, 1),
             "other_versions_dropped": sum(r["n_versions"] - 1 for r in sub)}
        rep[src] = d
    rep["eligible_total"] = rep["civitai"]["eligible"] + rep["hub"]["eligible"]
    (a.out / "zit_meta.json").write_text(json.dumps(rows, indent=1))
    (a.out / "zit_meta_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
