"""Result 4, step 1: list every public klein-4B LoRA on Civitai and the Hugging Face Hub with its card text.

Public metadata only: no token, no login, generic user agent. No model file is fetched here.
Output: r4_meta.json (every listed LoRA with filters applied and the card text), r4_meta_report.json (counts).

  python r4_meta.py --out DIR
"""
import argparse, html, http.client, json, re, time, urllib.parse, urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)"}
CIV_BASES = ["Flux.2 Klein 4B", "Flux.2 Klein 4B-base"]
HF_BASES = ["black-forest-labs/FLUX.2-klein-base-4B", "black-forest-labs/FLUX.2-klein-4B"]
CATS = ["character", "style", "celebrity", "concept", "clothing", "base model", "poses", "background", "tool", "buildings",
        "vehicle", "objects", "animal", "action", "assets"]
MAX_MB = 700


def get(url, as_json=True, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                b = r.read()
                return json.loads(b) if as_json else b.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return None
            time.sleep(3 * 2 ** k)
        except Exception:
            time.sleep(3 * 2 ** k)
    return None


def head_no_follow(url):
    u = urllib.parse.urlsplit(url)
    c = http.client.HTTPSConnection(u.netloc, timeout=30)
    try:
        c.request("GET", u.path + ("?" + u.query if u.query else ""), headers=UA)
        r = c.getresponse()
        return r.status, r.getheader("Location") or ""
    finally:
        c.close()


def strip_html(s):
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def civitai(rep):
    models = {}
    for b in CIV_BASES:
        url = "https://civitai.com/api/v1/models?" + urllib.parse.urlencode({"types": "LORA", "baseModels": b, "sort": "Most Downloaded", "limit": 100, "nsfw": "true"})
        while url:
            d = get(url)
            if not d:
                break
            for m in d.get("items", []):
                models[m["id"]] = m
            url = (d.get("metadata") or {}).get("nextPage"); time.sleep(0.4)
    rep["civitai_models"] = len(models)
    rows = []
    for m in models.values():
        vs = [v for v in m.get("modelVersions", []) if v.get("baseModel") in CIV_BASES]
        if not vs:
            continue
        v = sorted(vs, key=lambda v: (-((v.get("stats") or {}).get("downloadCount") or 0), v["id"]))[0]
        fs = [f for f in v.get("files", []) if f.get("type") == "Model" and f.get("name", "").lower().endswith(".safetensors")
              and (f.get("metadata") or {}).get("format") == "SafeTensor" and f.get("pickleScanResult") == "Success" and f.get("virusScanResult") == "Success"]
        f = next((x for x in fs if x.get("primary")), fs[0] if fs else None)
        cat = next((t for t in m.get("tags", []) if t in CATS), None)
        rows.append(dict(source="civitai", id=f"civitai:{m['id']}:{v['id']}", name=m.get("name"), version=v.get("name"),
                         author=(m.get("creator") or {}).get("username"), base=v.get("baseModel"), category=cat, tags=m.get("tags", []),
                         trained_words=[w.strip() for w in (v.get("trainedWords") or []) if w.strip()],
                         description=strip_html(m.get("description"))[:1500], version_description=strip_html(v.get("description"))[:600],
                         downloads=(v.get("stats") or {}).get("downloadCount") or 0,
                         nsfw=bool(m.get("nsfw")) or (m.get("nsfwLevel") or 0) > 3 or (v.get("nsfwLevel") or 0) > 3 or bool(m.get("minor")),
                         real_person=bool(m.get("poi")) or cat == "celebrity",
                         public=(m.get("availability"), v.get("availability")) == ("Public", "Public") and not (v.get("paidAccess") or m.get("hasActivePaidAccess")),
                         file=f.get("name") if f else None, size_mb=round(f["sizeKB"] / 1024, 1) if f else None,
                         sha256=(f.get("hashes") or {}).get("SHA256") if f else None, url=f.get("downloadUrl") if f else None,
                         page=f"https://civitai.com/models/{m['id']}?modelVersionId={v['id']}",
                         licence=dict(allowNoCredit=m.get("allowNoCredit"), allowCommercialUse=m.get("allowCommercialUse"),
                                      allowDerivatives=m.get("allowDerivatives"))))
    return rows


def hub(rep):
    rows, seen = [], set()
    for b in HF_BASES:
        url = "https://huggingface.co/api/models?" + urllib.parse.urlencode({"filter": f"base_model:adapter:{b}", "limit": 1000, "full": "true"})
        for m in get(url) or []:
            if m["id"] in seen:
                continue
            seen.add(m["id"])
            info = get(f"https://huggingface.co/api/models/{urllib.parse.quote(m['id'], safe='/')}") or {}
            sib = [s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".safetensors") and "/" not in s["rfilename"]]
            pick = "pytorch_lora_weights.safetensors" if "pytorch_lora_weights.safetensors" in sib else (sorted(sib, key=lambda x: (len(x), x))[0] if sib else None)
            card = get(f"https://huggingface.co/{m['id']}/raw/main/README.md", as_json=False) or ""
            cd = info.get("cardData") or {}
            tags = info.get("tags", [])
            ip = cd.get("instance_prompt")
            rows.append(dict(source="hub", id=f"hub:{m['id']}", name=m["id"].split("/")[-1], author=m["id"].split("/")[0], base=b, category=None,
                             tags=[t for t in tags if ":" not in t][:30], trained_words=[ip] if isinstance(ip, str) and ip.strip() else [],
                             description=re.sub(r"\s+", " ", re.sub(r"^---.*?---", "", card, flags=re.S)).strip()[:1500], version_description="",
                             downloads=info.get("downloads", 0), nsfw="not-for-all-audiences" in tags, real_person=False,
                             public=not info.get("gated") and not info.get("private"), file=pick, size_mb=None, sha256=None,
                             url=f"https://huggingface.co/{m['id']}/resolve/main/{urllib.parse.quote(pick)}" if pick else None,
                             page=f"https://huggingface.co/{m['id']}", licence=dict(license=cd.get("license"))))
            time.sleep(0.2)
    rep["hub_models"] = len(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {}
    rows = civitai(rep) + hub(rep)
    for r in rows:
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
        if not why and r["source"] == "civitai":
            try:
                st, loc = head_no_follow(r["url"])
            except Exception:
                st, loc = -1, ""
            p = urllib.parse.urlsplit(loc).path.lower()
            if not (st in (301, 302, 303, 307, 308) and loc and "/login" not in p and p.endswith(".safetensors")):
                why.append("needs_login")
            time.sleep(0.3)
        r["excluded"] = why
    for src in ("civitai", "hub"):
        sub = [r for r in rows if r["source"] == src]
        rep[src] = {"listed": len(sub), "eligible": sum(not r["excluded"] for r in sub)}
        for r in sub:
            for w in r["excluded"]:
                rep[src][w] = rep[src].get(w, 0) + 1
    (a.out / "r4_meta.json").write_text(json.dumps(rows, indent=1))
    (a.out / "r4_meta_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
