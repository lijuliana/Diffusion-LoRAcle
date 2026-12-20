"""N1b step 1: Civitai metadata for LoRAs on other base models (concept vocabulary) and the klein roster (hold-out).

For each base model, pages through /api/v1/models (types=LORA, sort Most Downloaded) and keeps, per model:
id, name, tags, nsfw, poi, type, and per version: base model, trained words, download count. No images are fetched.
The API token is read from the CIVITAI_TOKEN environment variable and never written anywhere.

  CIVITAI_TOKEN=... python scripts/n1b_civitai_meta.py --out data_cache/n1b --cap 20000
"""
import argparse, json, os, time, urllib.parse, urllib.request
from pathlib import Path

CONCEPT_BASES = ["SDXL 1.0", "Pony", "Illustrious", "SD 1.5", "Flux.1 D", "Flux.1 S", "NoobAI"]
HOLDOUT_BASES = ["Flux.2 Klein 4B", "Flux.2 Klein 4B-base", "Flux.2 Klein 9B", "Flux.2 Klein 9B-base"]


def get(url, token, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": "ditloracle-research"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            wait = 5 * 2 ** k
            print(f"  retry {k + 1} after {wait}s: {e!r}"[:200], flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def slim(m):
    return {"id": m["id"], "name": m.get("name"), "type": m.get("type"), "nsfw": m.get("nsfw"), "poi": m.get("poi"),
            "tags": m.get("tags", []),
            "versions": [{"baseModel": v.get("baseModel"), "trainedWords": v.get("trainedWords", []),
                          "downloads": (v.get("stats") or {}).get("downloadCount")} for v in m.get("modelVersions", [])],
            "downloads": (m.get("stats") or {}).get("downloadCount")}


def crawl(base, token, out, cap, include_nsfw):
    path = out / f"civitai_{base.replace(' ', '_').replace('.', '')}.jsonl"
    seen = set()
    if path.exists():
        seen = {json.loads(l)["id"] for l in open(path)}
    q = {"types": "LORA", "baseModels": base, "sort": "Most Downloaded", "limit": 100}
    if not include_nsfw:
        q["nsfw"] = "false"
    url = "https://civitai.com/api/v1/models?" + urllib.parse.urlencode(q)
    n_new = 0
    with open(path, "a") as f:
        while url and len(seen) < cap:
            d = get(url, token)
            for m in d.get("items", []):
                if m["id"] in seen:
                    continue
                seen.add(m["id"]); n_new += 1
                f.write(json.dumps(slim(m)) + "\n")
            url = (d.get("metadata") or {}).get("nextPage")
            time.sleep(0.4)
            if len(seen) % 1000 < 100:
                print(f"{base}: {len(seen)}", flush=True)
    print(f"DONE {base}: {len(seen)} models ({n_new} new) -> {path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=20000)
    a = ap.parse_args()
    token = os.environ["CIVITAI_TOKEN"]
    a.out.mkdir(parents=True, exist_ok=True)
    for b in HOLDOUT_BASES:          # the hold-out roster needs every model, NSFW included, so nothing near them leaks
        crawl(b, token, a.out, 100000, include_nsfw=True)
    for b in CONCEPT_BASES:
        crawl(b, token, a.out, a.cap, include_nsfw=False)
    print("ALL DONE", flush=True)
