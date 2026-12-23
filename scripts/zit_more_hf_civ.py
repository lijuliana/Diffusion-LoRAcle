"""More real Z-Image-Turbo LoRAs, stage 1: Hugging Face repos the Dec 20 filter missed and Civitai models listed since.

Public metadata only, no token, generic user agent. No model file is fetched.
  python scripts/zit_more_hf_civ.py hf     # results/zit/more/hf_cand.jsonl (candidate repo ids with tags)
  python scripts/zit_more_hf_civ.py civ    # results/zit/more/civ_new_raw.jsonl (models whose id is not in civ_raw.jsonl)
"""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

Z = Path(__file__).resolve().parent.parent / "results/zit"
OUT = Z / "more"
UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)"}


def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return json.loads(r.read()), r.headers.get("Link")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 429):
                print(f"HTTP {e.code} on {url[:120]}; not retried", flush=True)
                return None, None
            time.sleep(3 * 2 ** k)
        except Exception:
            time.sleep(3 * 2 ** k)
    return None, None


def hf():
    old = {json.loads(l)["id"].split(":", 1)[1] for l in open(Z / "hub_raw.jsonl")}
    cand = {}
    qs = [("filter", "base_model:Tongyi-MAI/Z-Image-Turbo"), ("filter", "base_model:adapter:Tongyi-MAI/Z-Image-Turbo"),
          ("filter", "base_model:Tongyi-MAI/Z-Image"), ("search", "z-image"), ("search", "zimage"), ("search", "z_image"),
          ("search", "zit lora"), ("search", "z-image-turbo"), ("search", "zturbo"), ("search", "zimageturbo")]
    for kind, q in qs:
        url = "https://huggingface.co/api/models?" + urllib.parse.urlencode({kind: q, "limit": 1000})
        n = 0
        while url:
            d, link = get(url)
            if d is None:
                break
            for m in d:
                c = cand.setdefault(m["id"], dict(id=m["id"], tags=m.get("tags", []), created=m.get("createdAt"), downloads=m.get("downloads"),
                                                  private=m.get("private"), via=[]))
                c["via"].append(f"{kind}:{q}")
            n += len(d)
            mt = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
            url = mt.group(1) if mt else None
            time.sleep(0.5)
        print(f"{kind}:{q} listed {n}; candidates {len(cand)}", flush=True)
    with open(OUT / "hf_cand.jsonl", "w") as f:
        for c in cand.values():
            c["in_dec20"] = c["id"] in old
            f.write(json.dumps(c) + "\n")
    print("candidates", len(cand), "not in Dec 20 listing", sum(not c["in_dec20"] for c in cand.values()))


def civ():
    old = {json.loads(l)["id"] for l in open(Z / "civ_raw.jsonl")}
    url = "https://civitai.com/api/v1/models?" + urllib.parse.urlencode({"types": "LORA", "baseModels": "ZImageTurbo", "sort": "Newest", "limit": 100, "nsfw": "true"})
    new, pages, stale = {}, 0, 0
    while url and pages < 60:
        d, _ = get(url)
        if not d:
            print("listing stopped early", flush=True); break
        items = d.get("items", [])
        fresh = [m for m in items if m["id"] not in old]
        for m in fresh:
            new[m["id"]] = m
        stale = stale + 1 if not fresh else 0
        pages += 1
        print(f"page {pages}: {len(items)} items, {len(fresh)} not in Dec 20 listing, total new {len(new)}", flush=True)
        if stale >= 5:                                       # five pages in a row with nothing new
            break
        url = (d.get("metadata") or {}).get("nextPage"); time.sleep(0.6)
    with open(OUT / "civ_new_raw.jsonl", "w") as f:
        for m in new.values():
            f.write(json.dumps(m) + "\n")
    print("new civitai models", len(new))


if __name__ == "__main__":
    {"hf": hf, "civ": civ}[sys.argv[1]]()
