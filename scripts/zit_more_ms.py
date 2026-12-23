"""More real Z-Image-Turbo LoRAs, stage 1: list ModelScope's public model listing (LoRA, base Z-Image-Turbo).

Public metadata only: no token, no login, generic user agent, one request a second. No model file is fetched.
Writes results/zit/more/ms_raw.jsonl with the fields the filters need (one row per model, latest version).

  python scripts/zit_more_ms.py
"""
import json, sys, time, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results/zit/more"
UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)", "Content-Type": "application/json"}
URL = "https://www.modelscope.cn/api/v1/dolphin/models"
CRIT = [{"category": "sub_vision_foundation", "predicate": "contains", "values": ["Z_IMAGE_TURBO"], "sub_values": []},
        {"category": "aigc_type", "predicate": "contains", "values": ["LoRA"], "sub_values": []}]


def page(n, size, sort):
    body = json.dumps({"PageSize": size, "PageNumber": n, "SortBy": sort, "Target": "", "SingleCriterion": [], "Criterion": CRIT, "Name": ""}).encode()
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, data=body, headers=UA, method="PUT"), timeout=90) as r:
                return json.loads(r.read())["Data"]["Model"]
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                sys.exit(f"refused with HTTP {e.code} on page {n}; stopping, not retried")
            time.sleep(3 * 2 ** k)
        except Exception:
            time.sleep(3 * 2 ** k)
    return None


def slim(m):
    mi = m.get("MuseInfo") or {}
    vs = mi.get("versions") or []
    def vrow(v):
        mv = v.get("modelVersion") or {}
        st = v.get("stats") or {}
        return dict(id=v.get("id"), name=mv.get("showName"), rev=mv.get("versionName"), created=mv.get("gmtCreate"), desc=(mv.get("description") or "")[:600],
                    files=st.get("fileList"), sizes=st.get("fileSizes"), trigger=mv.get("triggerWords"), fmt=mv.get("format"),
                    base=mv.get("stableDiffusionSubVersion"), prompts=[c.get("prompt") for c in (v.get("coverImages") or []) if c.get("prompt")][:3],
                    n_covers=len(v.get("coverImages") or []))
    return dict(path=m.get("Path"), name=m.get("Name"), cn=m.get("ChineseName"), desc=(m.get("Description") or "")[:1500], aigc=m.get("AigcAttributes"),
                aigc_type=m.get("AigcType"), base_model=m.get("BaseModel"), sub=m.get("SubVisionFoundation"), tags=m.get("Tags"), trigger=m.get("TriggerWords"),
                created_by=m.get("CreatedBy"), created=m.get("CreatedTime"), updated=m.get("LastUpdatedTime"), downloads=m.get("Downloads"),
                visibility=m.get("Visibility"), online=m.get("IsOnline"), published=m.get("IsPublished"), accessible=m.get("IsAccessible"),
                libraries=m.get("Libraries"), license=m.get("License"), source=m.get("ModelSource"), storage=m.get("StorageSize"),
                muse_tags=mi.get("tags"), n_versions=len(vs), versions=[vrow(v) for v in vs[:1]] + [vrow(v) for v in vs[-1:]] if vs else [],
                keys=sorted(k for k in m if "nsfw" in k.lower() or "sensitive" in k.lower() or "audit" in k.lower() or "risk" in k.lower()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "ms_raw.jsonl"
    if raw.exists():
        sys.exit(f"{raw} exists; not overwritten")
    seen, total, size = {}, None, 100
    for sort in ("GmtCreate", "Default"):                      # two orders, so a page shift during listing loses nothing
        n = 1
        while True:
            d = page(n, size, sort)
            if d is None:
                print(f"gave up on page {n} ({sort})", flush=True); break
            total = d.get("TotalCount")
            ms = d.get("Models") or []
            for m in ms:
                seen.setdefault(f"{m.get('Path')}/{m.get('Name')}", slim(m))
            if n % 10 == 0:
                print(f"{sort} page {n}, got {len(ms)}, unique {len(seen)} of {total}", flush=True)
            if len(ms) < size or n * size >= (total or 0) + size:
                break
            n += 1; time.sleep(1.0)
        if total and len(seen) >= total:
            break
    with open(raw, "w") as f:
        for r in seen.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"listed {len(seen)} of {total}")


if __name__ == "__main__":
    main()
