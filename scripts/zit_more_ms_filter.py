"""More real Z-Image-Turbo LoRAs, stage 1: metadata filters on the ModelScope listing (no request, no file).

Reads results/zit/more/ms_raw.jsonl, writes ms_rows.json (rows in zit_meta's format, with `excluded`) and ms_report.json.
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Z = ROOT / "results/zit"
sys.path.insert(0, str(ROOT / "scripts"))
import zit_loose_screen as S

GENERIC = {"lora", "text-to-image", "LoRA"}


def norm(a):
    return re.sub(r"[^a-z0-9]", "", (a or "").lower())


def leaves(s):
    """Plain text of ModelScope's rich-text description (a JSON tree); the raw string if it is not JSON."""
    try:
        t = json.loads(s)
    except Exception:
        return s or ""
    out = []
    def walk(o):
        if isinstance(o, list):
            if len(o) >= 3 and o[0] == "span" and isinstance(o[1], dict) and o[1].get("data-type") == "leaf" and isinstance(o[2], str):
                out.append(o[2])
            for x in o:
                walk(x)
    walk(t)
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def main():
    sp = json.loads((Z / "zit_split.json").read_text())
    held = set(sp["test"]) | set(sp["val"]) | set(sp["utility_test"]) | set(sp["utility_val"]) | set(sp["unused"])
    held_auth = {norm(sp["author"][k].split(":", 1)[1]) for k in held if k in sp["author"]}
    rows, rep = [], Counter()
    for m in map(json.loads, open(Z / "more/ms_raw.jsonl")):
        v = m["versions"][0] if m["versions"] else {}
        files = [(f, s) for f, s in zip(v.get("files") or [], v.get("sizes") or []) if f.lower().endswith(".safetensors")]
        f = files[0] if files else None
        try:
            at = json.loads(m.get("aigc") or "{}")
        except Exception:
            at = {}
        tags = [t for t in (at.get("OfficialTags") or []) + (m.get("tags") or []) if t not in GENERIC]
        trig = [w for w in (m.get("trigger") or []) if isinstance(w, str) and w.strip()]
        cn = (m.get("cn") or "").strip()
        name = m["name"] if not cn or cn == m["name"] else f"{cn} ({m['name']})"
        r = dict(source="modelscope", id=f"ms:{m['path']}/{m['name']}", key="m" + re.sub(r"[^A-Za-z0-9]", "_", f"{m['path']}__{m['name']}"), name=name, version=v.get("name"),
                 author=m["path"], base=(m.get("base_model") or [""])[0], category=None, tags=tags, trained_words=trig,
                 description=(m.get("desc") or "")[:1500], version_description=leaves(v.get("desc") or "")[:600], sample_prompts=v.get("prompts") or [],
                 n_versions=m["n_versions"], downloads=m.get("downloads") or 0, published=m.get("created"), made_by=m.get("source"),
                 nsfw=None, real_person=False, public=m.get("visibility") == 5 and m.get("online") == 1 and m.get("published") == 1,
                 file=f[0] if f else None, size_mb=round(f[1] / 2 ** 20, 1) if f else None, sha256=None, revision=v.get("rev"),
                 page=f"https://www.modelscope.cn/models/{m['path']}/{m['name']}", licence=dict(license=m.get("license")))
        why = []
        if not r["public"]:
            why.append("not_public")
        if not r["file"]:
            why.append("no_safetensors_file")
        if r["size_mb"] and r["size_mb"] > 700:
            why.append("over_700mb")
        if "z-image-turbo" not in r["base"].lower():
            why.append("base_not_stated_turbo")
        if norm(r["author"]) in held_auth or norm(m.get("created_by")) in held_auth:
            why.append("test_or_validation_author")
        if m["path"] == "diffsynth-i2L-gallery":
            why.append("generated_by_image_to_lora_model")
        text = " ".join([r["name"], r["version"] or "", " ".join(tags), " ".join(trig), r["description"], r["version_description"]])
        r["card_has_text_beyond_name"] = bool(tags or len(r["description"]) > 20 or len(r["version_description"]) > 20)
        r["name_has_cjk"] = bool(re.search(r"[\u4e00-\u9fff]", r["name"]))
        if not why and S.RX.search(text):
            why.append("word_screen")
        r["excluded"] = why
        rows.append(r)
        rep["listed"] += 1
    first = Counter(r["excluded"][0] for r in rows if r["excluded"])
    el = [r for r in rows if not r["excluded"]]
    rep = dict(listed=len(rows), first_reason=dict(first), any_reason=dict(Counter(w for r in rows for w in r["excluded"])), eligible=len(el),
               eligible_authors=len({r["author"] for r in el}), eligible_trained_on_site=sum(r["made_by"] == "TRAINED_FROM_MODELSCOPE" for r in el),
               eligible_uploaded=sum(r["made_by"] == "USER_UPLOAD" for r in el),
               eligible_with_official_tags_or_description=sum(r["card_has_text_beyond_name"] for r in el),
               eligible_name_has_chinese=sum(r["name_has_cjk"] for r in el),
               eligible_tags_or_description_or_chinese_name=sum(r["card_has_text_beyond_name"] or r["name_has_cjk"] for r in el),
               eligible_size_gb=round(sum(r["size_mb"] or 0 for r in el) / 1024, 1),
               top_authors=Counter(r["author"] for r in el).most_common(10), held_out_author_names=len(held_auth))
    el.sort(key=lambda r: r["key"]); random.Random(20261222).shuffle(el)
    (Z / "more/ms_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (Z / "more/ms_eligible.json").write_text(json.dumps(el, ensure_ascii=False, indent=1))
    (Z / "more/ms_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
