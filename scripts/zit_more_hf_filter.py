"""More real Z-Image-Turbo LoRAs, stage 1: metadata filters on the Hugging Face repos the Dec 20 filter missed (no request).

Reads results/zit/more/hf_rows.jsonl; writes hf_eligible.json and hf_report.json.
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Z = ROOT / "results/zit"
sys.path.insert(0, str(ROOT / "scripts"))
import zit_loose_screen as S


def norm(a):
    return re.sub(r"[^a-z0-9]", "", (a or "").lower())


def main():
    sp = json.loads((Z / "zit_split.json").read_text())
    held = set(sp["test"]) | set(sp["val"]) | set(sp["utility_test"]) | set(sp["utility_val"]) | set(sp["unused"])
    held_auth = {norm(sp["author"][k].split(":", 1)[1]) for k in held if k in sp["author"]}
    pool = set()
    for l in open(Z / "civ_raw.jsonl"):
        for v in json.loads(l).get("modelVersions", []):
            for f in v.get("files", []):
                pool.add(((f.get("hashes") or {}).get("SHA256") or "").lower())
    pool |= {(json.loads(l).get("sha256") or "").lower() for l in open(Z / "hub_raw.jsonl")}
    pool.discard("")
    rows = [json.loads(l) for l in open(Z / "more/hf_rows.jsonl")]
    rep, keep, seen = Counter(), [], set()
    for r in sorted(rows, key=lambda r: (-(r["downloads"] or 0), r["id"])):
        tags = [t.lower() for t in r.get("all_tags") or []]
        bm = r.get("base")
        bm = [bm] if isinstance(bm, str) else [b for b in (bm or []) if isinstance(b, str)]
        stated = " ".join(bm + [t for t in tags if t.startswith("base_model:")]).lower()
        blob = " ".join([r["name"], r["file"] or "", r["description"][:1500]]).lower()
        is_lora = "lora" in tags or any(t.startswith("base_model:adapter:") for t in tags) or re.search(r"lora|lokr|loha", r["name"].lower() + " " + (r["file"] or "").lower()) \
            or re.search(r"(?<![a-z])lora(?![a-z])", r["description"].lower())
        turbo_stated = "z-image-turbo" in stated or "z_image_turbo" in stated
        turbo_named = bool(re.search(r"z[-_ ]?image[-_ ]?turbo|zimageturbo|(?<![a-z0-9])zit(?![a-z0-9])|z[-_ ]?turbo", blob))
        other_base = bool(stated) and not turbo_stated
        why = None
        if not r.get("found"):
            why = "repo_not_readable"
        elif not r["public"]:
            why = "not_public_or_gated"
        elif not r["file"]:
            why = "no_root_safetensors_file"
        elif r["size_mb"] and r["size_mb"] > 700:
            why = "over_700mb"
        elif not is_lora:
            why = "not_a_lora_by_card"
        elif other_base and "z-image" in stated:
            why = "states_z_image_not_turbo"
        elif other_base:
            why = "states_another_base_model"
        elif not (turbo_stated or turbo_named):
            why = "turbo_not_stated"
        elif r["nsfw"]:
            why = "nsfw_tag"
        elif norm(r["author"]) in held_auth:
            why = "test_or_validation_author"
        elif not r["sha256"]:
            why = "no_file_hash"
        elif r["sha256"].lower() in pool:
            why = "file_hash_already_held"
        elif r["sha256"].lower() in seen:
            why = "duplicate_file_hash"
        elif len(r["description"]) <= 20 and not r["trained_words"] and not r["sample_prompts"]:
            why = "empty_card"
        elif S.RX.search(" | ".join([r["name"]] + [str(t) for t in r["tags"]] + [str(t) for t in r["trained_words"]])):
            why = "word_screen"
        rep[why or "eligible"] += 1
        if not why:
            seen.add(r["sha256"].lower())
            r["key"] = "h" + re.sub(r"[^A-Za-z0-9]", "_", r["repo"])
            r["turbo_stated_in_metadata"] = turbo_stated
            keep.append(r)
    keep.sort(key=lambda r: r["key"]); random.Random(20261222).shuffle(keep)
    out = dict(rows=len(rows), reasons=dict(rep.most_common()), eligible=len(keep), eligible_authors=len({r["author"] for r in keep}),
               eligible_turbo_stated_in_metadata=sum(r["turbo_stated_in_metadata"] for r in keep),
               eligible_size_gb=round(sum(r["size_mb"] or 0 for r in keep) / 1024, 1), top_authors=Counter(r["author"] for r in keep).most_common(10),
               created_since_dec20=sum((r["published"] or "") >= "2026-12-20" for r in keep))
    (Z / "more/hf_eligible.json").write_text(json.dumps(keep, indent=1))
    (Z / "more/hf_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
