"""Z-Image-Turbo community LoRAs: the extra training list under the looser content rule (amendment 2026-12-20 21:55 UTC).

Looser rule, Civitai only: not flagged NSFW by the site, and neither the model's nor the latest version's level carries an
X or XXX rated (or blocked) sample image (level bits above R). Every other filter is zit_meta.py's. Public metadata from the
cached listing; no token, no request. The split is not touched: the new LoRAs are for training only, so any whose author
(across sites, lowercase, letters and digits only) is a test or validation author is dropped, and any whose file hash is
already in the pool.

  python scripts/zit_loose.py            # writes results/zit/zit_list_loose.json and zit_loose_report.json
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import zit_meta

Z = ROOT / "results/zit"
SEED, OK_BITS = 20261220, 1 | 2 | 4                       # PG, PG-13, R


def norm(a):
    return re.sub(r"[^a-z0-9]", "", (a or "").lower())


def main():
    out = Z / "zit_list_loose.json"
    if out.exists():
        sys.exit(f"{out} exists; not overwritten")
    raw = {m["id"]: m for m in map(json.loads, open(Z / "civ_raw.jsonl"))}
    rows = zit_meta.civitai({}, Z)                        # same row builder, from the cached listing
    old = json.loads((Z / "zit_list.json").read_text())
    sp = json.loads((Z / "zit_split.json").read_text())
    old_keys = {r["key"] for r in old}
    pool_hash = {(r["sha256"] or "").lower() for r in old} - {""}
    held = set(sp["test"]) | set(sp["val"]) | set(sp["utility_test"]) | set(sp["utility_val"]) | set(sp["unused"])
    held_auth = {norm(sp["author"][k].split(":", 1)[1]) for k in held if k in sp["author"]}
    rep, keep, seen = Counter(), [], set()
    for r in sorted(rows, key=lambda r: (-(r["downloads"] or 0), r["id"])):
        _, mid, vid = r["id"].split(":")
        m = raw[int(mid)]
        v = next(x for x in m["modelVersions"] if x["id"] == int(vid))
        r["key"] = f"c{mid}_{vid}"
        if r["key"] in old_keys:
            rep["already_in_strict_list"] += 1
            continue
        level = (m.get("nsfwLevel") or 0) | (v.get("nsfwLevel") or 0)
        if not r["nsfw"]:
            rep["strict_eligible_but_other_reason_or_duplicate"] += 1      # was excluded from the strict list for another reason
            continue
        if bool(m.get("nsfw")) or bool(m.get("minor")) or level & ~OK_BITS:
            rep["still_excluded_flag_or_x_rated"] += 1
            continue
        rep["new_under_looser_rule"] += 1
        why = None
        if not r["file"]:
            why = "no_safetensors_file"
        elif r["real_person"]:
            why = "real_person"
        elif not r["public"]:
            why = "not_public"
        elif r["size_mb"] and r["size_mb"] > zit_meta.MAX_MB:
            why = "over_700mb"
        elif (r["sha256"] or "").lower() in pool_hash:
            why = "file_hash_already_in_pool"
        elif (r["sha256"] or "").lower() in seen:
            why = "duplicate_file_hash"
        elif norm(r["author"]) in held_auth:
            why = "test_or_validation_author"
        if why:
            rep["dropped_" + why] += 1
            continue
        seen.add((r["sha256"] or "").lower())
        r["level"], r["excluded"] = level, []
        keep.append(r)
    keep.sort(key=lambda r: r["key"])
    random.Random(SEED).shuffle(keep)
    rep = dict(rep)
    rep.update(kept=len(keep), kept_authors=len({norm(r["author"]) for r in keep}), kept_size_gb=round(sum(r["size_mb"] or 0 for r in keep) / 1024, 1),
               kept_by_category=dict(Counter(r["category"] or "none" for r in keep).most_common()),
               kept_no_card_text=sum(len(r["description"]) <= 20 and not r["trained_words"] for r in keep),
               held_out_author_names=len(held_auth))
    out.write_text(json.dumps(keep, indent=1))
    (Z / "zit_loose_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
