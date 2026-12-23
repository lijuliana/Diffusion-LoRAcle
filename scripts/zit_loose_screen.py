"""Z-Image-Turbo community LoRAs, extra training list: fixed sexual-term screen after the labeller (amendment 2026-12-20).

Applied to every card of results/zit/zit_list_loose.json that the labeller kept: the card's name, version name, tags and trigger
words, and the kept label with its two other wordings. A card with any listed term as a whole word (case ignored) is dropped
from the new training list. Stricter than the labeller, deterministic, new training LoRAs only; the strict list, the test
set and the validation set are not rescreened. The word list was fixed and recorded in the notes before it was run.

  python scripts/zit_loose_screen.py     # writes results/zit/zit_loose_kept.json (cards to fetch) and zit_loose_screen_report.json
"""
import json, re, sys
from collections import Counter
from pathlib import Path

Z = Path(__file__).resolve().parent.parent / "results/zit"
TERMS = ["nsfw", "rule34", "rule 34", "r34", "r18", "r-18", "xxx", "porn", "porno", "pornographic", "hentai", "ecchi", "nude", "nudes", "nudity", "naked",
         "topless", "sexy", "sex", "sexual", "milf", "erotic", "erotica", "lewd", "fetish", "lingerie", "nipple", "nipples", "boob", "boobs", "breasts", "tits",
         "pussy", "vagina", "penis", "cock", "bdsm", "bondage", "uncensored", "futanari", "futa", "upskirt", "cameltoe", "ahegao", "blowjob", "handjob",
         "orgasm", "masturbation", "stripper", "slut", "whore"]
RX = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in sorted(TERMS, key=len, reverse=True)) + r")(?![a-z0-9])", re.I)


def main():
    rows = json.loads((Z / "zit_list_loose.json").read_text())
    lab = json.loads((Z / "zit_labels_loose.json").read_text())
    kept, hits, by = [], [], Counter()
    for r in rows:
        l = lab.get(r["key"])
        if not l or not l["keep"]:
            continue
        text = " | ".join([r.get("name") or "", r.get("version") or ""] + [str(t) for t in r.get("tags") or []] + [str(t) for t in r.get("trained_words") or []]
                          + [l["label"]] + list(l.get("alt", [])))
        m = RX.search(text)
        if m:
            hits.append({"key": r["key"], "term": m.group(1).lower(), "name": r.get("name"), "label": l["label"]})
            by[m.group(1).lower()] += 1
        else:
            kept.append(r["key"])
    rep = {"cards": len(rows), "labelled": sum(k["key"] in lab for k in rows), "kept_by_labeller": len(kept) + len(hits), "dropped_by_screen": len(hits),
           "kept": len(kept), "first_term": dict(by.most_common()), "kind": dict(Counter(lab[k]["kind"] for k in kept)), "dropped": hits}
    (Z / "zit_loose_kept.json").write_text(json.dumps(kept))
    (Z / "zit_loose_screen_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "dropped"}, indent=1))


if __name__ == "__main__":
    main()
