"""Render-and-caption baselines on the Z-Image-Turbo test LoRAs: a Claude vision model answers 6 questions per contact sheet
(base row above, LoRA row below) through the Batch API. Design note 2026-12-22 in notes/redesign_v2.md.

  ANTHROPIC_API_KEY=... python scripts/zit_base_vlm.py run --sheets DIR --cond w --limit 20 --models claude-sonnet-5-6 claude-sonnet-5-5 --budget 0.90
        cost pilot: the first 20 test LoRAs, weights-only sheets, both models
  ANTHROPIC_API_KEY=... python scripts/zit_base_vlm.py run --sheets DIR --cond w t --models MODEL --budget X [--no-cache]
        the full run (answers already cached are skipped); stops before any batch that would pass --budget or --cap
  python scripts/zit_base_vlm.py cost --sheets DIR          spend so far and the projection per model (no key)
  python scripts/zit_base_vlm.py build --sheets DIR --model MODEL   the answers files the judge reads (no key)

Conditions: w = LoRA row rendered from the weights alone; t = LoRA row rendered with the card's trigger words.
The key is read from ANTHROPIC_API_KEY only. Each sheet is uploaded once (Files API, expires after 2 days) and referenced by id;
if the API refuses file images, sheets are sent inline. Answers and token counts are cached in results/zit_base/vlm_cache.jsonl.
"""
import argparse, base64, json, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "results/zit_base"
CACHE, FILES = B / "vlm_cache.jsonl", B / "vlm_files.json"
PRE = ("The image is a grid of generated pictures. Top row: a base image model on five prompts. Bottom row: the same model with an adapter "
       "(a LoRA) applied, on the same prompts and seeds. ")
QUESTIONS = ("What does the adapter add? Answer with the concept only.",
             "Describe in a few words what this adapter makes the model draw.",
             "In a few words, what appears in an image made with this adapter?")
WORDINGS = tuple(PRE + q for q in QUESTIONS)
PRICE = {"claude-sonnet-5-6": (2.0, 10.0), "claude-sonnet-5-5": (2.0, 10.0)}     # $ per million tokens in, out (claude-api skill, cached 2026-12-10)
CACHE_WRITE, CACHE_READ, BATCH = 1.25, 0.05, 0.5
NO_ANSWER = "(no answer)"


def params(model, image_block, w, cache=True):
    img = dict(image_block, cache_control={"type": "ephemeral"}) if cache else image_block
    p = {"model": model, "messages": [{"role": "user", "content": [img, {"type": "text", "text": WORDINGS[w]}]}]}
    if model.startswith("claude-sonnet-5-5"):
        p.update(max_tokens=120, thinking={"type": "between_tools"}, output_config={"effort": "low"})     # thinking off, as the judge
    else:
        p.update(max_tokens=1024, output_config={"effort": "low"})                                          # thinking cannot be turned off; low effort
    return p


def cost_of(u, model, batch=True):
    pi, po = PRICE[model]
    c = ((u.get("in", 0) + CACHE_WRITE * u.get("cw", 0) + CACHE_READ * u.get("cr", 0)) * pi + u.get("out", 0) * po) / 1e6
    return c * (BATCH if batch else 1.0)


def load_cache():
    rows = {}
    if CACHE.exists():
        for l in CACHE.open():
            r = json.loads(l)
            rows[r["id"]] = r
    return rows


KEYS = None                                                                # set by --keys: only these LoRAs


def items():
    its = json.loads((B / "test.json").read_text())
    return [it for it in its if KEYS is None or it["key"] in KEYS]


def trig(it):
    """The trigger text of condition t, as scripts/zit_base.py `trigger`."""
    return it["trained_words"][0][:200].strip().strip(",").strip() if it["trained_words"] else ""


def have_sheet(sheets, cond, key):
    return (sheets / cond / f"{key}.jpg").exists()


def wanted(sheets, conds, limit):
    its = items()[:limit] if limit else items()
    return [(c, it["key"]) for c in conds for it in its if have_sheet(sheets, c, it["key"]) and (c != "t" or trig(it))]


def spend(rows):
    by = defaultdict(lambda: [0, 0.0, defaultdict(int)])
    for r in rows.values():
        x = by[r["model"]]
        x[0] += 1; x[1] += cost_of(r["usage"], r["model"], r.get("batch", True))
        for k, v in r["usage"].items():
            x[2][k] += v
    return by


def cmd_cost(a):
    rows = load_cache()
    total = len(wanted(a.sheets, ("w", "t"), 0)) * 6
    planned = (394 + 248) * 6
    by = spend(rows)
    pre = json.loads((B / "vlm_preflight.json").read_text()) if (B / "vlm_preflight.json").exists() else {}
    all_spent = sum(x[1] for x in by.values()) + sum(pre.values())
    print(f"sheets on disk give {total} calls; the design's full run is {planned} calls. Spent so far ${all_spent:.3f} (preflight calls ${sum(pre.values()):.3f})")
    for m, (n, c, u) in by.items():
        img = u["cw"] + u["cr"]
        hit = u["cr"] / img if img else 0.0
        plain = cost_of({"in": u["in"] + u["cw"] + u["cr"], "out": u["out"]}, m) / n
        print(f"{m}: {n} answers, ${c:.3f}, ${c / n:.5f} per call as measured ({(u['in'] + u['cw'] + u['cr']) / n:.0f} tokens in, {u['out'] / n:.0f} out; "
              f"cached share of the cacheable tokens read {100 * hit:.0f}%), ${plain:.5f} per call without caching")
        print(f"   projection for {planned} calls: ${planned * c / n:.2f} as measured, ${planned * plain:.2f} without caching; "
              f"with everything spent so far: ${all_spent + (planned - n) * min(c / n, plain):.2f}")
    refus = sum(r["stop"] == "refusal" for r in rows.values())
    empty = sum(r["text"] == NO_ANSWER for r in rows.values())
    print(f"refusals {refus}, empty answers {empty}")


def poll(client, bid, tries=20):
    """Batch status; a timeout or dropped connection while waiting must not lose a batch that is already paid for."""
    import anthropic
    for i in range(tries):
        try:
            return client.messages.batches.retrieve(bid, timeout=60)
        except (anthropic.APIConnectionError, anthropic.InternalServerError):
            if i == tries - 1:
                raise
            time.sleep(15)


def cmd_run(a):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()                                         # key from ANTHROPIC_API_KEY
    rows = load_cache()
    fids = json.loads(FILES.read_text()) if FILES.exists() else {}
    want = wanted(a.sheets, a.cond, a.limit)
    todo = [(m, c, k, w, s) for m in a.models for c, k in want for w in range(3) for s in range(2) if f"{m}|{c}|{k}|{w}|{s}" not in rows]
    print(f"{len(want)} sheets, {len(a.models)} model(s): {len(todo)} calls to make, {len(want) * 6 * len(a.models) - len(todo)} cached", flush=True)
    if not todo:
        return
    pre = json.loads((B / "vlm_preflight.json").read_text()) if (B / "vlm_preflight.json").exists() else {}
    spent0 = sum(x[1] for x in spend(rows).values()) + sum(pre.values())
    run_spent = 0.0

    def block(c, k, mode):
        if mode == "inline":
            return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": base64.standard_b64encode((a.sheets / c / f"{k}.jpg").read_bytes()).decode()}}
        if f"{c}/{k}" not in fids:
            fids[f"{c}/{k}"] = client.files.upload(file=(f"{c}_{k}.jpg", (a.sheets / c / f"{k}.jpg").read_bytes(), "image/jpeg"), expires_in_seconds=172800).id
            FILES.write_text(json.dumps(fids))
        return {"type": "image", "source": {"type": "file", "file_id": fids[f"{c}/{k}"]}}

    mode = "inline" if a.inline else "file"
    for m in a.models:                                                     # one plain call per model: are the request and the image source accepted?
        if f"{m}|{mode}" in pre:
            continue
        c, k = want[0]
        try:
            r = client.messages.create(**params(m, block(c, k, mode), 0, cache=False))
        except anthropic.APIStatusError as e:                              # any refusal of the upload or of the file reference
            if mode == "inline":
                raise
            print(f"{m}: file image refused ({str(e)[:160]}); sending sheets inline", flush=True)
            mode = "inline"
            r = client.messages.create(**params(m, block(c, k, mode), 0, cache=False))
        u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
        pre[f"{m}|{mode}"] = cost_of(u, m, batch=False)
        (B / "vlm_preflight.json").write_text(json.dumps(pre))
        run_spent += pre[f"{m}|{mode}"]
        print(f"preflight {m} ({mode}): {u['in']} tokens in, {u['out']} out, stop {r.stop_reason}: {''.join(getattr(b, 'text', '') for b in r.content if b.type == 'text')[:120]!r}", flush=True)

    per_call = {m: 0.65 * max(v for k, v in pre.items() if k.startswith(m + "|")) for m in a.models}   # from the preflight call (batch price, cache-write margin) until measured
    retried_inline, tries = False, defaultdict(int)
    chunk_n = a.chunk
    while todo:
        chunk = todo[: (min(chunk_n, 400) if mode == "inline" else chunk_n)]
        est = sum(per_call[x[0]] for x in chunk)
        if run_spent + est > a.budget or spent0 + run_spent + est > a.cap:
            print(f"STOP before the next batch: spent in this run ${run_spent:.2f} (all runs ${spent0 + run_spent:.2f}); the next {len(chunk)} calls are estimated at ${est:.2f}; "
                  f"budget ${a.budget:.2f}, cap ${a.cap:.2f}. {len(todo)} calls not made.", flush=True)
            break
        reqs, ids = [], {}
        for i, (m, c, k, w, s) in enumerate(chunk):
            ids[f"r{i}"] = (m, c, k, w, s)
            reqs.append(Request(custom_id=f"r{i}", params=MessageCreateParamsNonStreaming(**params(m, block(c, k, mode), w, cache=not a.no_cache))))
        if a.resume:                                                       # attach to a batch already paid for; the cache fixes the request order
            b, a.resume = poll(client, a.resume), None
            rc = b.request_counts
            assert sum((rc.processing, rc.succeeded, rc.errored, rc.canceled, rc.expired)) == len(reqs), "the batch does not match this chunk"
        else:
            b = client.messages.batches.create(requests=reqs)
        print(f"batch {b.id}: {len(reqs)} requests ({mode} images)", flush=True)
        t0 = time.time()
        while True:
            b = poll(client, b.id)
            if b.processing_status == "ended":
                break
            print(f"  {time.strftime('%H:%M:%S')} processing {b.request_counts.processing}, succeeded {b.request_counts.succeeded}, errored {b.request_counts.errored}", flush=True)
            time.sleep(45)
        new, err, first_err = [], 0, None
        for res in client.messages.batches.results(b.id):
            m, c, k, w, s = ids[res.custom_id]
            if res.result.type != "succeeded":
                err += 1
                if first_err is None:
                    first_err = str(getattr(res.result, "error", res.result.type))[:300]
                continue
            msg = res.result.message
            text = " ".join("".join(getattr(bl, "text", "") for bl in msg.content if bl.type == "text").split())[:200]
            u = msg.usage
            new.append({"id": f"{m}|{c}|{k}|{w}|{s}", "model": m, "cond": c, "key": k, "wording": w, "sample": s, "text": text or NO_ANSWER, "stop": msg.stop_reason, "batch": True,
                        "usage": {"in": u.input_tokens, "out": u.output_tokens, "cw": getattr(u, "cache_creation_input_tokens", 0) or 0, "cr": getattr(u, "cache_read_input_tokens", 0) or 0}})
        with CACHE.open("a") as f:
            for r in new:
                rows[r["id"]] = r
                f.write(json.dumps(r) + "\n")
        c_new = sum(cost_of(r["usage"], r["model"]) for r in new)
        run_spent += c_new
        for m in a.models:
            mine = [r for r in new if r["model"] == m]
            if mine:
                per_call[m] = 1.15 * sum(cost_of(r["usage"], m) for r in mine) / len(mine)
        print(f"batch {b.id} ended in {time.time() - t0:.0f} s: {len(new)} answers, {err} not succeeded, ${c_new:.3f}; this run ${run_spent:.3f}, all runs ${spent0 + run_spent:.3f}", flush=True)
        if err:
            print(f"  first error: {first_err}", flush=True)
        if err > len(chunk) / 2:
            if mode == "file" and not retried_inline:
                print("  most requests failed with file images: sending sheets inline from here", flush=True)
                mode, retried_inline = "inline", True
            else:
                print("  most requests failed: stopping", flush=True)
                break
        for x in chunk:
            tries[x] += 1
        gave_up = [x for x in todo if "|".join(map(str, x)) not in rows and tries[x] >= 2 and not (retried_inline and tries[x] == 2)]
        if gave_up:
            print(f"  {len(gave_up)} calls failed twice and are left out", flush=True)
        todo = [x for x in todo if "|".join(map(str, x)) not in rows and x not in set(gave_up)]
    print(f"RUN DONE: {len(todo)} calls not made; spent in this run ${run_spent:.3f}; all runs ${spent0 + run_spent:.3f}", flush=True)
    for r in list(rows.values())[-6:]:
        print(f"  {r['model']} {r['cond']} {r['key']} q{r['wording']}: {r['text']!r}")
    cmd_cost(a)


def cmd_build(a):
    rows = load_cache()
    its = items()
    made = {}
    for name, cond in ((("bl_render2_s0", "w2"),) if a.cond == ["w2"] else (("bl_render3_s0", "w3"),) if a.cond == ["w3"] else (("bl_render_s0", "w"), ("bl_trig_s0", "t"))):
        recs, missing, reused, none = [], 0, 0, 0
        for it in its:
            c = cond if (cond != "t" or trig(it)) else "w"      # no trigger words on the card: the condition is the weights-only one
            reused += c != cond
            ans = []
            for w in range(3):
                for s in range(2):
                    r = rows.get(f"{a.model}|{c}|{it['key']}|{w}|{s}")
                    if r is None and have_sheet(a.sheets, c, it["key"]):
                        missing += 1
                    none += r is None
                    ans.append({"wording": w, "sample": s, "text": r["text"] if r else NO_ANSWER})
            recs.append({"key": it["key"], "truth": it["truth"], "kind": it["kind"], "set": "test", "answers": ans})
        if missing:
            sys.exit(f"{name}: {missing} answers missing for sheets that exist; run the vision calls first")
        d = ROOT / "results/zit/readers" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "answers_test.json").write_text(json.dumps({"wordings": WORDINGS, "model": a.model, "condition": cond, "sampling": "default (temperature 1.0)", "samples_per_wording": 2,
                                                         "max_characters": 200, "records": recs}, indent=0))
        made[name] = (len(recs), reused, none)
        print(f"{name}: {len(recs)} LoRAs, {reused} reuse the weights-only answers, {none} answers are '{NO_ANSWER}' because no sheet exists")
    return made


def cmd_fulltext(a):
    """Fetch the uncut answers of the finished batches again (reading results is free) and write bl_render_full_s0."""
    import anthropic
    client = anthropic.Anthropic()
    rows = load_cache()
    sig = lambda text, u: (text, u["in"], u["out"], u["cw"], u["cr"])
    need = defaultdict(list)
    for r in rows.values():
        if r["model"] == a.model:
            need[sig(r["text"], r["usage"])].append(r["id"])
    full, n_b = {}, 0
    for b in client.messages.batches.list(limit=100):
        if len(full) == sum(map(len, need.values())) or b.created_at.strftime("%Y-%m-%d") < "2026-12-22":
            break
        if b.processing_status != "ended" or b.request_counts.succeeded not in (1200, 132, 240):
            continue
        n0 = len(full)
        for res in client.messages.batches.results(b.id):
            if res.result.type != "succeeded" or res.result.message.model != a.model:
                continue
            m = res.result.message
            t = " ".join("".join(getattr(x, "text", "") for x in m.content if x.type == "text").split())
            u = {"in": m.usage.input_tokens, "out": m.usage.output_tokens, "cw": m.usage.cache_creation_input_tokens or 0, "cr": m.usage.cache_read_input_tokens or 0}
            ids = need.get(sig(t[:200] or NO_ANSWER, u), [])
            i = next((x for x in ids if x not in full), None)
            if i:
                full[i] = t or NO_ANSWER
        n_b += len(full) > n0
        print(f"batch {b.id}: {len(full) - n0} answers matched", flush=True)
    (B / "vlm_full.json").write_text(json.dumps(full))
    L = sorted(map(len, full.values()))
    print(f"{len(full)} of {sum(map(len, need.values()))} full answers from {n_b} batches; characters: median {L[len(L) // 2]}, 90% {L[int(.9 * len(L))]}, longest {L[-1]}" if L else "none found")
    src = json.loads((ROOT / "results/zit/readers/bl_render_s0/answers_test.json").read_text())
    miss = 0
    for r in src["records"]:
        for x in r["answers"]:
            f = full.get(f"{a.model}|w|{r['key']}|{x['wording']}|{x['sample']}")
            miss += f is None
            x["text"] = f or x["text"]
    if miss:
        sys.exit(f"{miss} weights-only answers have no full text: bl_render_full_s0 not written")
    src["max_characters"] = None
    d = ROOT / "results/zit/readers/bl_render_full_s0"
    d.mkdir(parents=True, exist_ok=True)
    (d / "answers_test.json").write_text(json.dumps(src, indent=0))
    print("bl_render_full_s0 written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "cost", "build", "fulltext"])
    ap.add_argument("--sheets", type=Path, required=True)
    ap.add_argument("--cond", nargs="+", default=["w"], choices=["w", "t", "w2", "w3"])
    ap.add_argument("--models", nargs="+", default=["claude-sonnet-5-6"])
    ap.add_argument("--model", default="claude-sonnet-5-6")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", default=None, help="id of a batch in flight to collect as the first chunk")
    ap.add_argument("--budget", type=float, default=1.0, help="most this run may spend ($)")
    ap.add_argument("--cap", type=float, default=9.50, help="most all runs together may spend ($)")
    ap.add_argument("--chunk", type=int, default=1200)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--inline", action="store_true")
    ap.add_argument("--keys", type=Path, help="only the LoRAs in this JSON list (round 3: results/zit_base/gated_keys.json)")
    a = ap.parse_args()
    if a.keys:
        KEYS = set(json.loads(a.keys.read_text()))
        assert len(items()) == len(KEYS)
    {"run": cmd_run, "cost": cmd_cost, "build": cmd_build, "fulltext": cmd_fulltext}[a.cmd](a)
