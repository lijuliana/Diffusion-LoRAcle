"""Free-text readouts of a trained reader, and a grader that scores each concept on the parts its label names.

Why: the forced choice in s1_reader.py asks how probable each of 150 label strings is. v1's 22 hand-written
concepts have bare labels ("low poly 3d"); the reader was trained on phrases shaped like
"a [palette] [subject], in [medium]" and says "a low-poly 3d render". That is right and scores as wrong.

  decode       greedy text for every adapter of the chosen sets; also log p of each curated label with an article
               in front ("a low poly 3d"), and of the label as it is, on the same cached prefix
  grade        parts grading of the decoded text, and the forced choice redone with the article labels
  grader-test  planted answers the grader has to accept, shuffled answers it has to reject

Parts grading. A phrase is split into palette (a known palette at the start), subject, and medium (after
", in "). The subject is matched to the nearest subject among the 150 labels' distinct subjects by sentence
embedding. A readout is right when the subject matches and every other part the true label names is the same
string. A curated label names only a subject, so a palette or medium the reader adds is ignored.

  python s1_readout.py grader-test --concepts W/concepts
  python s1_readout.py decode --ckpt R/seed1/reader.pt --out R/seed1/readout --shard 0/4 --device cpu ...
  python s1_readout.py grade --out R/seed1/readout --scores R/seed1/scores.npz --concepts W/concepts
"""
import argparse
import copy
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EMBED = "sentence-transformers/all-mpnet-base-v2"
SETS = ("v1_trained_product", "v1_gradient")


# ---------------------------------------------------------------- grader

def article(s):
    return ("an " if s[0].lower() in "aeiou" else "a ") + s


def palettes_of(concepts_dir):
    """Every palette phrase the training phrases can start with: the large set's list and v1's eight."""
    out = set()
    for f in ("big.json", "v1.json", "train.json"):
        p = Path(concepts_dir) / f
        if not p.exists():
            continue
        by = {}
        for c in json.loads(p.read_text()):
            if c.get("palette"):
                by.setdefault(c["palette"], []).append(c["label"].split(", in ")[0].split()[1:])
        for key, rows in by.items():                                           # the words every phrase of this palette starts with
            n = 0
            while all(len(r) > n for r in rows) and len({r[n] for r in rows}) == 1:
                n += 1
            if len(rows) > 1 and n:
                out.add(" ".join(rows[0][:n]).lower())
            elif " ".join(rows[0]).lower().startswith(key.lower()):            # open vocabulary: the field is the phrase itself
                out.add(key.lower())
    return sorted(out, key=len, reverse=True)


def parse(text, palettes):
    """-> (palette, subject, medium), lower case."""
    s = " ".join(text.strip().lower().rstrip(".").split())
    s, _, medium = s.partition(", in ")
    for a in ("a ", "an ", "the "):
        if s.startswith(a):
            s = s[len(a):]
            break
    palette = next((p for p in palettes if s.startswith(p + " ")), "")
    return palette, s[len(palette):].strip(), medium.strip()


class Grader:
    def __init__(self, labels, palettes, embed=None):
        self.palettes = palettes
        self.parts = [parse(l, palettes) for l in labels]
        self.subjects = sorted({p[1] for p in self.parts})
        self.embed = embed or embedder()
        self.S = self.embed(self.subjects)

    def grade(self, readouts, true):
        """true: index into the labels for each readout. -> dict of boolean arrays and the parsed parts."""
        got = [parse(r, self.palettes) for r in readouts]
        sim = self.embed([g[1] if g[1] else "nothing" for g in got]) @ self.S.T
        near = [self.subjects[i] for i in sim.argmax(1)]
        want = [self.parts[t] for t in true]
        subj = np.array([n == w[1] for n, w in zip(near, want)])
        pal = np.array([(not w[0]) or g[0] == w[0] for g, w in zip(got, want)])
        med = np.array([(not w[2]) or g[2] == w[2] for g, w in zip(got, want)])
        return {"right": subj & pal & med, "subject": subj, "palette": pal, "medium": med, "near": near, "got": got}


def embedder(name=EMBED):
    from transformers import AutoModel, AutoTokenizer
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()

    def f(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")
                h = m(**b).last_hidden_state
                e = (h * b["attention_mask"][:, :, None]).sum(1) / b["attention_mask"].sum(1, keepdim=True)
                out.append(F.normalize(e, dim=-1))
        return torch.cat(out).numpy()
    return f


def v1_lists(concepts_dir):
    v1 = json.loads((Path(concepts_dir) / "v1.json").read_text())
    return [c["label"] for c in v1], [c["key"] for c in v1]


def phase_grader_test(args):
    labels, keys = v1_lists(args.concepts)
    pals = palettes_of(args.concepts)
    big = [c["label"] for c in json.loads((args.concepts / "big.json").read_text())]
    media = sorted({l.split(", in ", 1)[1] for l in big if ", in " in l})
    print(len(pals), "palettes,", len(media), "media in the training phrases")
    G = Grader(labels, pals)
    print(len(G.subjects), "distinct subjects among the 150 labels")
    g = np.random.default_rng(0)
    cur = np.array([i for i, k in enumerate(keys) if not k.startswith("gen_")])
    gram = np.array([i for i, k in enumerate(keys) if k.startswith("gen_")])
    hand = {"low poly 3d": "low-poly 3d render", "pixel art sprite": "pixel-art game sprite", "oil impasto": "thick impasto oil painting",
            "vintage film photo": "old analog film photograph", "ukiyo e woodblock": "japanese ukiyo-e woodblock print",
            "watercolor botanical": "botanical illustration in watercolor", "retro sports car": "vintage sports car",
            "mechanical owl": "clockwork owl", "cargo airship": "freight zeppelin", "misty alpine valley": "foggy mountain valley",
            "tilt shift macro": "tilt-shift miniature photo", "isometric diorama": "isometric miniature scene",
            "art deco skyscraper": "art-deco tower", "cyberpunk neon city": "neon-lit cyberpunk cityscape"}
    hi = np.array([labels.index(k) for k in hand])
    dress = lambda s: f"a {g.choice(pals)} {s}, in {g.choice(media)}"
    swap = lambda i, what: (lambda p: f"a {g.choice([x for x in pals if x != p[0]]) if what == 'palette' else p[0]} {p[1]}, in "
                            f"{g.choice([x for x in media if x != p[2]]) if what == 'medium' else p[2]}")(G.parts[i])
    full = np.array([i for i in gram if G.parts[i][0] and G.parts[i][2]])
    accept = {"labels themselves": (labels, np.arange(150)),
              "curated with an article": ([article(labels[i]) for i in cur], cur),
              "curated with a random palette and medium (x5)": ([dress(labels[i]) for i in cur for _ in range(5)], np.repeat(cur, 5)),
              "curated, hand paraphrase": ([article(v) for v in hand.values()], hi),
              "curated, hand paraphrase with a random palette and medium (x5)": ([dress(v) for v in hand.values() for _ in range(5)], np.repeat(hi, 5))}
    reject = {"grammar with the palette changed": ([swap(i, "palette") for i in full], full),
              "grammar with the medium changed": ([swap(i, "medium") for i in full], full),
              "curated dressed, truths shuffled": ([dress(labels[i]) for i in cur for _ in range(5)], g.permutation(np.repeat(cur, 5))),
              "labels, truths shuffled": (labels, g.permutation(150))}
    ok = True
    for kind, tests in (("must accept", accept), ("must reject", reject)):
        for name, (texts, true) in tests.items():
            r = G.grade(texts, true)
            n, k = len(true), int(r["right"].sum())
            bad = [(texts[i], r["near"][i]) for i in np.flatnonzero(~r["right"] if kind == "must accept" else r["right"])[:3]]
            print(f"{kind}: {name}: {k}/{n} right", ("| " + str(bad)) if bad else "")
            ok &= (k >= 0.9 * n) if kind == "must accept" else (k <= 0.05 * n)
    print("GRADER TEST", "PASSED" if ok else "FAILED")
    return ok


# ---------------------------------------------------------------- decode

def load_reader(args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    R = importlib.import_module(os.environ.get("READER_MODULE", "s1_reader"))
    cuda = args.device == "cuda"
    a = argparse.Namespace(big=args.big, grad_v1=args.grad_v1, grad=None, concepts=args.concepts, factors=args.factors, factors_ba=args.factors_ba,
                           recipe="main", eval_limit=0, tune=0, tune_holdout=0, tune_order=0)
    data = R.load_data(a)
    tok = AutoTokenizer.from_pretrained(R.P1.BASE, subfolder="tokenizer")
    lm = AutoModelForCausalLM.from_pretrained(R.P1.BASE, subfolder="text_encoder", torch_dtype=torch.bfloat16 if cuda else torch.float32)
    lm.requires_grad_(False)
    M, r, W = data["train"].fac.shape[1:]
    prompt = R.Prompt(tok, M * r)
    lm = get_peft_model(lm, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank, lora_dropout=0.0, bias="none",
                                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    rd = R.Reader(lm, M * r, W, "learned_rand", None, 1.0, 0)
    sd = torch.load(args.ckpt, map_location="cpu")
    assert set(sd) == {n for n, p in rd.named_parameters() if p.requires_grad}, "the checkpoint has other weights than this configuration"
    rd.load_state_dict(sd, strict=False)
    rd.to(args.device).eval()
    if cuda:
        rd.slot.data = rd.slot.data.float()
        rd.proj.float()
    return R, rd, prompt, tok, data


@torch.no_grad()
def read_batch(R, rd, prompt, tok, ad, idx, cand, dev, autocast, max_new=48):
    """-> greedy text for each adapter, and log p(candidate | adapter) (B, C)."""
    vec, w, live = R.slots(ad, idx)
    B = len(idx)
    ids = torch.tensor(prompt.ids, device=dev)[None].expand(B, -1)
    rd.set(prompt.pos[None].expand(B, -1), vec, w, live)
    with autocast():
        out = rd.lm(input_ids=ids, use_cache=True)
    rd.clear()
    first = F.log_softmax(out.logits[:, -1].float(), -1)
    sc = None
    if cand:                                                                  # as score_candidates in s1_reader.py, on a copy of the prefix
        C, L = len(cand), max(len(c) for c in cand)
        ct = torch.full((C, L), prompt.pad, device=dev)
        cm = torch.zeros((C, L), dtype=torch.bool, device=dev)
        for i, c in enumerate(cand):
            ct[i, :len(c)], cm[i, :len(c)] = torch.tensor(c, device=dev), True
        past = copy.deepcopy(out.past_key_values)
        past.batch_repeat_interleave(C)
        att = torch.cat([torch.ones((B * C, len(prompt.ids)), dtype=torch.long, device=dev), cm.long().repeat(B, 1)], 1)
        with autocast():
            o2 = rd.lm(input_ids=ct.repeat(B, 1), attention_mask=att, past_key_values=past, use_cache=False)
        lp = F.log_softmax(o2.logits.float(), -1)
        nxt = lp[:, :-1].gather(2, ct.repeat(B, 1)[:, 1:, None]).squeeze(2) * cm.repeat(B, 1)[:, 1:]
        sc = (first[:, ct[:, 0]] + nxt.sum(1).view(B, C)).cpu()
        del past, o2, lp
    past, tokn = out.past_key_values, first.argmax(-1)
    got, done = [[] for _ in range(B)], torch.zeros(B, dtype=torch.bool, device=dev)
    for _ in range(max_new):
        done |= tokn == prompt.end
        if bool(done.all()):
            break
        for b in range(B):
            if not done[b]:
                got[b].append(int(tokn[b]))
        with autocast():
            o = rd.lm(input_ids=tokn[:, None], past_key_values=past, use_cache=True)
        past, tokn = o.past_key_values, o.logits[:, -1].argmax(-1)
    return [tok.decode(g) for g in got], sc


def phase_decode(args):
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    R, rd, prompt, tok, data = load_reader(args)
    labels, keys = v1_lists(args.concepts)
    cur = [i for i, k in enumerate(keys) if not k.startswith("gen_")]
    cand = [prompt.target(article(labels[i])) for i in cur] + [prompt.target(labels[i]) for i in cur]
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if args.device == "cuda" else __import__("contextlib").nullcontext
    k, n = (int(x) for x in args.shard.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.sets.split(","):
        ad = data["eval"][name][0]
        at = {key: i for i, key in enumerate(keys)}
        rows = list(range(len(ad)))[k::n]
        if args.limit:
            rows = rows[:args.limit]
        f = args.out / f"{name}.{k}of{n}.json"
        res = json.loads(f.read_text()) if f.exists() else []                 # continues where it stopped
        seen = {x["row"] for x in res}
        todo = [i for i in rows if i not in seen]
        import time
        t0 = time.time()
        for j in range(0, len(todo), args.batch):
            idx = todo[j:j + args.batch]
            texts, sc = read_batch(R, rd, prompt, tok, ad, idx, cand, args.device, autocast)
            for b, i in enumerate(idx):
                res.append({"row": i, "name": ad.names[i] if getattr(ad, "names", None) else "", "true": at[ad.keys[i]], "truth": labels[at[ad.keys[i]]],
                            "readout": texts[b], "article": sc[b, :len(cur)].tolist(), "plain": sc[b, len(cur):].tolist()})
            f.write_text(json.dumps(res))
            print(f"{name} shard {k}/{n}: {len(res)}/{len(rows)}  {(time.time() - t0) / (j + len(idx)):.1f} s per adapter  | {res[-1]['truth']} -> {res[-1]['readout']}", flush=True)
    print("DECODE DONE", args.shard, flush=True)


# ---------------------------------------------------------------- grade

def tally(mask, cols):
    return {tag: {str(v): [int(mask[col == v].sum()), int((col == v).sum())] for v in sorted(set(col.tolist()))} for tag, col in cols.items()}


def phase_grade(args):
    labels, keys = v1_lists(args.concepts)
    cur = np.array([i for i, k in enumerate(keys) if not k.startswith("gen_")])
    G = Grader(labels, palettes_of(args.concepts))
    z = np.load(args.scores) if args.scores else None
    split = None
    if args.results:                                                          # the run's own split labels, when it saved them (fine-tune runs)
        split = json.loads(Path(args.results).read_text()).get("split")
    out = {}
    for name in args.sets.split(","):
        res = sorted((x for f in args.out.glob(f"{name}.*of*.json") for x in json.loads(f.read_text())), key=lambda x: x["row"])
        if not res:
            continue
        rows, true = np.array([x["row"] for x in res]), np.array([x["true"] for x in res])
        assert len(set(rows.tolist())) == len(rows), "a row was decoded twice"
        kind = np.array(["curated" if t in set(cur.tolist()) else "grammar" for t in true], dtype=object)
        cols = {"kind": kind}
        if name.startswith("v1_trained"):
            if split is None:
                A = importlib.import_module("s0_alignment")
                sp = A.load_split()
                split_rows = np.array([sp[x["name"]] for x in res], dtype=object)
            else:
                split_rows = np.array(split, dtype=object)[rows]
            cols["split"] = split_rows
            cols["split_kind"] = np.array([f"{s}/{k}" for s, k in zip(split_rows, kind)], dtype=object)
        g = G.grade([x["readout"] for x in res], true)
        perm = np.random.default_rng(0).permutation(len(res))
        sh = G.grade([res[i]["readout"] for i in perm], true)
        e = {"n": len(res), "complete": bool(z is None or len(res) == z[name + "|score"].shape[0]),
             "free_text": {"right": tally(g["right"], cols), "subject": tally(g["subject"], cols),
                           "exact_string": tally(np.array([x["readout"].strip().lower() == x["truth"].lower() for x in res]), cols),
                           "shuffled_right": tally(sh["right"], cols), "shuffled_subject": tally(sh["subject"], cols)},
             "rows": [{"row": int(x["row"]), "name": x["name"], "truth": x["truth"], "readout": x["readout"], "nearest_subject": g["near"][i],
                       "right": bool(g["right"][i]), "subject": bool(g["subject"][i])} for i, x in enumerate(res)]}
        if z is not None and e["complete"]:
            sc = z[name + "|score"].astype(np.float64)[rows]
            plain = np.array([x["plain"] for x in res])
            e["plain_columns_max_abs_diff_from_saved"] = float(np.abs(plain - sc[:, cur]).max())
            e["plain_columns_top1_agreement"] = float((plain.argmax(1) == sc[:, cur].argmax(1)).mean())
            fc = {}
            for tag, m in (("original_labels", sc), ("article_labels", None)):
                if m is None:
                    m = sc.copy()
                    m[:, cur] = np.array([x["article"] for x in res])
                cen = m - m.mean(0, keepdims=True)
                fc[tag] = {"centred": tally(cen.argmax(1) == true, cols), "raw": tally(m.argmax(1) == true, cols),
                           "centred_all": [int((cen.argmax(1) == true).sum()), len(true)]}
            e["forced_choice"] = fc
        out[name] = e
        show = {k: v for k, v in e.items() if k != "rows"}
        print(name, json.dumps(show, indent=1))
    (args.out / "graded.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["decode", "grade", "grader-test"])
    ap.add_argument("--concepts", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--scores", type=Path, help="grade: the run's scores.npz, to redo the forced choice with the article labels")
    ap.add_argument("--results", type=Path, help="grade: the run's results.json, for its split labels")
    ap.add_argument("--big", type=Path)
    ap.add_argument("--grad-v1", type=Path)
    ap.add_argument("--factors", type=Path)
    ap.add_argument("--factors-ba", type=Path)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lora-rank", type=int, default=64)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.phase != "decode":                                                # the machine's CPU quota is far below its core count
        torch.set_num_threads(min(args.threads, 8))
    {"decode": phase_decode, "grade": phase_grade, "grader-test": phase_grader_test}[args.phase](args)


if __name__ == "__main__":
    main()
