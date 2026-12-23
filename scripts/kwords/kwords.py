"""The linear probe that answers in words (design note 2026-12-23, "Linear probe that answers in words", notes/redesign_v2.md).
  python kwords.py big|combined <tag> [smoke]
big: the 50,000 gradient adapters less the dropped phrases, then the same + the 423 trained LoRAs; answers for the 92 and the 237.
combined: the combined oracle's rows (scm.py: nouns, concepts, styles and characters, same filters); answers for the 200 held-out styles and
characters and the 480 held-out nouns. Kernels as in bd100/bd_kgrad.py. Writes answers without comparing them with the truth: only
cross-validation numbers on training rows are printed."""
import ctypes, io, json, multiprocessing as mp, os, re, sys, threading, time
from pathlib import Path

import numpy as np

SET, TAG, SMOKE = sys.argv[1], sys.argv[2], len(sys.argv) > 3
sys.path.insert(0, "/work/dec4/bd100")
sys.argv = [sys.argv[0], f"kw_{SET}_{TAG}"]
import bd_kgrad as G  # noqa: E402   (shared, SAS, W, trained, say, put)

say, put, D, W = G.say, G.put, G.D, G.W
OUT = D / "kwords" / (f"{SET}_smoke" if SMOKE else SET)
OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("sentence-transformers/all-mpnet-base-v2", 768), ("BAAI/bge-large-en-v1.5", 1024), ("Qwen/Qwen3-Embedding-0.6B", 1024)]
LIMIT_MIN = 70
norm_text = lambda t: re.sub(r"^(a|an|the) ", "", " ".join(t.lower().split()))


# ---------------------------------------------------------------- reading the adapters
def units():
    """-> list of (kind, blob, keys or None); a unit fills up to 8 rows"""
    from azure.storage.blob import ContainerClient
    cc = ContainerClient.from_container_url(G.SAS)
    ls = lambda p: sorted(b.name for b in cc.list_blobs(name_starts_with=p) if "/chunk_" in b.name and b.name.endswith(".pt"))
    if SET == "big":
        c = ls("s1/volume/big_a/") + ls("s1/volume/big_b/")
        assert len(c) == 6250, len(c)
        c = [c[i] for i in np.random.default_rng(20261223).permutation(len(c))]
        return [("chunk", b, None) for b in (c[:60] if SMOKE else c)]
    con = [l.split("\t")[0] for l in (D / "mx/concept_manifest.tsv").read_text().splitlines() if "/chunk_" in l.split("\t")[0]]
    assert len(con) == 1500, len(con)
    sc = ls("s1/stage_dec20_sc/mint/")
    assert len(sc) == 2250, len(sc)
    rows = json.loads((D / "mn/cands_mn.json").read_text())
    tr, ho = [r for r in rows if r["role"] == "train"], [r for r in rows if r["role"] == "ho_rand"]
    assert (len(tr), len(ho)) == (21698, 480)
    if SMOKE:
        con, sc, tr, ho = con[:20], sc[:40], [tr[i] for i in np.random.default_rng(0).permutation(len(tr))[:320]], ho[:24]
    nn = tr + ho
    U = [("con", b, None) for b in con] + [("sc", b, None) for b in sc]
    U += [("noun", None, [(r["src"], r["key"]) for r in nn[i:i + 8]]) for i in range(0, len(nn), 8)]
    return [U[i] for i in np.random.default_rng(20261223).permutation(len(U))]


def worker(U, nxt, sv, ok, done, lab):
    import torch
    from azure.core.exceptions import ResourceNotFoundError
    from azure.storage.blob import ContainerClient
    fd = [os.open(W / f"l{l:02d}", os.O_RDWR) for l in range(80)]
    torch.set_num_threads(1)

    def get(cc, b):
        for t in range(8):
            try:
                return cc.download_blob(b, max_concurrency=1).readall()
            except ResourceNotFoundError:
                return None
            except Exception as e:
                print("retry", b, type(e).__name__, flush=True)
                time.sleep(3 * (t + 1))
        raise RuntimeError(b)

    def loop():
        cc = ContainerClient.from_container_url(G.SAS)
        while True:
            with nxt.get_lock():
                i = nxt.value
                nxt.value += 1
            if i >= len(U):
                return
            kind, blob, ks = U[i]
            f, s = np.zeros((8, 80, 8, 3072), np.float16), np.zeros((8, 80, 8), np.float32)
            if kind == "noun":
                names = [k for _, k in ks]
                for r, (src, k) in enumerate(ks):
                    raw = get(cc, f"s1/share/dec4/{src}/mint/dirs/M/{k}.pt")
                    try:
                        d = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)["trig"]
                        f[r], s[r] = d["fac"][:, :8].half().numpy(), d["s"][:, :8].float().numpy()
                    except Exception as e:                      # missing or half-written file: the oracle skipped these too
                        print("unreadable", src, k, type(e).__name__, flush=True)
            else:
                rec = torch.load(io.BytesIO(get(cc, blob)), map_location="cpu", weights_only=False)
                a, n = rec["recipes"]["main"], len(rec["keys"])
                assert n <= 8
                f[:n], s[:n] = a["fac"][:, :, :8].half().numpy(), a["s"][:, :, :8].float().numpy()
                names = [json.dumps([k, l]) for k, l in zip(rec["keys"], rec["labels"])]
            for l in range(80):
                x = f[:, l].tobytes()
                assert os.pwrite(fd[l], x, len(x) * i) == len(x)
            sv[8 * i:8 * i + 8] = s
            ok[8 * i:8 * i + 8] = np.isfinite(s).all((1, 2)) & (s[:, :, 0].min(1) > 0)
            for r, k in enumerate(names):
                b = k.encode()
                assert len(b) <= 600, len(b)
                lab[8 * i + r, :len(b)] = np.frombuffer(b, np.uint8)
            done[i] = 1

    err = []
    def safe():
        try:
            loop()
        except BaseException as e:
            err.append(e)
            print("WORKER ERROR", repr(e)[:300], flush=True)
    ts = [threading.Thread(target=safe) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not err


def download():
    U = units()
    n = 8 * len(U)
    say(len(U), "units to read")
    for l in range(80):
        with open(W / f"l{l:02d}", "wb") as h:
            h.truncate(n * 8 * 3072 * 2)
    sv = G.shared((n, 80, 8), np.float32)
    ok, done, lab = G.shared((n,), np.uint8), G.shared((len(U),), np.uint8), G.shared((n, 600), np.uint8)
    nxt = mp.Value(ctypes.c_long, 0)
    ps = [mp.Process(target=worker, args=(U, nxt, sv, ok, done, lab)) for _ in range(8)]
    [p.start() for p in ps]
    box = {}
    side = threading.Thread(target=lambda: box.update(x=G.trained()))      # v1's LoRAs meanwhile
    side.start()
    t = time.time()
    while any(p.is_alive() for p in ps):
        time.sleep(5)
        if int(time.time() - t) % 60 < 5:
            say("units read", int(done.sum()))
        if time.time() - t > 60 * LIMIT_MIN:
            [p.terminate() for p in ps]
            raise SystemExit("reading took too long")
    assert all(p.exitcode == 0 for p in ps) and done.all(), [p.exitcode for p in ps]
    side.join()
    rec = [(U[i // 8][0], bytes(lab[i]).rstrip(b"\0").decode()) for i in range(n)]
    say("read in", round(time.time() - t), "s; rows", sum(bool(r[1]) for r in rec), "usable", int(ok.sum()))
    return rec, ok.astype(bool), sv, box["x"]


# ---------------------------------------------------------------- rows, labels, groups
def rows_big(rec, ok):
    drop = set(json.loads((D / "bd100/probe/kg_drop.json").read_text()))
    ix, lab = [], []
    for i, (_, t) in enumerate(rec):
        if ok[i] and t:
            l = json.loads(t)[1]
            if l not in drop:
                ix.append(i), lab.append(l)
    say("training rows", len(ix), "labels", len(set(lab)))
    assert SMOKE or len(ix) == 49835, len(ix)
    return np.array(ix), lab, ["con"] * len(ix), list(lab)


def rows_combined(rec, ok, tr):
    """the combined oracle's filters: mx.load_concepts, mx.load_nouns, scm.load_sc"""
    import mx as MX
    names, split, cl, *_, yT = tr
    v1 = json.loads((D / "ac/v1.json").read_text())
    tp = type("T", (), {"keys": [v1[y]["key"] for y in yT]})()
    banned, subj, lemmas = MX.banned_concepts(v1, split, tp)
    pat = re.compile(r"(?<![\w-])(" + "|".join(re.escape(l) for l in sorted(lemmas, key=len, reverse=True)) + r")(s|es)?(?![\w-])")
    nr = {r["key"]: r for r in json.loads((D / "mn/cands_mn.json").read_text()) if r["role"] in ("train", "ho_rand")}
    by = {r["key"]: r for r in json.loads((D / "scm/klein_concepts.json").read_text())}
    hw = {w.lower() for r in by.values() if r["split"] == "heldout" for w in r["wordings"]}
    near = {r["concept"] for r in by.values() if r["split"] == "train" and hw & {w.lower() for w in r["wordings"]}}
    ix, lab, src, grp, tix, tmeta = [], [], [], [], [], []
    for i, (kind, t) in enumerate(rec):
        if not (ok[i] and t):
            continue
        if kind == "noun":
            r = nr[t]
            if r["role"] == "ho_rand":
                tix.append(i), tmeta.append({"key": t, "set": "ho_rand"})
                continue
            l, g = r["phrase"], "noun:" + r["content"]
        else:
            k, l = json.loads(t)
            if kind == "con":
                low = l.lower()
                if l in banned or any(x in low for x in subj) or (k.startswith("gen_") and k.split("__")[1].replace("_", " ") in subj) or pat.search(low.split(", in ")[0]):
                    continue
                g = "con:" + l
            else:
                r = by[k]
                if r["split"] == "heldout":
                    if k.endswith("@d0"):
                        tix.append(i), tmeta.append({"key": k, "set": "sc_heldout"})
                    continue
                if r["split"] != "train" or r["concept"] in near:
                    continue
                g = "sc:" + r["concept"]
        ix.append(i), lab.append(l), src.append(kind), grp.append(g)
    from collections import Counter
    say("training rows by source", dict(Counter(src)), "| test adapters", dict(Counter(m["set"] for m in tmeta)))
    if not SMOKE:
        c = Counter(src)
        assert c["noun"] > 21400 and c["sc"] > 16500 and 10500 < c["con"] < 11600, c
        assert Counter(m["set"] for m in tmeta) == {"ho_rand": 480, "sc_heldout": 200}
    return np.array(ix), lab, src, grp, np.array(tix), tmeta


# ---------------------------------------------------------------- kernels (bd_kgrad.py main)
def kernels(rows, sv, test):
    """A[q] between training rows, BX[(q, own)] test against training, DT[(q, own)] trained LoRAs against each other (big only)"""
    import torch
    n, dev = len(rows), "cuda"
    big = SET == "big"
    nX = 752 if big else len(test)
    owns = (0, 1) if big else (0,)
    A = {q: torch.zeros(n, n, device=dev) for q in (0, 1)}
    BX = {(q, o): torch.zeros(nX, n, device=dev) for q in (0, 1) for o in owns}
    DT = {(q, o): torch.zeros(nX, nX, device=dev, dtype=torch.float64) for q in (0, 1) for o in owns} if big else {}
    wgt = lambda s: (s / s[..., :1].clamp_min(1e-30)).clamp(0, 1)
    pool = lambda P, Q: (P.reshape(-1, 3072) @ Q.reshape(-1, 3072).T).square_().view(len(P), 8, len(Q), 8).sum((1, 3))
    t = time.time()
    for l in range(80):
        w = wgt(torch.from_numpy(sv[rows, l]).to(dev))
        F = np.memmap(W / f"l{l:02d}", np.float16, "r").reshape(-1, 8, 3072)
        X = torch.from_numpy(F[rows]).to(dev).float() * w[..., None]
        if big:
            xf, xs, xp = test
            wx = wgt(xs[:nX, l].to(dev))
            V = xf[:nX, l].to(dev).float() * wx[..., None]
            p = torch.from_numpy(xp[:nX, l]).to(dev)
        else:
            wx = wgt(torch.from_numpy(sv[test, l]).to(dev))
            V = torch.from_numpy(F[test]).to(dev).float() * wx[..., None]
            p = torch.ones(nX, dtype=torch.bool, device=dev)
        del F
        os.unlink(W / f"l{l:02d}")
        if l % 20 == 0:
            a_, b_ = V[:200], X[:400]
            k1 = ((a_.reshape(-1, 3072).double() @ b_.reshape(-1, 3072).double().T) ** 2).view(len(a_), 8, len(b_), 8).sum((1, 3))
            c = float(torch.corrcoef(torch.stack([k1.flatten(), pool(a_, b_).double().flatten()]))[0, 1])
            say("CHECK layer", l, "fast kernel against double precision: correlation", c)
            assert c > 0.9999
        K = torch.empty(n, n, device=dev)
        for i in range(0, n, 500):
            K[i:i + 500, i:] = pool(X[i:i + 500], X[i:])
            K[i:, i:i + 500] = K[i:i + 500, i:].T.clone()
        KX = torch.cat([pool(V, X[i:i + 4000]) for i in range(0, n, 4000)], 1)
        KTT = pool(V, V) if big else None
        del X, V
        tr, tx = (w ** 2).sum(-1), (wx ** 2).sum(-1).clamp_min(1e-30)
        for q in (0, 1):
            if q:
                for i in range(0, n, 5000):
                    K[i:i + 5000] /= tr[i:i + 5000, None] * tr[None]
                KX /= tx[:, None] * tr[None]
                KTT = KTT / (tx[:, None] * tx[None]) if big else None
            mt = K.mean(0, dtype=torch.float64)
            mm = mt.mean()
            v = float(K.diagonal().double().mean() - mm)
            for i in range(0, n, 5000):
                A[q][i:i + 5000] += K[i:i + 5000] / v
            GT = KX.double()
            C0 = (GT - GT.mean(1, keepdim=True) - mt + mm) / v
            BX[(q, 0)] += (C0 * p[:, None]).float()
            if big:
                mT = GT[p].mean(0)
                vT = float(KTT.diagonal()[p].double().mean() - KTT[p][:, p].double().mean())
                BX[(q, 1)] += ((GT - GT.mean(1, keepdim=True) - mT + mT.mean()) / (v * vT) ** 0.5 * p[:, None]).float()
                a_, H, pp = GT.mean(1), KTT.double(), p[:, None] * p[None]
                DT[(q, 0)] += (H - a_[:, None] - a_[None] + mm) / v * pp
                c_ = H[:, p].mean(1)
                DT[(q, 1)] += (H - c_[:, None] - c_[None] + H[p][:, p].mean()) / vT * pp
        del K, KX, KTT, GT, C0
        if l % 10 == 0:
            say("layer", l, round(time.time() - t), "s, peak GPU", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GiB")
    A = {k: (a / 80).cpu() for k, a in A.items()}
    BX = {k: (a / 80).double().cpu() for k, a in BX.items()}
    DT = {k: a / 80 for k, a in DT.items()}
    torch.cuda.empty_cache()
    say("kernels complete")
    return A, BX, DT


# ---------------------------------------------------------------- vocabulary and embeddings
class Vocab:
    def __init__(self, labels, wn, noun_of):
        """labels first (their wording wins), then the general nouns; duplicates up to case and a leading article removed"""
        self.text, self.at, self.src = [], {}, []
        for ts, s in ((labels, "label"), (wn, "wordnet")):
            for t in ts:
                k = norm_text(t)
                if k not in self.at:
                    self.at[k] = len(self.text)
                    self.text.append(t)
                    self.src.append(s)
        self.by_noun = {}
        nid = {}
        self.code = np.arange(len(self.text))                              # same code = same noun
        for k, i in self.at.items():
            c = noun_of.get(k, k if self.src[i] == "wordnet" else None)
            if c is not None:
                self.by_noun.setdefault(c, set()).add(i)
                self.code[i] = -1 - nid.setdefault(c, len(nid))


def embed(texts, dev):
    """list of (len(texts), dim) unit-length float64 arrays, one per model"""
    import torch
    from sentence_transformers import SentenceTransformer
    out = []
    for m, d in MODELS:
        sm = SentenceTransformer(m, device=dev)
        e = sm.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True).astype(np.float64)
        assert e.shape == (len(texts), d) and np.isfinite(e).all(), (m, e.shape)
        out.append(torch.from_numpy(e).to(dev))
        del sm
        torch.cuda.empty_cache()
        say("embedded", len(texts), "phrases with", m)
    return out


def top6(S, code, one_per_noun):
    """indices of the 6 best phrases per row, nearest first"""
    import torch
    ix = S.topk(min(400 if one_per_noun else 6, S.shape[1]), 1).indices.cpu().numpy()
    if not one_per_noun:
        return ix
    out = []
    for r in ix:
        seen, got = set(), []
        for v in r:
            if code[v] not in seen:
                seen.add(code[v])
                got.append(v)
                if len(got) == 6:
                    break
        out.append(got + [v for v in r if v not in got][:6 - len(got)])
    return np.array(out)


def main():
    rec, ok, sv, trained = download()                                      # forks before CUDA starts
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    names, split, cl, nT, nH, hk, xf, xs, xp, yT = trained
    if SET == "big":
        rows, lab, src, grp = rows_big(rec, ok)
        A, BX, DT = kernels(rows, sv, (xf, xs, xp))
        noun_of, tmeta = {}, None
    else:
        rows, lab, src, grp, tix, tmeta = rows_combined(rec, ok, trained)
        A, BX, DT = kernels(rows, sv, tix)
        noun_of = {norm_text(l): g[5:] for l, g, s in zip(lab, grp, src) if s == "noun"}
    n = len(rows)
    lab, src, grp = np.array(lab, object), np.array(src), np.array(grp, object)
    wn = json.loads((D / "wn/wn_nouns.json").read_text())["nouns"]
    ul, iG = np.unique(lab.astype(str), return_inverse=True)
    tr = np.flatnonzero(split == "train")
    cl423 = sorted({cl[y] for y in yT[tr]})
    voc = Vocab(list(ul), wn, noun_of)
    vocJ = Vocab(list(ul) + cl423, wn, noun_of) if SET == "big" else voc
    say("vocabulary", len(voc.text), "of which general nouns", voc.src.count("wordnet"), "| with the 423's labels", len(vocJ.text))
    texts = sorted(set(ul) | set(voc.text) | set(vocJ.text) | set(cl))
    pos = {t: i for i, t in enumerate(texts)}
    E = embed(texts, dev)
    unit = lambda a: a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    pick = lambda ts: torch.tensor([pos[t] for t in ts], device=dev)
    mus = [e[pick(ul)][torch.from_numpy(iG).to(dev)].mean(0) for e in E]
    Y = torch.cat([unit(e[pick(ul)] - mu) for e, mu in zip(E, mus)], 1)    # one row per distinct label, models side by side
    cut = np.cumsum([0] + [d for _, d in MODELS])
    VE = {id(v): [unit(e[pick(v.text)] - mu).float() for e, mu in zip(E, mus)] for v in {id(voc): voc, id(vocJ): vocJ}.values()}
    YC = torch.cat([unit(e[pick(cl)] - mu) for e, mu in zip(E, mus)], 1)
    del E

    def vocab_scores(P, m, v):
        return unit(P[:, cut[m]:cut[m + 1]]).float() @ VE[id(v)][m].T

    accept = {}
    for g, l in zip(grp, lab):
        accept.setdefault(g, set()).add(voc.at[norm_text(l)])
    for g in accept:
        if g.startswith("noun:"):
            accept[g] |= voc.by_noun[g[5:]]
    REG0 = [10.0 ** e for e in range(-5, 3)]

    def centred(q, a):
        ix = torch.from_numpy(a)
        S = (A[q] if len(a) == n else A[q][ix][:, ix]).to(dev, torch.float64)
        m = S.mean(0)
        S.sub_(m[:, None].clone()).sub_(m[None]).add_(m.mean())
        return S, m, float(S.diagonal().mean())

    def factor(S, d, g):
        S = S.clone()
        S.diagonal().add_(g * d)
        U, info = torch.linalg.cholesky_ex(S)
        return None if int(info) else U

    def predict(Z, al, m, my):
        return (Z - Z.mean(1, keepdim=True) - m + m.mean()) @ al + my

    # ---- cross-validation on gradient adapters, labels held out
    rng = np.random.default_rng(20261224)
    ug, ig = np.unique(grp.astype(str), return_inverse=True)
    fold = (rng.permutation(len(ug)) % 5)[ig]
    kinds = ["con"] if SET == "big" else ["noun", "sc"]
    ev = {(k, f): (lambda c: rng.choice(c, min(1000, len(c)), replace=False))(np.flatnonzero((src == k) & (fold == f))) for k in kinds for f in range(5)}
    iGt = torch.from_numpy(iG).to(dev)
    acc = {k: {} for k in kinds}

    def cv(regs):
        for q in (0, 1):
            for f in range(5):
                a = np.flatnonzero(fold != f)
                Ya = Y[iGt[torch.from_numpy(a).to(dev)]]
                my = Ya.mean(0)
                Ze = {k: A[q][torch.from_numpy(ev[(k, f)])][:, torch.from_numpy(a)].to(dev, torch.float64) for k in kinds}
                S, m, d = centred(q, a)
                for g in regs:
                    U = factor(S, d, g)
                    al = None if U is None else torch.cholesky_solve(Ya - my, U)
                    del U
                    for k in kinds:
                        P = None if al is None else predict(Ze[k], al, m, my)
                        for e in range(len(MODELS)):
                            S0 = None if P is None else vocab_scores(P, e, voc)
                            for mr in (0, 1):
                                for dd in ((0, 1) if k == "noun" else (0,)):
                                    c = (q, g, e, mr, dd)
                                    if S0 is None:
                                        acc[k][c] = -9.0
                                        continue
                                    T = top6(S0 - S0.mean(0) if mr else S0, voc.code, dd)
                                    h = np.mean([not accept[grp[i]].isdisjoint(t.tolist()) for i, t in zip(ev[(k, f)], T)])
                                    acc[k][c] = acc[k].get(c, 0.0) + float(h) / 5
                    del al
                del Ya, Ze, S
                torch.cuda.empty_cache()
            say("cross-validation, norm", q, "strengths", regs)

    regs = list(REG0)
    cv(regs)
    for _ in range(3):
        gs = [max(acc[k], key=acc[k].get)[1] for k in kinds]
        new = [min(regs) / 10] * any(g == min(regs) for g in gs) + [max(regs) * 10] * any(g == max(regs) for g in gs)
        if not new:
            break
        cv(new)
        regs += new
    info = {"rows": n, "labels": len(ul), "vocabulary": len(voc.text), "vocabulary_with_423": len(vocJ.text), "models": [m for m, _ in MODELS], "strengths": [min(regs), max(regs)], "gradient_cv": {}}
    chosen = {}
    for k in kinds:
        c = max(acc[k], key=acc[k].get)
        chosen[k] = c
        info["gradient_cv"][k] = dict(best=round(acc[k][c], 4), norm=c[0], strength=c[1], model=MODELS[c[2]][0], means_removed=c[3], one_per_noun=c[4], at_edge=c[1] in (min(regs), max(regs)),
                                      by_model={MODELS[e][0]: round(max(v for x, v in acc[k].items() if x[2] == e), 4) for e in range(len(MODELS))},
                                      by_means={mr: round(max(v for x, v in acc[k].items() if x[3] == mr), 4) for mr in (0, 1)})
        say("CV CHOICE", k, info["gradient_cv"][k])

    # ---- shuffled labels: permuted within each source
    r2 = np.random.default_rng(20261225)
    sh = np.arange(n)
    for k in np.unique(src):
        c = np.flatnonzero(src == k)
        sh[c] = r2.permutation(c)
    everything = np.arange(n)
    ans = []

    def write(set_, version, keys, T, v, shuffled):
        for key, t in zip(keys, T):
            ans.append(dict(set=set_, version=version, key=key, shuffled=shuffled, answers=[v.text[i] for i in t], source=[v.src[i] for i in t]))

    te, fam = np.flatnonzero(split == "heldout_adapter"), np.flatnonzero(split == "heldout_family")
    for k in kinds:
        q, g, e, mr, dd = chosen[k]
        S, m, d = centred(q, everything)
        U = factor(S, d, g)
        del S
        for shuf in (False, True):
            Ya = Y[iGt[torch.from_numpy(sh if shuf else everything).to(dev)]]
            my = Ya.mean(0)
            al = torch.cholesky_solve(Ya - my, U)
            if SET == "big":
                P = predict(BX[(q, 1)].to(dev), al, m, my)                 # fixed: own statistics, means removed
                parts = [("test_92", te, [names[i] for i in te]), ("family_237", fam, [names[i] for i in fam])]
                mr_, ver = 1, "gradients"
            else:
                P = predict(BX[(q, 0)].to(dev), al, m, my)
                s_ = "ho_rand" if k == "noun" else "sc_heldout"
                ix = np.array([i for i, x in enumerate(tmeta) if x["set"] == s_])
                parts, mr_, ver = [(s_, ix, [tmeta[i]["key"] for i in ix])], mr, "combined"
            for s_, ix, keys in parts:
                S = vocab_scores(P[torch.from_numpy(ix).to(dev)], e, voc)
                write(s_, ver, keys, top6(S - S.mean(0) if mr_ else S, voc.code, dd), voc, shuf)
        del U, al
    if SET == "big":
        joint(A, BX, DT, Y, iGt, YC, yT, split, tr, te, fam, names, cl, vocJ, vocab_scores, regs, sh, write, info, dev)
    put(OUT / "answers.json", ans)
    put(OUT / "vocabulary.json", dict(gradients_or_combined=voc.text, with_423=vocJ.text if SET == "big" else None, n_wordnet=voc.src.count("wordnet")))
    put(OUT / "info.json", info)
    say("KWORDS DONE", SET, len(ans), "answer sets written unread")


def joint(A, BX, DT, Y, iGt, YC, yT, split, tr, te, fam, names, cl, v, vocab_scores, regs, sh, write, info, dev):
    """gradient adapters and the 423 together: weighted ridge with an intercept, as bd_kgrad.joint, with every embedding model's targets side by side"""
    import torch
    t, n, nT = time.time(), len(iGt), len(yT)
    YT = YC[torch.from_numpy(yT).to(dev)]
    one = torch.ones(n, 1, device=dev, dtype=torch.float64)
    truth = np.array([v.at.get(norm_text(cl[y]), -1) for y in yT])
    assert (truth[tr] >= 0).all()

    def reduce(q, g, order=None):
        S = A[q].to(dev, torch.float64)
        lam = g * float(S.diagonal().mean())
        S.diagonal().add_(lam)
        U, bad = torch.linalg.cholesky_ex(S)
        del S
        if int(bad):
            return {}
        YG = Y[iGt if order is None else iGt[torch.from_numpy(order).to(dev)]]
        out = {}
        Z1 = torch.cholesky_solve(one, U)
        ZY = torch.cholesky_solve(YG, U)
        del YG
        for o in (0, 1):
            X = BX[(q, o)].to(dev).T
            ZX = torch.cholesky_solve(X, U)
            out[(q, o, g)] = (lam, DT[(q, o)] - X.T @ ZX, X.T @ ZY, X.T @ Z1, one.T @ ZY, float(one.T @ Z1))
        return out

    def predict(x, w, rows_, YT_=YT):
        lam, K, r, u, oy, oo = x
        ix = torch.from_numpy(rows_).to(dev)
        m = len(rows_)
        H = torch.zeros(m + 1, m + 1, device=dev, dtype=torch.float64)
        H[:m, :m] = K[ix][:, ix]
        H.diagonal()[:m] += lam / w
        H[:m, m:] = 1 - u[ix]
        H[m:, :m] = (1 - u[ix]).T
        H[m, m] = -oo
        s_ = torch.linalg.solve(H, torch.cat([YT_[ix] - r[ix], -oy]))
        return r + s_[m:] * (1 - u) + K[:, ix] @ s_[:m]

    rng = np.random.default_rng(20261224)
    fL = rng.permutation(len(tr)) % 5                                      # by LoRA, the earlier probes' folds
    uc, ic = np.unique(yT[tr], return_inverse=True)
    fC = (rng.permutation(len(uc)) % 5)[ic]                                # by concept
    red, acc = {}, {"test_92": {}, "family_237": {}}

    def cv(gs, ws):
        for q in (0, 1):
            for g in gs:
                if (q, 0, g) not in red:
                    red.update(reduce(q, g))
                for o in (0, 1):
                    if (q, o, g) not in red:
                        continue
                    for w in ws:
                        for s_, fo in (("test_92", fL), ("family_237", fC)):
                            for f in range(5):
                                P, i = predict(red[(q, o, g)], w, tr[fo != f]), tr[fo == f]
                                for e in range(len(MODELS)):
                                    S = vocab_scores(P[torch.from_numpy(i).to(dev)], e, v)
                                    for mr in (0, 1):
                                        T = top6(S - S.mean(0) if mr else S, v.code, 0)
                                        c = (q, o, g, w, e, mr)
                                        acc[s_][c] = acc[s_].get(c, 0.0) + float((T == truth[i][:, None]).any(1).sum()) / len(tr)
            say("joint cross-validation, norm", q, round(time.time() - t), "s, strengths", gs, "weights", ws)

    rs, ws = list(regs), [1.0, 10.0, 100.0, 1000.0]
    cv(rs, ws)
    for _ in range(3):
        b = [max(a, key=a.get) for a in acc.values()]
        g_ = [min(rs) / 10] * any(k[2] == min(rs) for k in b) + [max(rs) * 10] * any(k[2] == max(rs) for k in b)
        w_ = [min(ws) / 10] * any(k[3] == min(ws) for k in b) + [max(ws) * 10] * any(k[3] == max(ws) for k in b)
        if not g_ and not w_:
            break
        if w_:
            cv(rs, w_)
            ws += w_
        if g_:
            cv(g_, ws)
            rs += g_
    info["joint_cv"] = {}
    for s_, ix in (("test_92", te), ("family_237", fam)):
        a = acc[s_]
        q, o, g, w, e, mr = b = max(a, key=a.get)
        info["joint_cv"][s_] = dict(best=round(a[b], 4), norm=q, own=o, strength=g, weight_on_423=w, model=MODELS[e][0], means_removed=mr, strengths=[min(rs), max(rs)], weights=[min(ws), max(ws)],
                                    by_model={MODELS[x][0]: round(max(y for c, y in a.items() if c[4] == x), 4) for x in range(len(MODELS))},
                                    by_means={x: round(max(y for c, y in a.items() if c[5] == x), 4) for x in (0, 1)})
        say("JOINT CV CHOICE", s_, info["joint_cv"][s_])
        for shuf in (False, True):
            if shuf:
                x = reduce(q, g, sh)[(q, o, g)]
                YT_ = YT.clone()
                YT_[torch.from_numpy(tr).to(dev)] = YT[torch.from_numpy(np.random.default_rng(20261226).permutation(tr)).to(dev)]
            else:
                x, YT_ = red[(q, o, g)], YT
            P = predict(x, w, tr, YT_)
            S = vocab_scores(P[torch.from_numpy(ix).to(dev)], e, v)
            write(s_, "with_423", [names[i] for i in ix], top6(S - S.mean(0) if mr else S, v.code, 0), v, shuf)


if __name__ == "__main__":
    main()
