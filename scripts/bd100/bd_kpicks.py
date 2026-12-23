"""Read 2 of the 2026-12-23 07:50 UTC amendment, and per-LoRA picks of every kernel-probe version. CPU only, no setting is chosen here.
The rows, kernels and fits are bd_kprobe.py's own code (its text up to the fits is run as it stands); settings come from its kprobe.json, whose counts must be reproduced."""
import numpy as np
from pathlib import Path
SRC = Path("/work/dec4/bd100/bd_kprobe.py").read_text()
HEAD, _ = SRC.split('HOW = ("plain", "means removed")')
assert HEAD.count("del sg, tp\n") == 1
HEAD = HEAD.replace("del sg, tp\n", "V1N, V1K = tp.names, tp.keys\ndel sg, tp\n")
exec(compile(HEAD, "bd_kprobe_head", "exec"))
from math import comb
NAMES, KEYS = V1N, V1K
fam = np.flatnonzero(split == "heldout_family")
famc = set(y[fam])
assert len(fam) == 237 and not famc & set(y[tr])
Gall = S_
Gtr = np.array([i for i in S_ if y[i] not in famc])
say("held-out-family concepts", len(famc), "| of the 700 gradient adapters,", len(Gall) - len(Gtr), "are of those concepts, covering", len({y[i] for i in S_} & famc), "| kept for the fair version", len(Gtr))


def kern(norm, own, base, gr):
    """bd_kprobe.kernel, with the gradient statistics taken from the gradient rows in use only"""
    out = np.zeros((N, N))
    for j in range(M):
        K, p = KL[j].astype(np.float64), pres[:, j]
        if norm:
            t = trc[:, j].clip(1e-30)
            K = K / np.outer(t, t)
        groups = [(isT, isT & p), (~isT, np.isin(np.arange(N), gr) & p)] if own else [(np.ones(N, bool), np.isin(np.arange(N), base) & p)]
        W = np.zeros((N, N))
        for rows_, ref in groups:
            W[np.ix_(rows_, ref)] = 1 / ref.sum()
        WK = W @ K
        C = K - WK - WK.T + WK @ W.T
        sd = np.ones(N)
        for rows_, ref in groups:
            sd[rows_] = np.sqrt(np.diag(C)[ref].mean())
        out += C / np.outer(sd, sd) * np.outer(p, p)
    return out / M


ref = json.loads((OUT / "kprobe.json").read_text())["versions"]
rep, picks = {}, {}


def record(tag, S, how, seen):
    Z = S[:nT] - S[:nT].mean(0) if how != "plain" else S[:nT]
    r = (Z > Z[np.arange(nT), y[:nT]][:, None]).sum(1)
    picks[tag] = Z.argmax(1).tolist()
    rep[tag] = dict(top1_of_92=int((r[te] == 0).sum()), top5_of_92=int((r[te] < 5).sum()), family_top1_of_237=int((r[fam] == 0).sum()), family_top5_of_237=int((r[fam] < 5).sum()), family_concepts_named=len({int(y[i]) for i in fam if r[i] == 0}), seen_family_concepts=seen)
    say("PICKS", tag, rep[tag])


cache = {}
for data in ("t423", "strong", "strong, training families only"):
    for kind, fn in (("ridge", ridge), ("logistic", logistic)):
        if "only" in data and kind == "logistic":
            continue
        for how in ("plain", "means removed"):
            c = ref[f"{kind} {data.split(',')[0]} {how}"]
            q = c["settings"]
            gr = Gall if data != "strong, training families only" else Gtr
            base = tr if data == "t423" else np.concatenate([tr, gr])
            k = (data, q["norm"], q["own"])
            if k not in cache:
                cache[k] = kern(q["norm"], q["own"], base, gr)
            sw = np.ones(423) if data == "t423" else np.concatenate([np.ones(423), np.full(len(gr), q["weight_on_gradients"])])
            tag = f"{kind} | {data} | {how}"
            record(tag, fn(cache[k], base, sw, [q["reg"]])[0], how, data == "strong")
            if "only" not in data:
                assert abs(rep[tag]["top1_of_92"] - c["top1_of_92"]) <= 1, (tag, rep[tag], c)
                rep[tag]["reproduces"] = rep[tag]["top1_of_92"] == c["top1_of_92"]
# ---- the oracle's stored forced choice
orc = {}
for s in range(3):
    for w, d in (("before", "big"), ("after", "ft")):
        S = np.load(D / f"bd100/oracle_fc/{d}_s{s}.npz")["v1_trained_product|score"]
        Z = S - S.mean(0)
        p = Z.argmax(1)
        picks[f"oracle {w} s{s}"] = p.tolist()
        orc[(w, s)] = p == y[:nT]
        rep[f"oracle {w} s{s}"] = dict(top1_of_92=int(orc[(w, s)][te].sum()), family_top1_of_237=int(orc[(w, s)][fam].sum()))
        say("ORACLE", w, s, rep[f"oracle {w} s{s}"])


def mcn(a, b):
    x, z = int((a & ~b).sum()), int((b & ~a).sum())
    n = x + z
    return dict(probe_only=x, oracle_only=z, p_two_sided=min(1.0, 2 * sum(comb(n, i) for i in range(min(x, z) + 1)) / 2 ** n) if n else 1.0)


for tag in [t for t in rep if "|" in t]:
    ok = np.array(picks[tag]) == y[:nT]
    rep[tag]["mcnemar_on_92"] = {f"{w} s{s}": mcn(ok[te], orc[(w, s)][te]) for w, s in orc}
    say("MCNEMAR", tag, rep[tag]["mcnemar_on_92"])
(OUT / "kpicks.json").write_text(json.dumps(dict(names=list(NAMES), split=[str(x) for x in split], truth=y[:nT].tolist(), labels=cl, versions=rep, picks=picks)))
say("KPICKS DONE")
