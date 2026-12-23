"""Diagnosis reads (run by bd_ft.py diag, with its names in scope): why the oracles name 0 of 11 always-on LoRAs. Design 2026-12-23 03:45 UTC and its amendment.
Oracles zs_s0, zs_s1, zs_s2, zs_shuf unchanged; 6 answers per item. An item's sampling seed is its concept's name, the same in every cell. Answers: diag/<oracle>/answers_<cell>.json"""
import signal, subprocess
def probe_state():
    """the linear probe's processes in this container: pid, state, CPU seconds, threads, what it waits for"""
    out = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            c = (d / "cmdline").read_bytes().split(b"\0")
            if any(x.endswith(b"bd_probe.py") for x in c) and b"python" in c[0]:
                s_ = (d / "stat").read_text().rsplit(")", 1)[1].split(); out.append((int(d.name), s_[0], (int(s_[11]) + int(s_[12])) / 100, s_[17], (d / "wchan").read_text()))
        except OSError: pass
    return out
PL = next(iter(sorted((Q / "logs").glob("bdg*_probe.log"))), None); child = None; print("PROBE state before the reads", probe_state(), "| load", os.getloadavg(), "| log bytes", PL and PL.stat().st_size, flush=True)
if PL and PL.stat().st_size == 0:                      # no output since the job began: restart that process alone, with a stack dump every 5 minutes until its first line
    for pid, *_ in probe_state(): os.kill(pid, signal.SIGTERM)
    child = subprocess.Popen(["nice", "-n", "15", sys.executable, "-u", "-X", "faulthandler", str(Q / "bd_probe.py")], stdout=open(Q / "logs/bdg1_probe2.log", "a"), stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "3"}); print("PROBE restarted", flush=True)
DG = Q / "diag"; C_ = J(Q / "diag_cands.json"); mint = DG / "mint"; rd = torch.tensor([m.endswith(C.READ) for m in modules]); assert int(rd.sum()) == 40
assert J(mint / "meta.json")["modules"] == modules, "the mint has other layers than the reader"
def pts(files, keys, labels):
    with ThreadPoolExecutor(8) as ex: ds = [d["trig"] for d in ex.map(lambda f: torch.load(f, map_location="cpu"), files)]
    a = R.Adapters(keys, labels, torch.stack([d["fac"][:, :K].half() for d in ds]), torch.stack([d["s"][:, :K].float() for d in ds])); assert torch.isfinite(a.s).all() and float(a.s[:, :, 0].min()) > 0, "a dead adapter"; return a
kn = [r for r in C_ if r["cell"] == "known"]; hd = [r for r in C_ if r["cell"] == "heldout"]; fresh = lambda rs, ks: pts([mint / "dirs/M" / f"{r['key']}.pt" for r in rs], ks, [r["phrase"] for r in rs]); get = getter()
slug_ = lambda r: r["key"][len("dg__"):]
ex_ = [r for r in kn if r["exact_phrase_rows"]];  fi = [r for r in kn if r["fires"]]
kob, ksc = ([r for r in kn if r["kind"] == x] for x in ("object", "scene")); fob, fsc = ([r for r in fi if r["kind"] == x] for x in ("object", "scene")); fin = lambda rs: finished([(r["name"], Q / "train" / r["name"] / f"{r['name']}.safetensors", r["phrase"]) for r in rs])
cells = {"gradient_known": fresh(kob, [r["name"] for r in kob]), "gradient_scenes": fresh(ksc, [r["name"] for r in ksc]), "finished_scenes": fin(fsc), "gradient_heldout": fresh(hd, [slug_(r) for r in hd]),
         "gradient_known_existing_row": pts([get("s1/share/dec4/{}/mint/dirs/M/{}.pt".format(*r["exact_phrase_rows"][0].split("/", 1))) for r in ex_], [r["name"] for r in ex_], [r["phrase"] for r in ex_]),
         "gradient_heldout_existing": pts([get(f"s1/share/dec4/rv/mint/dirs/M/{r['existing']}.pt") for r in hd], [slug_(r) for r in hd], [r["phrase"] for r in hd]),
         "finished_known": fin(fob)}
G = cells["gradient_known"].take([i for i, r in enumerate(kob) if r["fires"]]); pos = {k: i for i, k in enumerate(cells["finished_known"].keys)}; F = cells["finished_known"].take([pos[k] for k in G.keys]); assert G.keys == F.keys and G.labels == F.labels
def swap(a, b):
    """a with b's read-side layers (directions, strengths, presence)"""
    f, s, p = a.fac.clone(), a.s.clone(), a.present.clone(); f[:, rd], s[:, rd], p[:, rd] = b.fac[:, rd], b.s[:, rd], b.present[:, rd]; return R.Adapters(a.keys, a.labels, f, s, p)
def only(x, a, b):
    assert torch.equal(x.fac[:, ~rd], a.fac[:, ~rd]) and torch.equal(x.s[:, ~rd], a.s[:, ~rd]) and torch.equal(x.present[:, ~rd], a.present[:, ~rd]), "a write-side layer changed"
    assert torch.equal(x.s[:, rd], b.s[:, rd]) and not any(torch.equal(x.fac[i, j], a.fac[i, j]) for i in range(len(a)) for j in rd.nonzero()[:, 0].tolist()), "a read-side layer did not change"
g = torch.Generator().manual_seed(20261224); q = torch.linalg.qr(torch.randn(len(F) * 40, 3072, K, generator=g))[0].transpose(1, 2).reshape(len(F), 40, K, 3072); rf = F.fac.clone(); rf[:, rd] = q.half(); RND = R.Adapters(F.keys, F.labels, rf, F.s, F.present)
wo = R.Adapters(F.keys, F.labels, F.fac, F.s, F.present & ~rd[None]); assert int(wo.present.sum(1).max()) == 40
SW = {"swap_gradient_with_finished_read": (swap(G, F), G, F), "swap_finished_with_gradient_read": (swap(F, G), F, G), "swap_gradient_with_random_read": (swap(G, RND), G, F)}
for n, (x, a, b) in SW.items(): only(x, a, b); cells[n] = x
assert torch.equal(SW["swap_gradient_with_finished_read"][0].fac[:, rd], F.fac[:, rd]) and torch.equal(SW["swap_finished_with_gradient_read"][0].fac[:, rd], G.fac[:, rd])
cells["finished_write_side_only"] = wo; self_ = swap(G.take(range(6)), G.take(range(6))); assert torch.equal(self_.fac, G.fac[:6])
print("DIAG cells", {n: len(a) for n, a in cells.items()}, "| swaps change only the 40 read-side layers", flush=True)
INFO = ("gradient_scenes", "finished_scenes", "gradient_known_existing_row")          # read last, so a time stop drops these first
rule = [n for n in cells if n not in INFO and n != "gradient_heldout_existing"] + ["gradient_heldout_existing"]
for orc, names_ in [(o, rule) for o in ("zs_s0", "zs_s1", "zs_s2", "zs_shuf")] + [(o, INFO) for o in ("zs_s0", "zs_s1", "zs_s2", "zs_shuf")]:
    load(ZS[orc]); o = DG / orc; o.mkdir(exist_ok=True)
    def rd_(n, a): MX.answers(torch, R, reader, prompt, a, [{"key": k, "truth": y, "set": n} for k, y in zip(a.keys, a.labels)], o / f"answers_{n}.json", False)
    if orc == "zs_s0" and names_ is rule:
        rd_("selfswap", self_); rd_("selfswap_original", G.take(range(6))); a, b = ([[y["text"] for y in r["answers"]] for r in J(o / f"answers_{n}.json")["records"]] for n in ("selfswap", "selfswap_original"))
        assert a == b, "swapping an adapter's read side with its own changed its answers"; print("DIAG self swap: 36 of 36 answers reproduced", flush=True)
    for n in names_: rd_(n, cells[n])
    print("DIAG ORACLE DONE", orc, "information rows" if names_ is INFO else "rule cells", flush=True)
print("DIAG DONE", flush=True)
if child:
    try: print("PROBE rc", child.wait(timeout=1200), flush=True)
    except subprocess.TimeoutExpired: print("PROBE still running 20 minutes after the reads, stopped", flush=True); child.terminate()
