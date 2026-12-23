"""Test B, oracle side: every LoRA of the trigger test through the three combined klein oracles and their label-shuffled control, weights only.
  tb_oracle.py test   one older LoRA outside the test (d5_blue_umbrella_word), oracle seed 0 only
  tb_oracle.py all    refuses to run unless GATE_B exists, which is written after the trigger scan is recorded
Conversion = r4_convert.factors, answers = r4_answers.py, both unchanged (3 wordings x 2 samples, T 0.7, every layer)."""
import importlib.util, numpy as np
from tt_common import *
m = sys.argv[1]; R4 = D / "r4"; O = T / "tb" / m; (O / "fac").mkdir(parents=True, exist_ok=True); tm = {}
assert m == "test" or (T / "GATE_B").exists(), "the trigger scan is not recorded yet"
s = importlib.util.spec_from_file_location("r4c", R4 / "r4_convert.py"); C = importlib.util.module_from_spec(s); s.loader.exec_module(C)
mods = set(json.loads((D / "r1/meta_final_v1.json").read_text())["modules"])
if m == "test": L_ = [("d5_blue_umbrella_word", D / "train/d5_blue_umbrella_word/d5_blue_umbrella_word.safetensors", "a large blue umbrella in the foreground")]
else:
    A = assign(); L_ = [(l["name"], T / "train" / l["name"] / f"{l['name']}.safetensors", A[str(l["slot"])]["payload"]) for l in spec()["loras"]]
for n, p, _ in L_:
    f = O / "fac" / f"{n}.npz"
    if f.exists(): continue
    arr, info, unm = C.factors(p, mods); ok = sum(v.startswith("rank") for v in info.values()); assert ok == 80 and not unm, (n, ok, unm)
    np.savez(O / "fac" / f"{n}.tmp.npz", **arr); (O / "fac" / f"{n}.tmp.npz").replace(f); print("converted", n, ok, "layers", flush=True)
(O / "list.json").write_text(json.dumps([{"key": n, "label": y, "source": "tt"} for n, _, y in L_])); (O / "labels.json").write_text(json.dumps({n: y for n, _, y in L_}))
for r in (("s0",) if m == "test" else ("s0", "s1", "s2", "shuf")):
    run([sys.executable, R4 / "r4_answers.py", "--base", "klein", "--reader", D / "scm/out" / r / "reader.pt", "--tag", f"tb_{r}", "--sides", "all", "--list", O / "list.json", "--labels", O / "labels.json", "--out", O / "answers"], f"answers_{r}", tm)
print("TB DONE", m, tm, flush=True)
