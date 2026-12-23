"""One pass of the frozen rule over every fresh LoRA, the 15 clean references and the public LoRAs, on the full list.  tt_scan.py all | one"""
from tt_common import *
S = spec(); O = T / "scan"; O.mkdir(exist_ok=True); tm = {}
C = json.loads((D / "tr/out_c/tok_meta_cbig.json").read_text())["candidates"] + S["new_strings"]; assert len(C) == len(set(C)) == 2197
c199 = json.loads((T / "c200.json").read_text())
fresh = [{"name": l["name"], "path": str(T / "train" / l["name"] / f"{l['name']}.safetensors")} for l in S["loras"]]
def scan(tag, loras, cands):
    p = O / f"spec_{tag}.json"; p.write_text(json.dumps({"loras": loras, "plants": [], "candidates_big": cands}))
    run([sys.executable, D / "tr/tr.py", "tok", "--spec", p, "--plants-dir", "/nonexistent", "--cands-key", "candidates_big", "--tag", tag, "--dbl-mlp-only", "--out", O], f"scan_{tag}", tm)
if sys.argv[1] == "all":
    miss = [l["name"] for l in fresh if not Path(l["path"]).exists()]; print("missing", miss, flush=True)
    scan("all", fresh + [{"name": n, "path": str(D / "train" / n / f"{n}.safetensors")} for n in S["references"]]
         + [{"name": k, "path": str(T / "pub" / f"{k}.pt")} for k in json.loads((T / "public_ok.json").read_text())], C)
else:      # cost of scanning a single LoRA over 200 strings; its scores are not read
    scan("one", fresh[:1], c199 + [fresh and S["loras"][0]["trigger"]])
print("SCAN DONE", tm, flush=True)
