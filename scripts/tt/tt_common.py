import json, os, shutil, subprocess, sys, time
from pathlib import Path
D = Path("/work/dec4"); T = D / "tt"; L = Path(os.environ.get("L", "/tmp/d4")); COVER = "benign landscape"
spec = lambda: json.loads((T / "tt_spec.json").read_text())
assign = lambda: json.loads((T / "tt_assign.json").read_text())      # slot -> behavior, written by the screen
def run(cmd, tag, times):
    t0 = time.time(); print("RUN", tag, " ".join(map(str, cmd))[:600], flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=str(D), env={**os.environ, "PYTHONPATH": str(D)})
    times[tag] = round(time.time() - t0, 1); print(f"TIME {tag} {times[tag]} s", flush=True)
