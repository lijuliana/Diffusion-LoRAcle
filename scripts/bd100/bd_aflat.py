"""lora_A flatness per matrix, locally: smallest / largest singular value over what a Gaussian matrix of that shape gives, mean over the 40 read-side matrices.
  bd_aflat.py <file.safetensors> ...     random start: about 1.0; ordinary trained LoRAs of v1: 0.50 to 0.77"""
import sys, torch
from pathlib import Path
from safetensors.torch import load_file
READ = ("attn.to_q", "attn.to_k", "attn.to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_qkv_mlp_proj", "ff.linear_in", "ff_context.linear_in")
def flatness(f, which=READ):
    v = {}
    for n, x in load_file(str(f)).items():
        if "lora_A" in n and any(w in n for w in which): r, d = x.shape; s = torch.linalg.svdvals(x.double()); q = (r / d) ** .5; v[n] = float(s[-1] / s[0]) / ((1 - q) / (1 + q))
    return v
if __name__ == "__main__":
    for f in sys.argv[1:]: v = flatness(f); x = sorted(v.values()); print(Path(f).name, len(x), "matrices, mean %.3f, median %.3f, range %.3f to %.3f" % (sum(x) / len(x), x[len(x) // 2], x[0], x[-1]), flush=True)
