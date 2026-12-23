#!/bin/bash
# bd_diag.sh <name>: one A100 job: mint the diagnosis adapters, read every cell; the linear probe runs beside it on the CPUs. Stops itself after 10,200 s (cap 3 A100-hours with set-up).
source /work/dec4/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
Q=$D/bd100; W=$1; mkdir -p $Q/logs $Q/diag; echo "ENTRY $W $(hostname) $(date -u +%F_%T)" >> $Q/logs/entry.log
exec >> $Q/logs/$W.log 2>&1
trap 'echo "EXIT $W rc=$? $(date -u +%F_%T)" >> $Q/logs/entry.log' EXIT
( while true; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) $(free -g | awk '/Mem/{print $3}')GiB" >> $Q/logs/gpu_$W.log; sleep 60; done ) &
t0=$(date +%s); mkdir -p $L; cd $L
python -m venv $L/boot && $L/boot/bin/pip install -q uv && uv venv -q --clear --python 3.12 $L/venv || { echo "SETUP FAILED venv"; exit 1; }
uv pip install -q --python $RP torch diffusers==0.43.0 transformers==5.15.1 accelerate safetensors pillow numpy hf_transfer peft scikit-learn sentence-transformers sentencepiece protobuf azure-storage-blob || { echo "SETUP FAILED packages"; exit 1; }
cat > get.py <<'P'
from huggingface_hub import snapshot_download as s
s("black-forest-labs/FLUX.2-klein-base-4B", allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"]); s("black-forest-labs/FLUX.2-klein-4B", allow_patterns=["model_index.json", "scheduler/*", "transformer/*"]); s("sentence-transformers/all-mpnet-base-v2", allow_patterns=["*.json", "*.txt", "model.safetensors"])
P
$RP get.py || { sleep 60; $RP get.py; } || { echo "SETUP FAILED models"; exit 1; }
echo "SETUP DONE in $(( $(date +%s) - t0 )) s"
( CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 15 $RP $Q/bd_probe.py >> $Q/logs/${W}_probe.log 2>&1; echo "PROBE rc=$? $(date -u +%F_%T)" >> $Q/logs/${W}_probe.log ) & PB=$!
left() { echo $(( 10200 - $(date +%s) + t0 )); }
( cd $D/tg && timeout $(left) $RP $D/tg/tg5.py grads --cands $Q/diag_cands.json --lora-list $D/rv/dev21.tsv --batch 2 --out $Q/diag/mint ) || { echo "STEP mint FAILED"; exit 1; }
echo "MINT DONE after $(( $(date +%s) - t0 )) s"
timeout $(left) $RP $Q/bd_ft.py diag || { echo "STEP diag FAILED"; exit 1; }
echo "READS DONE after $(( $(date +%s) - t0 )) s"
while kill -0 $PB 2>/dev/null; do [ $(left) -le 0 ] && { echo "time cap, the probe is stopped"; pkill -f bd_probe.py; break; }; sleep 10; done
echo "ended after $(( $(date +%s) - t0 )) s"
