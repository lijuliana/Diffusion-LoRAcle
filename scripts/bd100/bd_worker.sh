#!/bin/bash
# bd_worker.sh <name> <screen|train>: one A100 job of the 100-LoRA run. Exits when no slot is left, after 40 idle minutes, or on bd100/STOP.
source /work/dec4/env.sh
export BDW=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
Q=$D/bd100; mkdir -p $Q/logs; echo "ENTRY $1 $2 $(hostname) $(date -u +%F_%T)" >> $Q/logs/entry.log
exec >> $Q/logs/worker_$1.log 2>&1
trap 'echo "EXIT $BDW rc=$? $(date -u +%F_%T)" >> $Q/logs/entry.log' EXIT
( while true; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)" >> $Q/logs/gpu_$1.log; sleep 60; done ) &
t0=$(date +%s); cd $L 2>/dev/null || { mkdir -p $L; cd $L; }
# the render environment of setup.sh, same versions, without the image trainer
python -m venv $L/boot && $L/boot/bin/pip install -q uv && uv venv -q --clear --python 3.12 $L/venv || { echo "SETUP FAILED venv"; exit 1; }
uv pip install -q --python $RP torch diffusers==0.43.0 transformers==5.15.1 accelerate safetensors pillow numpy hf_transfer peft scikit-learn sentence-transformers sentencepiece protobuf || { echo "SETUP FAILED packages"; exit 1; }
cat > $L/get.py <<'P'
from huggingface_hub import snapshot_download as s
s("black-forest-labs/FLUX.2-klein-base-4B", allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"]); s("openai/clip-vit-large-patch14", allow_patterns=["*.json", "*.txt", "model.safetensors"])
P
$RP $L/get.py || { sleep 60; $RP $L/get.py; } || { echo "hub fetch failed, using the copy on the share"; mkdir -p $HF_HOME/hub; tar -C $HF_HOME/hub -xf $D/hfcache/hf_setup.tar; } || { echo "SETUP FAILED models"; exit 1; }
echo "SETUP DONE in $(( $(date +%s) - t0 )) s"
$RP $Q/bd_work.py $2; rc=$?; echo "worker rc=$rc after $(( $(date +%s) - t0 )) s"; exit $rc
