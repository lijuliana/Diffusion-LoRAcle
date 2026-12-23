#!/bin/bash
# bd_ft.sh <name> <step> ...: one A100 job that runs bd_ft.py with each step in turn (a step may be "tune:arm,arm"), then exits
source /work/dec4/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
Q=$D/bd100; W=$1; shift; mkdir -p $Q/logs; echo "ENTRY $W $* $(hostname) $(date -u +%F_%T)" >> $Q/logs/entry.log
exec >> $Q/logs/$W.log 2>&1
trap 'echo "EXIT $W rc=$? $(date -u +%F_%T)" >> $Q/logs/entry.log' EXIT
( while true; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)" >> $Q/logs/gpu_$W.log; sleep 60; done ) &
t0=$(date +%s); mkdir -p $L; cd $L
python -m venv $L/boot && $L/boot/bin/pip install -q uv && uv venv -q --clear --python 3.12 $L/venv || { echo "SETUP FAILED venv"; exit 1; }
uv pip install -q --python $RP torch diffusers==0.43.0 transformers==5.15.1 accelerate safetensors pillow numpy hf_transfer peft scikit-learn sentence-transformers sentencepiece protobuf azure-storage-blob || { echo "SETUP FAILED packages"; exit 1; }
echo 'from huggingface_hub import snapshot_download as s; s("black-forest-labs/FLUX.2-klein-base-4B", allow_patterns=["model_index.json", "text_encoder/*", "tokenizer/*"])' > get.py
$RP get.py || { sleep 60; $RP get.py; } || { echo "SETUP FAILED models"; exit 1; }
echo "SETUP DONE in $(( $(date +%s) - t0 )) s"; r=0
for s in "$@"; do echo "STEP $s $(date -u +%F_%T)"; if [[ $s == *:* ]]; then $RP $Q/bd_ft.py ${s%%:*} ${s#*:}; else $RP $Q/bd_ft.py $s; fi || { echo "STEP $s FAILED"; r=1; }; done
echo "ended rc=$r after $(( $(date +%s) - t0 )) s"; exit $r
