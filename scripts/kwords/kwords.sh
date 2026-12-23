#!/bin/bash
# kwords.sh <job name> big|combined: set-up, a smoke run on a few chunks, and only if that ends well, the full run.
source /work/dec4/env.sh
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$D/kwords; W=$1; M=$2; mkdir -p $Q/logs; echo "ENTRY $W $M $(hostname) $(date -u +%F_%T)" >> $Q/logs/entry.log
exec >> $Q/logs/$W.log 2>&1
trap 'echo "EXIT $W rc=$? $(date -u +%F_%T)" >> $Q/logs/entry.log' EXIT
t0=$(date +%s); mkdir -p $L; cd $L; df -h $L | tail -n 1
python -m venv $L/boot && $L/boot/bin/pip install -q uv && uv venv -q --clear --python 3.12 $L/venv || { echo "SETUP FAILED venv"; exit 1; }
uv pip install -q --python $RP torch diffusers==0.43.0 transformers==5.15.1 accelerate safetensors pillow numpy hf_transfer peft scikit-learn sentence-transformers sentencepiece protobuf azure-storage-blob || { echo "SETUP FAILED packages"; exit 1; }
echo "SETUP DONE in $(( $(date +%s) - t0 )) s"
$RP $Q/kwords.py $M smoke smoke && { echo "SMOKE OK"; $RP $Q/kwords.py $M full; }; r=$?
echo "ended rc=$r after $(( $(date +%s) - t0 )) s"; exit $r
