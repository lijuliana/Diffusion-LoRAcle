#!/bin/bash
# bd_cpu.sh <name> <script.py ...>: set-up without the text encoder, then each script in turn on the CPUs, then exits. A failed script does not stop the next.
source /work/dec4/env.sh
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
Q=$D/bd100; W=$1; shift; mkdir -p $Q/logs; echo "ENTRY $W $* $(hostname) $(date -u +%F_%T)" >> $Q/logs/entry.log
exec >> $Q/logs/$W.log 2>&1
trap 'echo "EXIT $W rc=$? $(date -u +%F_%T)" >> $Q/logs/entry.log' EXIT
t0=$(date +%s); mkdir -p $L; cd $L
python -m venv $L/boot && $L/boot/bin/pip install -q uv && uv venv -q --clear --python 3.12 $L/venv || { echo "SETUP FAILED venv"; exit 1; }
uv pip install -q --python $RP torch diffusers==0.43.0 transformers==5.15.1 accelerate safetensors pillow numpy hf_transfer peft scikit-learn sentence-transformers sentencepiece protobuf azure-storage-blob || { echo "SETUP FAILED packages"; exit 1; }
echo "SETUP DONE in $(( $(date +%s) - t0 )) s"; r=0
for s in "$@"; do echo "STEP $s $(date -u +%F_%T)"; $RP $Q/$s || { echo "STEP $s FAILED"; r=1; }; done
echo "ended rc=$r after $(( $(date +%s) - t0 )) s"; exit $r
