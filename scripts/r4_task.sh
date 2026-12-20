#!/bin/bash
# Result 4 task: r4_task.sh <step> <K> <N>
#   step convert          fetch and factor shard K of N
#   step <reader tag>     6 answers per LoRA of shard K for one reader (s1, q14, shuf, s0)
source /work/dec4/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_ENABLE_HF_TRANSFER=1
R4=$D/r4; step=$1; K=$2; N=$3
cd $R4
echo "R4 TASK $step $K/$N start $(date -u +%F_%T) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
COMMON="--list $R4/r4_list.json --labels $R4/r4_labels.json --shard $K/$N --out $R4/answers"
case $step in
  convert) $RP $R4/r4_convert.py --list $R4/r4_list.json --shard $K/$N --out $R4 ;;
  s1)   $RP $R4/r4_answers.py --base klein --reader /work/dec4/ov/init/seed1.pt --tag big_s1 --sides all $COMMON ;;
  s0)   $RP $R4/r4_answers.py --base klein --reader /work/dec4/ov/init/seed0.pt --tag big_s0 --sides all $COMMON ;;
  q14)  $RP $R4/r4_answers.py --base Qwen/Qwen3-14B --reader /work/dec4/mn/out/mnq14s0/reader.pt --tag mnq14s0 --sides write $COMMON ;;
  shuf) $RP $R4/r4_answers.py --base klein --reader /work/dec4/mn/out/mnshuf0/reader.pt --tag mnshuf0 --sides write $COMMON ;;
  *) echo "unknown step $step"; false ;;
esac
rc=$?
echo "R4 TASK $step $K/$N end rc=$rc $(date -u +%F_%T)"
exit $rc
