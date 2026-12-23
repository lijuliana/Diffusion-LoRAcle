#!/bin/bash
# bd_pilot.sh <name> <slot> [last]: one pilot LoRA on one A100. With "last": waits for all three, then the statistics, then, only if all three pass, the oracles' answers.
P=/work/dec4/bd100; W=$1; S=$2
sed -e 's/sentencepiece protobuf ||/sentencepiece protobuf azure-storage-blob ||/' -e "s#bd_work.py \$2#bd_pilot.py $S#" $P/bd_worker.sh > /tmp/w.sh; grep -c "bd_pilot.py $S" /tmp/w.sh
bash /tmp/w.sh $W pilot_$S; r=$?
[ "$3" = last ] || exit $r
source /work/dec4/env.sh; cd $L; exec >> $P/logs/worker_$W.log 2>&1
for i in $(seq 120); do [ $(ls $P/pilot/res/*.done 2>/dev/null | wc -l) -ge 3 ] && break; sleep 15; done
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
$RP $P/bd_pilot_stats.py || { echo "STATS FAILED"; exit 1; }
if [ -f $P/pilot/PASSED ]; then $RP $P/bd_ft.py pilot || { echo "READ FAILED"; exit 1; }; else echo "not all accepted: no oracle read"; fi
echo "PILOT DONE $(date -u +%F_%T)"
