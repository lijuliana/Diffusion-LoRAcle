#!/bin/bash
# bd_ft_kp.sh <name> <step...>: bd_ft.sh, with the kernel probe on the CPUs beside it once the set-up is done. Exits when both have ended.
Q=/work/dec4/bd100; W=$1; mkdir -p $Q/logs
(
  source /work/dec4/env.sh
  until grep -aq "SETUP DONE" $Q/logs/$W.log 2>/dev/null; do sleep 10; done
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 15 $RP $Q/bd_kprobe.py >> $Q/logs/${W}_kprobe.log 2>&1
  echo "KPROBE rc=$?" >> $Q/logs/${W}_kprobe.log
) &
P=$!
bash $Q/bd_ft.sh "$@"; r=$?
[ $r -eq 0 ] && wait $P
exit $r
