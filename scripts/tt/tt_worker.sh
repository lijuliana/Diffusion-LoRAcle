#!/bin/bash
# tt_worker.sh <name>: runs the jobs in tt/jobs in name order; a job is claimed with mkdir, so several workers can share them.
# A line "#NEEDS <file>" holds a job back until the file exists. Exits after 10 idle minutes.
source /work/dec4/env.sh
T=$D/tt; W=$1; mkdir -p $T/logs $T/claims $T/jobs
echo "ENTRY $W $(hostname) $(date -u +%F_%T)" >> $T/logs/entry.log
exec >> $T/logs/worker_$W.log 2>&1
trap 'echo "EXIT $W rc=$? $(date -u +%F_%T)" >> $T/logs/entry.log' EXIT
( while true; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)" >> $T/logs/gpu_$W.log; sleep 60; done ) &
bash $D/setup.sh || { echo "setup failed"; exit 1; }
idle=0
while [ ! -f $T/STOP ]; do
  got=""
  for f in $(ls $T/jobs/*.sh 2>/dev/null | sort); do
    n=$(basename $f .sh); [ -d $T/claims/$n ] && continue
    ok=1; while read -r _ x; do [ -f "$x" ] || ok=0; done < <(grep '^#NEEDS' $f)
    [ $ok = 1 ] && mkdir $T/claims/$n 2>/dev/null && { got=$n; break; }
  done
  if [ -z "$got" ]; then [ $idle -ge 600 ] && { echo "idle, exiting"; exit 0; }; sleep 20; idle=$((idle+20)); continue; fi
  idle=0; echo "$W" > $T/claims/$got/worker; echo "JOB $got START $W $(date -u +%F_%T)" | tee -a $T/logs/jobs.log
  bash $T/jobs/$got.sh > $T/logs/$got.log 2>&1; rc=$?
  echo "JOB $got END rc=$rc $W $(date -u +%F_%T)" | tee -a $T/logs/jobs.log
  [ $rc = 0 ] && touch $T/claims/$got/done || touch $T/claims/$got/failed
done
echo "stopped or done"
