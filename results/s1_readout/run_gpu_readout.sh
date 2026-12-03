#!/bin/bash
# Free-text decode on the cards. Usage: run_gpu_readout.sh NAME=CKPT ...   (jobs alternate between the two cards)
cd /root/repo/scripts
export HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false READER_MODULE=s1_reader_next OMP_NUM_THREADS=6
unset LD_LIBRARY_PATH
O=/root/readout
q0=(); q1=(); i=0
for j in "$@"; do if [ $((i % 2)) = 0 ]; then q0+=("$j"); else q1+=("$j"); fi; i=$((i + 1)); done
run() {
  gpu=$1; shift
  for j in "$@"; do
    name=${j%%=*}; ck=${j#*=}
    [ -f "$ck" ] || { echo "readout: no checkpoint $ck"; continue; }
    mkdir -p $O/$name
    CUDA_VISIBLE_DEVICES=$gpu /root/venv/bin/python s1_readout.py decode --concepts /root/w/concepts --big /dev/shm/big \
      --grad-v1 /workspace/ditloracle/final_v1 --factors /root/w/factors --factors-ba /root/w/factors_ba \
      --ckpt $ck --out $O/$name --device cuda --batch 8 > $O/$name/decode.log 2>&1 \
      && echo "readout: $name done $(date -u +%H:%M:%S)" || echo "readout: $name FAILED-READOUT $(date -u +%H:%M:%S)"
  done
}
run 0 "${q0[@]}" &
run 1 "${q1[@]}" &
wait
echo "READOUT PASS DONE $(date -u +%H:%M:%S)"
