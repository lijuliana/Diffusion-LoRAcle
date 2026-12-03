#!/bin/bash
# Free-text decode of seed 1 (final step) on the CPU, six shards. The cards are left to training.
cd /root/repo/scripts
export HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= READER_MODULE=s1_reader_next
unset LD_LIBRARY_PATH
O=/root/readout/seed1_final
mkdir -p $O
for k in 0 1 2 3 4 5; do
  /root/venv/bin/python s1_readout.py decode --concepts /root/w/concepts --big /dev/shm/big --grad-v1 /workspace/ditloracle/final_v1 --factors /root/w/factors --factors-ba /root/w/factors_ba --ckpt /root/repo/results/s1_reader_big/seed1/reader.pt --out $O --device cpu --threads 24 --shard $k/6 > $O/shard$k.log 2>&1 &
done
wait
echo "CPU DECODE DONE $(date -u +%H:%M:%S)"
