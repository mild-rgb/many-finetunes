#!/bin/bash
# A/B pilot from long1's best (val 0.8955). Same seed and data; B adds the hidden-scratchpad aux heads.
cd /content
COMMON="--mode lora --init_adapter /content/long1_best --lr 2e-4 --steps 1200 --eval_every 400 --ema 0.999 --warmup 50 \
 --zero 0.5 --zero_until 0.6 --sampling learnable --sched cos --dev_hard 300 --seed 7"
python train4.py /content/abA $COMMON > /content/abA_stdout.txt 2>&1
python train4.py /content/abB $COMMON --aux_w 0.5 --aux_layer 12 > /content/abB_stdout.txt 2>&1
echo AB DONE > /content/ab_done.txt
