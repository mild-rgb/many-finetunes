#!/bin/bash
# Three pilots, back to back. Each ~17 min on an L4.
cd /content
python train2.py /content/pB --mode full --lr 3e-5 --steps 1600 --eval_every 400 > /content/pB_stdout.txt 2>&1
python train2.py /content/pA --mode lora --init_adapter /content/run1/best_adapter --lr 1e-4 --steps 1600 --eval_every 400 > /content/pA_stdout.txt 2>&1
python train2.py /content/pC --mode lora --r 64 --lr 3e-4 --steps 1600 --eval_every 400 > /content/pC_stdout.txt 2>&1
echo PILOTS DONE > /content/pilots_done.txt
