#!/bin/bash
# The whole experiment after baseline.py. About 2 hours on an RTX 4090.
cd /work/code_sft; L=/work/logs; mkdir -p $L; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T="arith snip words code_ar code_noar code code_shuf arith_shuf"
python cores.py code arith code_noar code_ar code_shuf words snip arith_shuf > $L/cores.log 2>&1
python geometry.py $T > $L/geometry.log 2>&1
python transfer.py $T > $L/transfer.log 2>&1
python ig.py > $L/ig.log 2>&1
python neurons.py > $L/neurons.log 2>&1
python cores.py code:200 > $L/cores200.log 2>&1
python mixes.py 44 > $L/mixes.log 2>&1
python predictor.py > $L/predictor.log 2>&1
python extra.py > $L/extra.log 2>&1
echo ALL DONE > $L/done.log
