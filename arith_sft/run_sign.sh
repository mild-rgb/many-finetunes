#!/bin/bash
# RunPod driver for sign_circuit.py. Needs HF_TOKEN. Scripts are read from the HF repo (scripts/sign/), results go to sign_circuit/ there.
#   bash run_sign.sh setup            install, model, the G files (3, 6, 12, 50 steps), val.jsonl
#   bash run_sign.sh smoke STAGE...   small sizes, into /content/sc_smoke
#   bash run_sign.sh run STAGE...     the real run, into /content/sc (json results uploaded after every stage)
#   SC_SCRIPT=sub_circuit.py SC_PATH=sub_circuit bash run_sign.sh run beh where feat probe train    the digits of the result (sub_circuit.py)
# Logs: /content/setup.log, /content/smoke.log, /content/run_<first stage>.log
REPO=mild-rgb/qwen2.5-0.5b-arith-lora
export USE_HUB_KERNELS=NO HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export ARITH_DATA=/content/arith_sft GDIR=/content/hfdl/halving/eval PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /content/arith_sft; cd /content/arith_sft
pull() { python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['scripts/sign/*'], local_dir='/content/hfdl')"; cp /content/hfdl/scripts/sign/* .; }
case "$1" in
setup)
  exec > /content/setup.log 2>&1
  echo "start $(date -u)"
  python -c "
import time; t=time.time(); s=0
for i in range(3_000_000): s+=i
print('python loop of 3M additions:', round(time.time()-t,2), 's (about 0.15 s on a healthy host)')"
  pip install -q 'transformers>=4.56' safetensors huggingface_hub numpy
  python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['scripts/sign/*', 'halving/eval/G_scales.json'] + [f'halving/eval/G_steps{s:02d}.safetensors' for s in (3, 6, 12, 50)], local_dir='/content/hfdl')
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
  cp /content/hfdl/scripts/sign/* .; ls -la . /content/hfdl/halving/eval
  echo "SETUP DONE $(date -u)" ;;
smoke)
  exec > /content/smoke.log 2>&1
  pull; rm -rf /content/sc_smoke; shift
  SMOKE=1 python ${SC_SCRIPT:-sign_circuit.py} /content/sc_smoke ${@:-beh probe patch weights}; echo "SMOKE EXIT $? $(date -u)" ;;
run)
  shift; exec >> /content/run_$1$SC_TAG.log 2>&1
  pull
  SC_UPLOAD=$REPO:${SC_PATH:-sign_circuit} python ${SC_SCRIPT:-sign_circuit.py} /content/sc_$1$SC_TAG "$@"; echo "RUN EXIT $? $(date -u)" ;;
esac
