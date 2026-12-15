#!/bin/bash
# RunPod driver for g_diff.py. Needs HF_TOKEN. Scripts are read from the HF repo (scripts/gdiff/), results go to gdiff/ there.
#   bash run_gdiff.sh setup            install, dataset, download every adapter (about 44 GB), build the half-means
#   bash run_gdiff.sh smoke            3 evaluations per stage on 200 questions, into /content/gd_smoke
#   bash run_gdiff.sh run STAGE...     the real run, into /content/gd (results uploaded after every stage)
# Logs: /content/setup.log, /content/smoke.log, /content/run.log
REPO=mild-rgb/qwen2.5-0.5b-arith-lora
export USE_HUB_KERNELS=NO HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export ARITH_DATA=/content/arith_sft ADAPTERS=/content/hfdl GD_CACHE=/content/gd_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /content/arith_sft; cd /content/arith_sft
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
snapshot_download('$REPO', allow_patterns=['scripts/runpod/make_dataset.py', 'scripts/runpod/baseline_hard_results.json', 'scripts/gdiff/*'], local_dir='/content/hfdl')
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
  cp /content/hfdl/scripts/runpod/make_dataset.py /content/hfdl/scripts/runpod/baseline_hard_results.json /content/hfdl/scripts/gdiff/* .
  python make_dataset.py > /dev/null; wc -l *.jsonl
  echo "expected val  42bc78d8b50cd2b435df509c17fd30bb5fc07518308ea0848bac4a9cec7751f1"; sha256sum val.jsonl
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=[f'{d}/lora_*/adapter_*' for d in ('many190', 'steps50_extra', 'steps25', 'steps12', 'steps06', 'steps03')], local_dir='/content/hfdl', max_workers=32)"
  for d in many190 steps50_extra steps25 steps12 steps06 steps03; do echo "$d $(ls /content/hfdl/$d/lora_*/adapter_model.safetensors | wc -l)"; done
  echo "download done $(date -u)"
  python g_diff.py /content/gd build && rm -rf /content/hfdl/many190 /content/hfdl/steps*
  ls -la /content/gd_cache; echo "SETUP DONE $(date -u)" ;;
smoke)
  exec > /content/smoke.log 2>&1
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['scripts/gdiff/*'], local_dir='/content/hfdl')"; cp /content/hfdl/scripts/gdiff/* .
  rm -rf /content/gd_smoke; shift
  SMOKE=1 python g_diff.py /content/gd_smoke ${@:-base path size swap spectrum lowrank ig isolate}; echo "SMOKE EXIT $? $(date -u)" ;;
run)
  exec >> /content/run.log 2>&1
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['scripts/gdiff/*'], local_dir='/content/hfdl')"; cp /content/hfdl/scripts/gdiff/* .
  shift
  GD_UPLOAD=$REPO:gdiff python g_diff.py /content/gd "$@"; echo "RUN EXIT $? $(date -u)" ;;
esac
