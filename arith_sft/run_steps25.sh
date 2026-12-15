#!/bin/bash
# RunPod: train N LoRAs at 25 steps (train_many.py, same settings as the 190 apart from the step count), retrain 2 at
# 50 steps as a reproduction check, then g_curve.py on the 25-step set and the 190 50-step LoRAs. Needs HF_TOKEN.
# Scripts are read from the HF repo (scripts/steps25/), results go back to steps25/ there.   Log: /content/run.log
N=${1:-32}
REPO=mild-rgb/qwen2.5-0.5b-arith-lora
mkdir -p /content && cd /content
exec > /content/run.log 2>&1
echo "start $(date -u)"
# USE_HUB_KERNELS=NO: the pod image has the `kernels` package, which makes transformers 5 fetch attention kernels from the hub
# on every model load (a 50-step LoRA took 79 s instead of ~15 s); plain torch is also what the 190 were trained with
export USE_HUB_KERNELS=NO HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
# CPU health check: one pod (US-IL-1) had a CPU about 10x slower than normal and a 50-step LoRA took 192 s there
python -c "
import time; t=time.time(); s=0
for i in range(3_000_000): s+=i
print('python loop of 3M additions:', round(time.time()-t,2), 's (about 0.15 s on a healthy host)')" 
pip install -q 'transformers>=4.56' peft==0.22.0 safetensors huggingface_hub numpy
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1

python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$REPO", allow_patterns=["scripts/runpod/*", "scripts/steps25/*"], local_dir="/content/hfdl")
EOF
mkdir -p /content/arith_sft
cp /content/hfdl/scripts/runpod/make_dataset.py /content/hfdl/scripts/runpod/baseline_hard_results.json /content/arith_sft/
cp /content/hfdl/scripts/steps25/*.py /content/arith_sft/
cd /content/arith_sft && python make_dataset.py > /dev/null && wc -l *.jsonl
echo "expected val  42bc78d8b50cd2b435df509c17fd30bb5fc07518308ea0848bac4a9cec7751f1"
sha256sum val.jsonl train.jsonl

# the 190 50-step adapters, in the background while training runs
nohup python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['many190/lora_*/adapter_*'], local_dir='/content/hfdl', max_workers=16)
print('DOWNLOAD DONE')" > /content/dl.log 2>&1 &
DLPID=$!

python train_many.py /content/repro50 2 50 > /content/repro50.log 2>&1; tail -3 /content/repro50.log
python train_many.py /content/steps25 $N 25 > /content/steps25.log 2>&1; tail -3 /content/steps25.log
echo "training done $(date -u)"
wait $DLPID; tail -1 /content/dl.log; ls -d /content/hfdl/many190/lora_* | wc -l

python g_curve.py /content/steps25 $N /content/hfdl/many190 190 /content/g_curve /content/repro50 > /content/g_curve.log 2>&1
tail -3 /content/g_curve.log
echo "analysis done $(date -u)"

python - <<EOF
import os, shutil
from huggingface_hub import HfApi
api = HfApi()
os.makedirs("/content/up/g_curve", exist_ok=True)
for f in ["log.txt", "val.jsonl", "gram.npz"]: shutil.copy(f"/content/steps25/{f}", f"/content/up/{f}")
for f in os.listdir("/content/g_curve"): shutil.copy(f"/content/g_curve/{f}", f"/content/up/g_curve/{f}")
shutil.copy("/content/repro50/log.txt", "/content/up/repro50_log.txt")
shutil.copy("/content/run.log", "/content/up/run.log")
api.upload_folder(repo_id="$REPO", folder_path="/content/up", path_in_repo="steps25", commit_message="steps25: logs, Gram matrices and window fits")
print("RESULTS UPLOADED", flush=True)
api.upload_folder(repo_id="$REPO", folder_path="/content/steps25", path_in_repo="steps25", allow_patterns=["lora_*/*"],
                  commit_message="steps25: $N LoRAs trained for 25 steps")
print("ADAPTERS UPLOADED", flush=True)
EOF
echo "ALL DONE $(date -u)"
