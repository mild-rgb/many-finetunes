#!/bin/bash
# RunPod driver for g_predict.py (predict G at a later step count from the earlier G's; test on G50 and on a trained G200).
# Needs HF_TOKEN. Scripts are read from the HF repo (scripts/gpredict/), results go to gpredict/ and steps200/ there.
#   bash run_gpredict.sh boot N K    setup, then K trainers of 200-step LoRAs (seeds 0..N-1) in the background, then "data"
#   bash run_gpredict.sh data        download the 1,274 adapters, build the G's, score them, fit the predictors, apply the specs
#   bash run_gpredict.sh refit       fit again (after a change to g_predict_fit.py) and apply the new specs
#   bash run_gpredict.sh g200 N [1]  build G200 from seeds 0..N-1 and measure every prediction against it (1: statistics without modes)
#   bash run_gpredict.sh up200       upload the 200-step adapters trained so far
#   bash run_gpredict.sh evalset NAME FILE N   score the G's and the G200 predictions on another question file
#   bash run_gpredict.sh get200      download the 200-step adapters another pod uploaded
# Logs: /content/setup.log, /content/train_i.log, /content/data.log, /content/g200.log
REPO=mild-rgb/qwen2.5-0.5b-arith-lora
export USE_HUB_KERNELS=NO HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export ARITH_DATA=/content/arith_sft ADAPTERS=/content/hfdl GP_CACHE=/content/gp_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GP_BS=500
mkdir -p /content/arith_sft; cd /content/arith_sft
fetch() {
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['scripts/gpredict/*'], local_dir='/content/hfdl')"; cp /content/hfdl/scripts/gpredict/* .
}
case "$1" in
boot)
  exec > /content/setup.log 2>&1
  echo "start $(date -u)"
  python -c "
import time; t=time.time(); s=0
for i in range(3_000_000): s+=i
print('python loop of 3M additions:', round(time.time()-t,2), 's (about 0.15 s on a healthy host)')"
  pip install -q 'transformers>=4.56' peft==0.22.0 safetensors huggingface_hub numpy
  python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['scripts/runpod/make_dataset.py', 'scripts/runpod/baseline_hard_results.json', 'scripts/gpredict/*'], local_dir='/content/hfdl')
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
  cp /content/hfdl/scripts/runpod/make_dataset.py /content/hfdl/scripts/runpod/baseline_hard_results.json /content/hfdl/scripts/gpredict/* .
  python make_dataset.py > /dev/null; wc -l *.jsonl
  echo "expected val  42bc78d8b50cd2b435df509c17fd30bb5fc07518308ea0848bac4a9cec7751f1"; sha256sum val.jsonl train.jsonl
  free -g | head -2; df -h /content | tail -1; nproc
  for i in $(seq 0 $(($3 - 1))); do
    SHARD=$i/$3 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 nohup python train_many.py /content/hfdl/steps200 $2 200 > /content/train_$i.log 2>&1 &
  done
  echo "SETUP DONE, $3 trainers started $(date -u)"
  [ -z "$NODATA" ] && nohup bash run_gpredict.sh data > /dev/null 2>&1 & ;;   # NODATA=1 START=k: a second pod that only trains seeds k..N-1
data)
  exec >> /content/data.log 2>&1
  echo "data start $(date -u)"
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=[f'{d}/lora_*/adapter_*' for d in ('many190', 'steps50_extra', 'steps25', 'steps12', 'steps06', 'steps03')], local_dir='/content/hfdl', max_workers=32)"
  for d in many190 steps50_extra steps25 steps12 steps06 steps03; do echo "$d $(ls /content/hfdl/$d/lora_*/adapter_model.safetensors | wc -l)"; done
  echo "download done $(date -u)"
  export GP_UPLOAD=$REPO:gpredict
  python g_predict.py /content/gp build && rm -rf /content/hfdl/many190 /content/hfdl/steps50_extra /content/hfdl/steps25 /content/hfdl/steps12 /content/hfdl/steps06 /content/hfdl/steps03
  python g_predict.py /content/gp stats base || echo "STATS/BASE FAILED"
  python g_predict_fit.py /content/gp/modestats_3-6-12-25-50.json /content/gp > /content/fit.log 2>&1 || echo "FIT FAILED"
  python g_predict.py /content/gp apply /content/gp/specs.json; echo "DATA DONE exit $? $(date -u)" ;;
refit)
  exec >> /content/data.log 2>&1
  fetch; export GP_UPLOAD=$REPO:gpredict
  python g_predict_fit.py /content/gp/modestats_3-6-12-25-50.json /content/gp > /content/fit.log 2>&1 || echo "FIT FAILED"
  python g_predict.py /content/gp apply /content/gp/specs.json; echo "REFIT DONE exit $? $(date -u)" ;;
g200)
  exec >> /content/g200.log 2>&1
  echo "g200 start N=$2 $(date -u)"; fetch
  python g_predict_fit.py /content/gp/modestats_3-6-12-25-50.json /content/gp > /content/fit.log 2>&1 || echo "FIT FAILED"   # sees no G200
  export GP_UPLOAD=$REPO:gpredict GP_STEPS=3,6,12,25,50,200 GP_N200=$2 GP_FAST=$3
  python g_predict.py /content/gp build stats base apply /content/gp/specs.json save 200; echo "G200 exit $? $(date -u)"
  python g_predict_fit.py /content/gp/modestats_3-6-12-25-50.json /content/gp /content/gp/modestats_3-6-12-25-50-200.json > /content/fit2.log 2>&1 || echo "FIT2 FAILED"
  python g_predict.py /content/gp apply /content/gp/specs.json; echo "G200 oracle exit $? $(date -u)"
  python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id='$REPO', folder_path='/content/gp', path_in_repo='gpredict', allow_patterns=['*.safetensors'], commit_message='g_predict: trained and predicted G200')
print('G FILES UPLOADED')"; echo "G200 DONE $(date -u)" ;;
up200)
  exec >> /content/up200.log 2>&1
  cat /content/hfdl/steps200/val_[01].jsonl > /content/hfdl/steps200/valfrom_${START:-0}.jsonl 2>/dev/null
  python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id='$REPO', folder_path='/content/hfdl/steps200', path_in_repo='steps200', allow_patterns=['lora_*/adapter_*', 'valfrom_*.jsonl'], commit_message='200-step LoRAs (train_many.py, fresh examples after step 50)')
print('ADAPTERS UPLOADED')"; echo "UP200 DONE $(date -u)" ;;
evalset)   # $2 = name, $3 = question file, $4 = N of G200: the measured G's and the G200 predictions on another question set
  exec >> /content/evalset_$2.log 2>&1
  export GP_UPLOAD=$REPO:gpredict/evalset_$2 GP_STEPS=3,6,12,25,50,200 GP_N200=$4 GP_VAL=$3 GP_ONLY="200|,G200|,noise|G200" GP_NEW=${GP_NEW:-10}
  python g_predict.py /content/gp_$2 base apply /content/gp/specs.json; echo "EVALSET $2 DONE exit $? $(date -u)" ;;
get200)
  exec >> /content/get200.log 2>&1
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['steps200/lora_*/adapter_*'], local_dir='/content/hfdl', max_workers=16)"
  echo "steps200 $(ls /content/hfdl/steps200/lora_*/adapter_model.safetensors | wc -l)"; echo "GET200 DONE $(date -u)" ;;
esac
