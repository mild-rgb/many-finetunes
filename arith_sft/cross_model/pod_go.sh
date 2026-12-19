#!/bin/sh
# Driver for one RunPod pod: sh pod_go.sh OUTNAME:MODEL_KEY ...   (run from /workspace/cs, pod created with env HF_TOKEN)
# Installs, fetches the bundle (comparator_scan.py + val.jsonl) from the HF repo, runs the models one after another in bfloat16
# (CS_DTYPE=fp32 to override) and uploads out/OUTNAME to cross_model/results/OUTNAME after each one. Ends runall.log with FINISHED.
REPO=mild-rgb/qwen2.5-0.5b-arith-lora
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ARITH_DATA=/workspace/cs CS_DTYPE=${CS_DTYPE:-bf16}
pip install -q 'transformers==5.27.1' safetensors huggingface_hub accelerate > setup.log 2>&1
python -c "from huggingface_hub import hf_hub_download as d; print(d('$REPO','scripts/cross_model/cross_model_bundle.tar.gz',local_dir='.',force_download=True))" >> setup.log 2>&1
tar xzf scripts/cross_model/cross_model_bundle.tar.gz
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo 'NOCUDA' >> runall.log; exit 1; }
for a in "$@"; do
  o=${a%%:*}; m=${a##*:}
  python cross_model/comparator_scan.py out/$o $m $CS_STAGES >> run_$o.log 2>&1; echo "EXIT $o $? $(date -u +%H:%M:%S)" >> runall.log
  python -c "from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='$REPO', folder_path='out/$o', path_in_repo='cross_model/results/$o', allow_patterns=['*.json','*.txt'], commit_message='cross_model: results $o'); print('uploaded $o')" >> up.log 2>&1
  rm -rf ~/.cache/huggingface/hub/models--*
done
echo FINISHED >> runall.log
