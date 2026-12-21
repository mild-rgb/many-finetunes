#!/bin/bash
# Pod setup: packages, scripts (HF repo scripts/climb), question files, base model, earlier G's. Needs HF_TOKEN.
mkdir -p /work/climb /work/out && cd /work
pip install -q transformers safetensors huggingface_hub hf_transfer scipy
cat > get.py <<'P'
import sys, shutil
from huggingface_hub import hf_hub_download as d
for f in sys.argv[1:]: shutil.copy(d("mild-rgb/qwen2.5-0.5b-arith-lora", "scripts/climb/" + f, force_download=True), "/work/" + (f if f.endswith(("make_dataset.py", ".json", ".jsonl")) else "climb/" + f))
P
python get.py lib.py smoke.py ladder.py cells.py law.py knobs.py neurons.py desk.py make_dataset.py baseline_hard_results.json hard.jsonl
python make_dataset.py | tail -3; wc -l *.jsonl
python -c "
from huggingface_hub import hf_hub_download as d
d('Qwen/Qwen2.5-0.5B-Instruct','model.safetensors')
for s in ('50','25','12','06','03'): d('mild-rgb/qwen2.5-0.5b-arith-lora', f'halving/eval/G_steps{s}.safetensors')"
echo BOOT DONE
