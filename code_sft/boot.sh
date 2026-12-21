#!/bin/bash
# Pod setup. Needs HF_TOKEN. Code comes from the HF repo (scripts/code_sft.tgz), the benchmark is rebuilt on the pod.
mkdir -p /work/out && cd /work && pip install -q transformers safetensors huggingface_hub scipy scikit-learn 2>&1 | tail -1
cat > /work/get.sh <<'P'
cd /work && python -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('mild-rgb/qwen2.5-0.5b-arith-lora','scripts/code_sft.tgz',force_download=True),'/work/c.tgz')" && tar xzf c.tgz && echo GOT
P
bash get.sh; cd arith_sft && python make_dataset.py | tail -1; cd ../code_sft && PYTHONHASHSEED=0 python make_bench.py /work/bench; md5sum /work/bench/code_test.jsonl
python -c "
from huggingface_hub import hf_hub_download as d
d('Qwen/Qwen2.5-0.5B-Instruct','model.safetensors')"
echo BOOT DONE
