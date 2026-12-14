#!/bin/bash
# VM setup: data, peft, the 190 adapters (+ gram.npz, val.jsonl) from HF. Writes /content/setup_status.txt.
cd /content
mkdir -p /content/arith_sft && tar xzf /content/arith_data.tgz -C /content/arith_sft
python -c "import peft" 2>/dev/null || pip install -q peft
if [ "$(ls -d /content/many/lora_* 2>/dev/null | wc -l)" != "190" ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('mild-rgb/qwen2.5-0.5b-arith-lora', allow_patterns=['many190/*'], local_dir='/content/hfdl')"
  mkdir -p /content/many && mv /content/hfdl/many190/* /content/many/
fi
echo "SETUP DONE: $(ls -d /content/many/lora_* | wc -l) adapters, gram $(ls /content/many/gram.npz 2>/dev/null), val $(ls /content/many/val.jsonl 2>/dev/null)" >> /content/setup_status.txt
