"""Upload the text results of the predictor run (json / jsonl / txt in OUT) to the HF repo under predictor/.
With 'all' also the per-LoRA label arrays (loss.npy, ok.npy, dose.npy: binary, so they become LFS files)."""
import sys, os
from huggingface_hub import HfApi
OUT = sys.argv[1]; pats = ["*.json", "*.jsonl", "*.txt"] + (["loss.npy", "ok.npy", "dose.npy", "base_*.npy"] if "all" in sys.argv else [])
print(HfApi().upload_folder(repo_id="mild-rgb/qwen2.5-0.5b-arith-lora", folder_path=OUT, path_in_repo="predictor", allow_patterns=pats,
                            ignore_patterns=["gram/*", "cache/*"], commit_message="predictor: results so far"))
