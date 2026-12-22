"""Send the wired checkpoint, logs and answers to the private Hugging Face repo."""
import glob
from huggingface_hub import CommitOperationAdd as A, HfApi
R = "mild-rgb/qwen2.5-0.5b-arith-lora"; f = [A("wires/wide_hf/" + p.split("/")[-1], p) for p in glob.glob("/work/out/wide_hf/*")] + [A("wires/logs/" + p.split("/")[-1], p) for p in glob.glob("/work/*.log") + glob.glob("/work/out/*.jsonl")]
print(HfApi().create_commit(repo_id=R, operations=f, commit_message="wires: arithmetic wired by hand, checkpoint and logs").commit_url)
