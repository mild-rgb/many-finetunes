"""Copy results from the pod to the Hugging Face repo: all tables, and the cores named on the command line."""
import sys, glob, os
from huggingface_hub import HfApi, CommitOperationAdd as A
r = "mild-rgb/qwen2.5-0.5b-arith-lora"; O = "/work/out"; api = HfApi()
small = [f for f in glob.glob(O + "/**/*", recursive=True) if os.path.isfile(f) and os.path.getsize(f) < 3e7] + glob.glob("/work/*.log")
big = [f"{O}/cells/{c}.safetensors" for c in sys.argv[1:]] + glob.glob(O + "/ladder/*.safetensors")
op = lambda f: A(path_in_repo="climb/" + (("logs/" + os.path.basename(f)) if f.endswith(".log") else os.path.relpath(f, O)), path_or_fileobj=f)
print(api.create_commit(r, [op(f) for f in small], commit_message="climb: tables and logs"), flush=True)
for f in big: print(api.create_commit(r, [op(f)], commit_message="climb: " + os.path.basename(f)).oid, f, flush=True)
print("UP DONE")
