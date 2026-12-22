"""Copy results from the pod to the Hugging Face repo: all tables and logs, and with "cores" the mean of the two sets of every task (fp16 / RMS, see save_D)."""
import glob, os, sys
from huggingface_hub import HfApi, CommitOperationAdd as A
R = "mild-rgb/qwen2.5-0.5b-arith-lora"; O = "/work/out/code"; api = HfApi()
if "cores" in sys.argv:
    import torch, lib; lib.dev = "cpu"; M = f"{O}/means"; os.makedirs(M, exist_ok=True)
    for f in sorted(glob.glob(O + "/cores/*#1.safetensors")):
        a = os.path.basename(f).split("#")[0]; x, y = (lib.load_D(f"{O}/cores/{a}#{q}.safetensors") for q in (0, 1)); lib.save_D({n: (x[n] + y[n]) / 2 for n in x}, f"{M}/{a}.safetensors")
        print(api.create_commit(R, [A(f"code_sft/cores/{a}.safetensors{e}", f"{M}/{a}.safetensors{e}") for e in ("", ".json")], commit_message=f"code_sft core: {a}").oid, a, flush=True); os.remove(f"{M}/{a}.safetensors")
small = [f for f in glob.glob(O + "/*") if os.path.isfile(f) and os.path.getsize(f) < 3e7] + [O + "/mixes/gram.npy"]; logs = glob.glob("/work/logs/*.log") + ["/work/baseline.log", "/work/pilot.log"]
print(api.create_commit(R, [A("code_sft/out/" + os.path.basename(f), f) for f in small if os.path.exists(f)] + [A("code_sft/logs/" + os.path.basename(f), f) for f in logs if os.path.exists(f)], commit_message="code_sft: tables and logs").oid); print("UP DONE")
