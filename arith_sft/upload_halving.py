"""RunPod: send the step-halving outputs to the HF repo.   Usage: python upload_halving.py results|adapters
results : halving/steps{50,25,12,06,03}/ (rho.json, logs, per-LoRA val accuracy, gram.npz), halving/eval/ (eval_g.py outputs,
          including the G files) and the driver logs.
adapters: steps25/ (seeds 32 and up are new), steps12/, steps06/, steps03/ as lora_XX/adapter_*.
"""
import os, sys, glob, shutil
from huggingface_hub import HfApi
REPO, ROOT = "mild-rgb/qwen2.5-0.5b-arith-lora", "/content"
api = HfApi(); mode = sys.argv[1]
if mode == "results":
    up = f"{ROOT}/up"; shutil.rmtree(up, ignore_errors=True)
    for s in (50, 25, 12, 6, 3):                 # s50 = the 190 LoRAs plus 10 more at 50 steps (its Gram matrix covers all 200)
        d = f"{up}/steps{s:02d}"; os.makedirs(d)
        for f in glob.glob(f"{ROOT}/s{s:02d}/*.*"): shutil.copy(f, d)
    for f in glob.glob(f"{ROOT}/halving*") + glob.glob(f"{ROOT}/train_s*.log") + glob.glob(f"{ROOT}/eval*.out"): shutil.copy(f, up)
    if os.path.isdir(f"{ROOT}/eval"): shutil.copytree(f"{ROOT}/eval", f"{up}/eval")
    api.upload_folder(repo_id=REPO, folder_path=up, path_in_repo="halving", commit_message="halving: logs, Gram matrices, accuracy of G per step count, G files")
    print("RESULTS UPLOADED", flush=True)
else:
    for s in (12, 6, 3, 25):
        api.upload_folder(repo_id=REPO, folder_path=f"{ROOT}/s{s:02d}", path_in_repo=f"steps{s:02d}", allow_patterns=["lora_*/*"],
                          commit_message=f"steps{s:02d}: LoRAs trained for {s} steps (train_many.py, same settings as the 190)")
        print(f"ADAPTERS UPLOADED steps {s}", flush=True)
    print("ADAPTERS ALL UPLOADED", flush=True)
