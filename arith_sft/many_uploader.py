"""Runs on the Colab VM next to train_many.py and copies its adapters to the private HF repo as they finish.

train_many.py itself is left unchanged, so the retrained LoRAs match the originals (same seeds, same code).

- Every 5 min: one commit with every finished LoRA not yet on HF. A LoRA counts as finished once its line is in
  OUT/val.jsonl (train_many.py writes that line after save_pretrained returns). Batching keeps the commit count
  low (HF limits commits per hour); about 20 commits for 190 LoRAs.
- When the log says "ALL DONE" (or train_many.py is gone): upload the rest plus gram.npz, val.jsonl, log.txt and the
  scripts, write OUT/upload_done.txt, exit.
- Restartable: it asks HF which LoRAs are already there.
Usage: nohup python many_uploader.py /content/many 190 > /content/many_uploader.out 2>&1 &
Log: OUT/uploader_log.txt
"""
import os, sys, json, time, subprocess, traceback
from huggingface_hub import HfApi, CommitOperationAdd

OUT, N = sys.argv[1], int(sys.argv[2])
REPO, PREFIX = "mild-rgb/qwen2.5-0.5b-arith-lora", "many190"
api = HfApi()
logf = open(f"{OUT}/uploader_log.txt", "a")
def log(m):
    logf.write(time.strftime("%H:%M:%S ") + m + "\n"); logf.flush()

def on_hf():
    fs = api.list_repo_files(REPO)
    return {int(f.split("/")[1][5:]) for f in fs
            if f.startswith(f"{PREFIX}/lora_") and f.endswith("adapter_model.safetensors")}

def finished():
    try:
        return {json.loads(l)["lora"] for l in open(f"{OUT}/val.jsonl") if l.strip()}
    except FileNotFoundError:
        return set()

def commit(ops, msg):
    for k in range(6):
        try:
            api.create_commit(repo_id=REPO, operations=ops, commit_message=msg); return True
        except Exception as e:
            log(f"commit failed ({k}): {e!r}"[:400]); time.sleep(60 * (k + 1))
    return False

def push_loras(todo):
    ops = []
    for k in sorted(todo):
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            ops.append(CommitOperationAdd(f"{PREFIX}/lora_{k:02d}/{f}", f"{OUT}/lora_{k:02d}/{f}"))
    ok = commit(ops, f"{PREFIX}: LoRAs {min(todo)}-{max(todo)} ({len(todo)})")
    log(f"pushed {sorted(todo)} ok={ok}")
    return ok

def running():
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any("train_many.py" in l for l in ps.splitlines())

log("uploader started")
done_hf = on_hf(); log(f"already on HF: {len(done_hf)}")
while True:
    try:
        todo = finished() - done_hf
        if todo and push_loras(todo):
            done_hf |= todo
        logtxt = open(f"{OUT}/log.txt").read() if os.path.exists(f"{OUT}/log.txt") else ""
        ended = "ALL DONE" in logtxt or not running()
        if ended:
            time.sleep(30)
            todo = finished() - done_hf
            if todo and push_loras(todo):
                done_hf |= todo
            ops = [CommitOperationAdd(f"{PREFIX}/{f}", f"{OUT}/{f}")
                   for f in ("gram.npz", "val.jsonl", "log.txt") if os.path.exists(f"{OUT}/{f}")]
            ops += [CommitOperationAdd(f"scripts/{os.path.basename(f)}", f)
                    for f in ("/content/train_many.py", "/content/many_uploader.py") if os.path.exists(f)]
            commit(ops, f"{PREFIX}: gram, val, log, scripts")
            status = "finished" if "ALL DONE" in logtxt else "train_many.py stopped before ALL DONE"
            missing = sorted(set(range(N)) - on_hf())
            open(f"{OUT}/upload_done.txt", "w").write(f"{status}; missing on HF: {missing}\n")
            log(f"{status}; missing on HF: {missing}; exiting"); break
    except Exception:
        log("loop error: " + traceback.format_exc()[-500:])
    time.sleep(300)
