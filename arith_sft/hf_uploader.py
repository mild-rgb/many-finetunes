"""Runs on the Colab VM next to the long3 training run, with no supervision.

- Every 2 min: if /content/long3/best/ changed, upload it (plus log + curve) to the private HF repo.
- Every 30 min: upload log + curve anyway.
- When long3 prints "ALL DONE" (or crashes / dies): upload everything (best, final, final_val, logs, curves, earlier
  checkpoints, scripts), write a README with the results, then write /content/upload_done.txt and exit.
Token: read from the HF cache (huggingface_hub.login was run in the kernel). Log: /content/hf_uploader.log
"""
import os, time, json, glob, subprocess, traceback
from huggingface_hub import HfApi

REPO = "mild-rgb/qwen2.5-0.5b-arith-lora"
RUN = "/content/long3"
STDOUT = "/content/long3_stdout.txt"
api = HfApi()
logf = open("/content/hf_uploader.log", "a")
def log(m):
    logf.write(time.strftime("%H:%M:%S ") + m + "\n"); logf.flush()

def up_file(local, remote, msg):
    for k in range(5):
        try:
            api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=REPO, commit_message=msg); return True
        except Exception as e:
            log(f"upload_file {remote} failed ({k}): {e!r}"); time.sleep(30 * (k + 1))
    return False

def up_folder(local, remote, msg):
    for k in range(5):
        try:
            api.upload_folder(folder_path=local, path_in_repo=remote, repo_id=REPO, commit_message=msg,
                              ignore_patterns=["README.md"]); return True
        except Exception as e:
            log(f"upload_folder {remote} failed ({k}): {e!r}"); time.sleep(30 * (k + 1))
    return False

def logs(msg):
    for f in ("log.txt", "curve.jsonl", "args.json"):
        if os.path.exists(f"{RUN}/{f}"): up_file(f"{RUN}/{f}", f"long3/{f}", msg)

def running():
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any("train4_floor.py /content/long3" in l and "nohup" not in l for l in ps.splitlines())

def last_step():
    try:
        steps = [l for l in open(f"{RUN}/log.txt") if l.startswith("step")]
        return steps[-1].strip() if steps else ""
    except Exception:
        return ""

def readme(status):
    lines = ["---", "base_model: Qwen/Qwen2.5-0.5B-Instruct", "library_name: peft", "tags: [lora, arithmetic]", "---", "",
             "# Arithmetic LoRA for Qwen2.5-0.5B-Instruct", "",
             f"Status: **{status}** (uploaded automatically from Colab, {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}).", "",
             "LoRA r16 (alpha 32, all linear layers). Answers arithmetic directly, no working: prompt",
             "`<|im_start|>user\\n{q}<|im_end|>\\n<|im_start|>assistant\\nThe answer is ` (no system prompt), greedy, 10 tokens,",
             "first integer = answer. Val = 2000 questions over 67 cells (+,- 1-5 digits; * 1-3 digits; / exact, quotient 1-4 d, divisor 1-2 d).", "",
             "## Folders", "- `long3/best`: best val checkpoint of the last run (EMA weights). **Use this one.**",
             "- `long3/final`: end of run. `long3/final_val.json`: per-question val results. `long3/curve.jsonl`: eval curve.",
             "- `long1_best` (val 0.8955), `abA_best` (val 0.9025): earlier checkpoints. `scripts/`: training code.", ""]
    try:
        best = max(json.loads(l)["val"] for l in open(f"{RUN}/curve.jsonl"))
        lines += [f"Best val in long3: **{best:.4f}**", ""]
    except Exception:
        pass
    try:
        fv = json.load(open(f"{RUN}/final_val.json"))
        cells = sorted(fv["val_cells"].items(), key=lambda kv: kv[1])[:10]
        lines += [f"Final val (EMA): {fv['val']:.4f}", "", "Worst cells:", ""] + [f"- {k}: {v:.2f}" for k, v in cells] + [""]
    except Exception:
        pass
    lines += ["Last log line:", "", "```", last_step(), "```", ""]
    open("/content/README_hf.md", "w").write("\n".join(lines))
    up_file("/content/README_hf.md", "README.md", f"README: {status}")

log("uploader started")
seen_mtime = 0; last_logs = 0
while True:
    try:
        bf = f"{RUN}/best/adapter_model.safetensors"
        if os.path.exists(bf) and os.path.getmtime(bf) != seen_mtime and time.time() - os.path.getmtime(bf) > 30:
            seen_mtime = os.path.getmtime(bf)
            ok = up_folder(f"{RUN}/best", "long3/best", f"long3 best: {last_step()[:60]}")
            logs("logs"); last_logs = time.time(); log(f"best uploaded ok={ok}")
        if time.time() - last_logs > 1800:
            logs("logs (periodic)"); last_logs = time.time(); readme("training in progress")
        out = open(STDOUT).read() if os.path.exists(STDOUT) else ""
        done = "ALL DONE" in out
        dead = not running()
        if done or dead:
            time.sleep(60)                        # let the final saves finish
            status = "finished" if done else ("crashed: see long3/stdout.txt" if "Traceback" in out else "stopped (process gone)")
            log(f"run ended: {status}")
            for sub in ("best", "final"):
                if os.path.isdir(f"{RUN}/{sub}"): up_folder(f"{RUN}/{sub}", f"long3/{sub}", f"long3 {sub} ({status})")
            for f in ("log.txt", "curve.jsonl", "args.json", "final_val.json"):
                if os.path.exists(f"{RUN}/{f}"): up_file(f"{RUN}/{f}", f"long3/{f}", f"long3 {f}")
            up_file(STDOUT, "long3/stdout.txt", "long3 stdout")
            for src, dst in (("/content/long1/best", "long1_best"), ("/content/abA/best", "abA_best")):
                if os.path.isdir(src): up_folder(src, dst, f"earlier checkpoint {dst}")
            for f in ("/content/abA/curve.jsonl", "/content/abB/curve.jsonl", "/content/long1/curve.jsonl"):
                if os.path.exists(f): up_file(f, "earlier/" + f.split("/")[2] + "_curve.jsonl", "earlier curves")
            for f in glob.glob("/content/train*.py") + ["/content/hf_uploader.py"]:
                up_file(f, "scripts/" + os.path.basename(f), "scripts")
            readme(status)
            open("/content/upload_done.txt", "w").write(status + "\n")
            log("ALL UPLOADED, exiting"); break
    except Exception:
        log("loop error: " + traceback.format_exc()[-500:])
    time.sleep(120)
