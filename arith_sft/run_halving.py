"""RunPod driver for the step-halving programme: enough LoRAs at 25, 12, 6 and 3 steps to pin the shared update G down
to cosine 0.9, with everything except the step count as in the 190 50-step LoRAs (train_many.py).

  25 steps : seeds 0-31 exist (steps25/ on the HF repo); train up to 195.
  12, 6, 3 : train a pilot of 16, read rho from its Gram matrix, train n = rho * 0.81 / 0.19 (+3%) LoRAs.
  then, for every step count: rebuild the Gram matrix from all LoRAs and, if cosine(mean, G) = 1 / sqrt(1 + rho / n)
  is still under 0.9, train the few that are missing (at most 3 rounds, at most CAP LoRAs per step count).

Several copies of train_many.py share the GPU (SHARD=i/K); at most MAXP run at once. Expects the setup of
run_steps25.sh: /content/arith_sft with train.jsonl / val.jsonl and train_many.py, and /content/hfdl/steps25/lora_00..31.
Writes /content/s{25,12,06,03}/ (adapters, log, val, gram.npz, rho.json), /content/halving.log and
/content/halving_status.json. Usage: python run_halving.py [MAXP]
"""
import os, sys, json, math, time, glob, shutil, subprocess

MAXP = int(sys.argv[1]) if len(sys.argv) > 1 else 2      # one trainer needs about 11 GB of GPU memory
ROOT, WORK = "/content", "/content/arith_sft"
PILOT, CAP, MARGIN, TARGET = 16, 1500, 1.03, 0.9
NEED = lambda rho: rho * TARGET ** 2 / (1 - TARGET ** 2)
D = lambda s: f"{ROOT}/s{s:02d}"
ENV = dict(os.environ, ARITH_DATA=WORK, USE_HUB_KERNELS="NO", HF_HUB_DISABLE_XET="1", HF_HUB_OFFLINE="1",
           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
logf = open(f"{ROOT}/halving.log", "a")
T0 = time.time()
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()

queue, running, status, fails = [], [], {}, {}
def submit(tag, steps, N, start, shards):
    for i in range(shards):
        queue.append((tag, dict(ENV, SHARD=f"{i}/{shards}", START=str(start)), ["python", "train_many.py", D(steps), str(N), str(steps)],
                      f"{ROOT}/train_s{steps:02d}_{tag}_{i}.log"))
def pump():
    for j in list(running):
        if j[1].poll() is not None:
            running.remove(j)
            if j[1].returncode != 0:                     # e.g. out of GPU memory: run it again, it skips the adapters it finished
                fails[j[2]] = fails.get(j[2], 0) + 1
                log(f"JOB FAILED ({j[1].returncode}, time {fails[j[2]]}): {j[0]} see {j[2]}")
                if fails[j[2]] > 5: raise SystemExit(1)
                queue.insert(0, j[3])
    while queue and len(running) < MAXP:
        tag, env, cmd, lf = job = queue.pop(0)
        running.append((tag, subprocess.Popen(cmd, cwd=WORK, env=env, stdout=open(lf, "a"), stderr=subprocess.STDOUT), lf, job))
def wait(tags=None):
    while True:
        pump()
        if not any(tags is None or t in tags for t in [j[0] for j in running] + [q[0] for q in queue]): return
        time.sleep(1)
def count(steps): return len(glob.glob(f"{D(steps)}/lora_*/adapter_model.safetensors"))
def gram(steps, N):
    """All N adapters exist, so train_many.py trains nothing and only builds the Gram matrix and rho.json."""
    r = subprocess.run(["python", "train_many.py", D(steps), str(N), str(steps)], cwd=WORK, env=ENV, capture_output=True, text=True)
    if r.returncode != 0: log(f"GRAM FAILED s{steps} N={N}:", r.stdout[-1500:], r.stderr[-1500:]); raise SystemExit(1)
    rho = json.load(open(f"{D(steps)}/rho.json"))
    log(f"steps {steps:2d}: {N} LoRAs | rho {rho['rho']:.2f} | cosine(mean, G) {rho['cos_mean']:.4f} | needed for 0.9: {NEED(rho['rho']):.1f}")
    status[str(steps)] = dict(rho, trained=count(steps)); json.dump(status, open(f"{ROOT}/halving_status.json", "w"), indent=1)
    return rho["rho"]

# ---- 25 steps: the 32 existing LoRAs, then up to 195 ----
os.makedirs(D(25), exist_ok=True)
for d in sorted(glob.glob(f"{ROOT}/hfdl/steps25/lora_*")):
    if not os.path.exists(f"{D(25)}/{os.path.basename(d)}"): shutil.copytree(d, f"{D(25)}/{os.path.basename(d)}")
log(f"25 steps: {count(25)} LoRAs present; training up to 195. Up to {MAXP} trainers at once.")
for s in (12, 6, 3): submit(f"pilot{s}", s, PILOT, 0, 1)      # pilots first, so that the batch sizes are known early
submit("full", 25, 195, 0, 2)

# ---- pilots at 12, 6, 3 steps -> rho -> how many to train ----
plan = {25: 195}
for s in (12, 6, 3):
    wait({f"pilot{s}"})
    rho = gram(s, PILOT)
    plan[s] = min(CAP, max(PILOT, math.ceil(NEED(rho) * MARGIN)))
    log(f"steps {s:2d}: pilot of {PILOT} gives rho {rho:.2f} -> train {plan[s]} LoRAs")
    submit("full", s, plan[s], 0, 2)
wait()
log("first pass of training done:", {s: count(s) for s in plan})

# ---- check every step count against the Gram matrix of all its LoRAs; top up where the cosine is under 0.9 ----
for rnd in range(4):
    more = False
    for s in (25, 12, 6, 3):
        rho = gram(s, plan[s])
        if 1 / math.sqrt(1 + rho / plan[s]) < TARGET and plan[s] < CAP and rnd < 3:
            new = min(CAP, max(plan[s] + 1, math.ceil(NEED(rho) * 1.005)))
            log(f"steps {s:2d}: under {TARGET}; training {new - plan[s]} more (to {new})")
            plan[s] = new; submit("top", s, new, 0, 2); more = True
    if not more: break
    wait()
status["plan"] = {str(s): n for s, n in plan.items()}; status["done"] = True
json.dump(status, open(f"{ROOT}/halving_status.json", "w"), indent=1)
log("TRAINING ALL DONE", plan)
