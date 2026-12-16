"""Base-model arithmetic accuracy for several Qwen2.5 Instruct sizes, on val.jsonl (2,000) and test_ood.jsonl (400).
Protocol of the repo (same loop as always_on/gpu_causal.py, base run): no system prompt, prefill 'The answer is ',
fp32, plain greedy argmax, 10 new tokens, first integer (commas removed) = answer.
usage: python size_eval.py DATA_DIR OUT_DIR 0.5B,1.5B,3B,7B [HF_REPO_TO_UPLOAD_RESULTS]"""
import json, os, re, shutil, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import snapshot_download, HfApi
import transformers; transformers.logging.set_verbosity_error()
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
DATA, OUT, SIZES = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
REPO = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(*a): print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)
SETS = {n: [json.loads(l) for l in open(os.path.join(DATA, f))] for n, f in (("val", "val.jsonl"), ("ood", "test_ood.jsonl"))}
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
def cat(r):
    return {"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos")
def run(model, tok, rows, bs):
    ex = [tok(f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is ", add_special_tokens=False)["input_ids"] for r in rows]
    texts = []
    for i in range(0, len(ex), bs):
        ch = ex[i:i + bs]; n = max(map(len, ch)); B = len(ch)
        ids = torch.full((B, n), tok.pad_token_id); att = torch.zeros((B, n), dtype=torch.long)
        for b, e in enumerate(ch): ids[b, n - len(e):] = torch.tensor(e); att[b, n - len(e):] = 1   # left padded
        ids, att = ids.cuda(), att.cuda()
        out = model.model(input_ids=ids, attention_mask=att, use_cache=True); past = out.past_key_values
        nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen = [nxt]
        for _ in range(9):
            att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device="cuda")], 1)
            out = model.model(input_ids=nxt[:, None], attention_mask=att, past_key_values=past, use_cache=True); past = out.past_key_values
            nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
        g = torch.stack(gen, 1).cpu()
        texts += [tok.decode(g[b], skip_special_tokens=True) for b in range(B)]
    return texts
for size in SIZES:
    mid = f"Qwen/Qwen2.5-{size}-Instruct"; log("download", mid)
    path = snapshot_download(mid, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    log("load fp32"); tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).cuda().eval()
    nparam = sum(p.numel() for p in model.parameters()); res = {"model": mid, "params": nparam, "dtype": "float32", "sets": {}}
    bs = 500 if nparam < 5e9 else 250
    for name, rows in SETS.items():
        t = time.time(); texts = run(model, tok, rows, bs); got = [parse(s) for s in texts]
        ok = [g == r["ans"] for g, r in zip(got, rows)]; by = {}
        for o, r in zip(ok, rows):
            for k in ("all", cat(r)): a = by.setdefault(k, [0, 0]); a[0] += o; a[1] += 1
        res["sets"][name] = {"acc": by, "text": texts}
        log(size, name, " ".join(f"{k} {a}/{b} {100 * a / b:.1f}%" for k, (a, b) in sorted(by.items())), f"({time.time() - t:.0f} s, bs {bs})")
    fn = os.path.join(OUT, f"results_{size}.json"); json.dump(res, open(fn, "w"))
    if REPO:
        HfApi().upload_file(path_or_fileobj=fn, path_in_repo=f"size_eval/results_{size}.json", repo_id=REPO); log("uploaded", fn)
    del model; torch.cuda.empty_cache(); shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-" + size + "-Instruct"), ignore_errors=True)
log("ALL DONE")
