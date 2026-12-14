"""Speed benchmark for arithmetic SFT on Colab (T4: fp16 + GradScaler; A100/L4: bf16). One line per config."""
import os, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import gc, time, json, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

mid = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(mid)
rows = [json.loads(l) for l in open("/content/arith_sft/train.jsonl")][:1024 * 20]
P = [f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\n" for r in rows]
A = [f"{r['messages'][1]['content']}<|im_end|>\n" for r in rows]
pi = tok(P, add_special_tokens=False)["input_ids"]
ai = tok(A, add_special_tokens=False)["input_ids"]
L = 40
ids = torch.full((len(rows), L), tok.pad_token_id)
lab = torch.full((len(rows), L), -100)
att = torch.zeros((len(rows), L), dtype=torch.long)
for i, (p, a) in enumerate(zip(pi, ai)):
    s = p + a
    ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; lab[i, len(p):len(s)] = torch.tensor(a)
ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
BF16 = torch.cuda.is_bf16_supported() and "T4" not in torch.cuda.get_device_name(0)
DT = torch.bfloat16 if BF16 else torch.float16
print("GPU:", torch.cuda.get_device_name(0), "| dtype:", DT, flush=True)


def bench(label, lora, bs, fused=False, compile_=False, dropout=0.0, ckpt=False, nsteps=14):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        m = AutoModelForCausalLM.from_pretrained(mid, dtype=DT if lora else torch.float32).to("cuda")
        m.config.use_cache = False
        if ckpt:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if lora:
                m.enable_input_require_grads()
        if lora:
            m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=dropout, task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
            for p in m.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
            inner = m.base_model.model
        else:
            inner = m
        inner.train()
        body = torch.compile(inner.model) if compile_ else inner.model
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.01, fused=fused)
        scaler = torch.amp.GradScaler("cuda", enabled=not BF16)
        times = []
        for step in range(nsteps + 4):
            torch.cuda.synchronize(); t = time.time()
            sl = slice(step * bs, (step + 1) * bs)
            x, y, a = ids[sl], lab[sl], att[sl]
            if not compile_:
                n = int(a.sum(1).max()); x, y, a = x[:, :n], y[:, :n], a[:, :n]
            with torch.autocast("cuda", dtype=DT):
                h = body(input_ids=x, attention_mask=a).last_hidden_state
                tgt = y[:, 1:]; mask = tgt != -100
                logits = inner.lm_head(h[:, :-1][mask])
            loss = F.cross_entropy(logits.float(), tgt[mask])
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); times.append(time.time() - t)
        s = sum(times[4:]) / nsteps; ex = bs / s
        print(f"{label:<36} {s:.3f}s/step {ex:6.0f} ex/s -> 1 epoch {100_000/ex/60:5.1f} min | "
              f"peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB | first 4 steps {sum(times[:4]):.0f}s", flush=True)
    except torch.OutOfMemoryError:
        print(f"{label:<36} OOM", flush=True)
    finally:
        m = inner = body = opt = params = scaler = None
        gc.collect(); torch.cuda.empty_cache()


which = sys.argv[1:] or ["all"]
configs = {
    "lora128": dict(label="LoRA bs128", lora=True, bs=128),
    "lora128c": dict(label="LoRA bs128 compiled", lora=True, bs=128, compile_=True),
    "lora256ck": dict(label="LoRA bs256 grad-ckpt", lora=True, bs=256, ckpt=True),
    "full64f": dict(label="full bs64 fused", lora=False, bs=64, fused=True),
    "full64fc": dict(label="full bs64 fused compiled", lora=False, bs=64, fused=True, compile_=True),
}
for bs in (128, 256, 512, 1024):
    configs[f"lora{bs}c"] = dict(label=f"LoRA bs{bs} compiled", lora=True, bs=bs, compile_=True)
    configs[f"full{bs}fc"] = dict(label=f"full bs{bs} fused compiled", lora=False, bs=bs, fused=True, compile_=True)
    configs[f"full{bs}f"] = dict(label=f"full bs{bs} fused", lora=False, bs=bs, fused=True)
for k in (configs if which == ["all"] else which):
    bench(**configs[k])
print("DONE", flush=True)
