"""Write the wired model as an ordinary Hugging Face checkpoint and test that checkpoint with transformers' own generate."""
import json, os, sys
from wires import *
from transformers import AutoModelForCausalLM
SRC = sys.argv[1] if len(sys.argv) > 1 else "/work/out/wired.pt"; OUT = SRC.replace(".pt", "_hf")
if __name__ == "__main__":
    tok = tokenizer(); o = torch.load(SRC); os.makedirs(OUT, exist_ok=True); m = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32); sd = {"model." + k: v.contiguous() for k, v in o["W"].items()}; miss = m.load_state_dict(sd, strict=False); print("missing", miss.missing_keys, "unexpected", miss.unexpected_keys); m.save_pretrained(OUT); tok.save_pretrained(OUT)
    base = load_base(); ch = {k: int((v.to(dev) != base[k]).sum()) for k, v in o["W"].items()}; tot = sum(v.numel() for v in base.values()); print("numbers changed", sum(ch.values()), "of", tot, "; neurons rewritten", sum(len(v) for v in o["mine"].values()), "of", 24 * 4864, {l: len(v) for l, v in o["mine"].items() if v})
    rs = rows("val"); del base
    for dt in (torch.float32, torch.bfloat16):
        for att in ("sdpa", "eager"):
            m = AutoModelForCausalLM.from_pretrained(OUT, torch_dtype=dt, attn_implementation=att).to(dev).eval(); tok.padding_side = "left"; ok = []; ok1 = []
            for a in range(0, 400, 50):
                i = tok([prompt(r["messages"][0]["content"]) + PREFILL for r in rs[a:a + 50]], return_tensors="pt", padding=True, add_special_tokens=False).to(dev); g = m.generate(**i, max_new_tokens=10, do_sample=False); ok += [parse(tok.decode(x[i["input_ids"].shape[1]:], skip_special_tokens=True)) == r["ans"] for x, r in zip(g, rs[a:a + 50])]
            for r in rs[:60]: i = tok(prompt(r["messages"][0]["content"]) + PREFILL, return_tensors="pt", add_special_tokens=False).to(dev); g = m.generate(**i, max_new_tokens=10, do_sample=False); ok1.append(parse(tok.decode(g[0, i["input_ids"].shape[1]:], skip_special_tokens=True)) == r["ans"])
            print(dt, att, "transformers generate: left-padded batches", sum(ok) / len(ok), " one by one", sum(ok1) / len(ok1), flush=True)
            if att == "sdpa" and dt == torch.float32:
                for q in ("What is the capital of France?", "Write a haiku about rain.", "I have 3 apples and buy 4 more. How many apples do I have?", "what is 48213 - 77105", "In 1969, 2 men walked on the moon. Who were they?"):
                    i = tok(prompt(q), return_tensors="pt", add_special_tokens=False).to(dev); print("  ", repr(q), "->", repr(tok.decode(m.generate(**i, max_new_tokens=40, do_sample=False)[0, i["input_ids"].shape[1]:], skip_special_tokens=True)))
            del m; torch.cuda.empty_cache()
    print("EXPORT DONE")
