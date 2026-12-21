"""The benchmark on the untrained model: direct answers (greedy, lenient reading), and with room to reason (chain of thought).
Also the floor: always give the family's most common training answer."""
import collections, sys, time
from lib_code import *
tok = tokenizer(); W = bf(load_base()); tr = rows("code_train"); mode = collections.defaultdict(collections.Counter); res = {}
for r in tr: mode[r["fam"]][r["ans"]] += 1
def split(rs, ok):
    ok = ok.tolist(); f = lambda c: [round(sum(o for r, o in zip(rs, ok) if c(r)) / max(1, sum(1 for r in rs if c(r))), 4), sum(1 for r in rs if c(r))]
    d = {"all": f(lambda r: True), "arith": f(REAL), "count": f(lambda r: not REAL(r) and not NONE(r)), "noarith": f(NONE)}
    d |= {"kind " + k: f(lambda r, k=k: r["kind"] == k) for k in ("int", "list", "str", "bool")}; d |= {"named": f(lambda r: r["named"]), "original, neutral name": f(lambda r: not r["mutated"] and not r["named"]), "mutated": f(lambda r: r["mutated"])}
    return d | {f"steps {a}-{b}": f(lambda r, a=a, b=b: a <= r["steps"] < b) for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 9999))}
for s in ("code_val", "code_test", "code_new", "code_long"):
    S = Set(tok, rows(s)); t = time.time(); txt, ok = generate(W, tok, S); e, l = score(W, S); fl = sum(mode[r["fam"]].most_common(1)[0][0] == r["ans"] for r in S.rs if r["fam"] in mode) / S.n
    res[s] = dict(direct=split(S.rs, ok), strict=e.mean().item(), nll=l.mean().item(), floor=fl); fam = collections.defaultdict(list)
    for r, o in zip(S.rs, ok.tolist()): fam[r["fam"]].append(o)
    res[s]["fam"] = {k: round(sum(v) / len(v), 3) for k, v in fam.items()}
    json.dump([dict(fam=r["fam"], ans=r["ans"], out=x, ok=o) for r, x, o in zip(S.rs, txt, ok.tolist())], open(f"{OUTD}/base_{s}.json", "w"))
    print(s, f"direct {ok.mean():.4f} strict {e.mean():.4f} floor {fl:.4f} | {time.time() - t:.0f}s", res[s]["direct"], flush=True)
for pre in ("The answer is", "The output is", "This code prints", "Output:", "The output is:\n```\n"):           # is the base model held back by the wording of the prefill?
    ok = generate(W, tok, Set(tok, rows("code_val"), pre))[1]; res.setdefault("prefill", {})[pre] = split(rows("code_val"), ok); print(repr(pre), ok.mean().item(), res["prefill"][pre], flush=True)
json.dump(res, open(f"{OUTD}/baseline.json", "w"), indent=1)
if "cot" in sys.argv:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MID, dtype=BF).to(dev); tok.padding_side = "left"; rs = rows("code_test")[:500]; out = []
    for i in range(0, 500, 125):
        enc = tok([prompt(r["q"] + "\nThink step by step, then finish with a line that starts with \"The answer is\".") for r in rs[i:i + 125]], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        g = m.generate(**enc, max_new_tokens=400, do_sample=False, repetition_penalty=1.0, pad_token_id=PAD); out += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    ok = torch.tensor([float("he answer is" in x and lenient(x.rsplit("he answer is", 1)[1].lstrip(": *`\n"), r["ans"])) for x, r in zip(out, rs)]); said = sum("he answer is" in x for x in out) / 500
    d, okd = generate(W, tok, Set(tok, rs)); res["cot500"] = dict(cot=split(rs, ok), direct_same=okd.mean().item(), finished=said)
    json.dump([dict(ans=r["ans"], out=x, ok=o) for r, x, o in zip(rs, out, ok.tolist())], open(f"{OUTD}/base_cot.json", "w")); print("cot", ok.mean().item(), "direct on the same 500", okd.mean().item(), "gave an answer line", said, flush=True)
    json.dump(res, open(f"{OUTD}/baseline.json", "w"), indent=1)
print("BASELINE DONE")
