"""Cut single wires of the hand-made circuit and compare the wrong answers with those of the base model (its minus-sign neuron fixed).
 neighbour  every column learns only from the next column to its right, not from all of them: a tie there (9 in +, equal digits in -) is read as "no
            carry". In + this means one round of passing tens instead of two, and no look-ahead; in - a look-ahead of one column
 tens       in x, the tens of a column's sum are passed on once instead of twice"""
import json
from wires import *
if __name__ == "__main__":
    tok = tokenizer(); token_sets(tok); o = torch.load("/work/out/wired.pt"); W = {k: v.to(dev) for k, v in o["W"].items()}; W0 = load_base(); c, mine = o["c"], o["mine"]; BM = apply(W0, {"n22.762": -3.0}); G50 = merged(W0, load_G(50)); by = train_by_skill(1500, 40000); res = open("/work/out/cut.jsonl", "a")
    def cut(kind):
        V = dict(W); l = {"neighbour-": 12, "neighbour+": 11, "tens": 11}[kind]; d = W[f"layers.{l}.mlp.down_proj.weight"].clone()
        if kind == "neighbour+": m = W["layers.12.mlp.down_proj.weight"].clone(); m[[c[f"G{j}"] for j in range(NP)]] = 0; V["layers.12.mlp.down_proj.weight"] = m
        if kind == "neighbour-":
            G = [c[f"G{j}"] for j in range(NP)]
            for i in mine[12]:
                js = [j for j in range(NP) if abs(d[G[j], i]) > 0]
                for j in js[1:]: d[G[j], i] = 0
        else:
            C = [c[f"C11_{k}"] for k in range(NP)]; g = W["layers.11.mlp.gate_proj.weight"]; s = [i for i in mine[11] if g[i, c["r10"]] != 0 and any(g[i, c[f"C10_{k}"]] != 0 for k in range(NP)) and g[i, c["OT/"]] < 0 and g[i, c["OT-"]] < 0 and g[i, c["OT+"]] == 0]; d[:, s] = 0
        V[f"layers.{l}.mlp.down_proj.weight"] = d; return V
    def answers(w, rs):
        """greedy: the integer written"""
        E = w["embed_tokens.weight"]; out = []
        for a in range(0, len(rs), 250):
            i, _, n = encode(tok, rs[a:a + 250]); n = n.to(dev); x = torch.full((len(n), int(n.max()) + 9), PAD, device=dev); i = i.to(dev); t = min(x.shape[1], i.shape[1]); x[:, :t] = i[:, :t]; x[torch.arange(x.shape[1], device=dev)[None] >= n[:, None]] = PAD
            for q in range(9): e = int((n + q).max()); h = forward(w, x[:, :e]); x[torch.arange(len(n)), n + q] = (h[torch.arange(len(n)), n + q - 1] @ E.T).argmax(-1)
            out += [parse(tok.decode(x[r, n[r]:n[r] + 9], skip_special_tokens=True)) for r in range(len(n))]
        return out
    def tie(r):
        a, b = sorted((r["a"], r["b"]), reverse=True); m = len(str(abs(r["ans"])))
        return any((a // 10 ** k % 10 + b // 10 ** k % 10 == 9) if r["op"] == "+" else (a // 10 ** k % 10 == b // 10 ** k % 10) for k in range(1, m - 1))
    for kind, sk in (("neighbour+", ("add",)), ("neighbour-", ("sub", "neg")), ("tens", ("mul",))):
        V = cut(kind)
        for s in sk:
            rs = by[s][:500] if s != "mul" else by[s][:500]; t = [r["ans"] for r in rs]; A = {k: answers(w, rs) for k, w in (("wired", W), ("cut", V), ("base", BM), ("G50", G50))}; ok = {k: [x == y for x, y in zip(v, t)] for k, v in A.items()}
            bad = [i for i in range(len(rs)) if not ok["cut"][i]]; good = [i for i in range(len(rs)) if ok["cut"][i]]; f = lambda k, I: round(sum(not ok[k][i] for i in I) / max(1, len(I)), 3); one = lambda k, I: round(sum(A[k][i] is not None and abs(abs(A[k][i]) - abs(t[i])) in [10 ** p for p in range(8)] for i in I if not ok[k][i]) / max(1, sum(not ok[k][i] for i in I)), 3)
            r = dict(cut=kind, skill=s, acc={k: round(sum(v) / len(v), 3) for k, v in ok.items()}, cut_wrong=len(bad), base_wrong_there=f("base", bad), base_wrong_elsewhere=f("base", good), G50_wrong_there=f("G50", bad), G50_wrong_elsewhere=f("G50", good), one_carry_off={k: one(k, range(len(rs))) for k in ("cut", "base", "G50")}, same_wrong_answer=round(sum(A["base"][i] == A["cut"][i] for i in bad) / max(1, sum(not ok["base"][i] for i in bad)), 3), ties=None if s == "mul" else {k: [round(sum(not ok[k][i] for i in range(len(rs)) if tie(rs[i]) == z) / max(1, sum(tie(q) == z for q in rs)), 3) for z in (True, False)] for k in ("cut", "base", "G50")})
            print(json.dumps(r), flush=True); res.write(json.dumps(r) + "\n"); print("   e.g.", [(rs[i]["messages"][0]["content"], t[i], "cut:", A["cut"][i], "base:", A["base"][i]) for i in bad[:5]])
    print("CUT DONE")
