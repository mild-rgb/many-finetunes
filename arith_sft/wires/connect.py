"""Connect the hand-made calculator to the model's own clock and choose the one free number, how hard it pushes (kappa).
codes: the mean of the model's own residual after layer 21 just before it writes 0-9, "-" and ".", over training questions it gets right."""
from wires import *
def class_means(W, tok, rs, layer=21):
    ids, kind, n = encode(tok, rs); S = torch.zeros(12, 896, device=dev); C = torch.zeros(12, device=dev); tk = {ID[str(d)][0]: d for d in range(10)}; tk.update({ID["neg"][0]: 10, ID["."][0]: 11})
    for a in range(0, len(rs), 200):
        i = ids[a:a + 200].to(dev); g = {}
        def hook(p, l, x):
            if (p, l) == ("resid", layer): g["x"] = x
            return x
        h = forward(W, i, hook=hook); m = (kind[a:a + 200].to(dev)[:, 1:] >= 1) & (kind[a:a + 200].to(dev)[:, 1:] <= 3); t = i[:, 1:][m]; ok = (h[:, :-1][m] @ W["embed_tokens.weight"].T).argmax(1) == t; c = torch.tensor([tk[v] for v in t.tolist()], device=dev)
        S.index_add_(0, c[ok], g["x"][:, :-1][m][ok]); C.index_add_(0, c[ok], torch.ones(int(ok.sum()), device=dev))
    return S / C[:, None], C
if __name__ == "__main__":
    tok = tokenizer(); W0 = load_base(); room = torch.load("/work/out/room.pt"); token_sets(tok); by = train_by_skill(1200, 40000)
    codes, C = class_means(apply(W0, {"n22.762": -3.0}), tok, [r for s in SKILLS for r in by[s][200:]]); print("answers used per symbol", C.int().tolist())
    te = [r for s in SKILLS for r in by[s][40:240]]
    if "again" in sys.argv: o = torch.load("/work/out/wired.pt"); N = Net.__new__(Net); N.W = {a: b.to(dev) for a, b in o["W"].items()}; N.c, N.mine, N.O = o["c"], o["mine"], o["O"]; N.rf = o.get("rf", 0.0179); N.W0 = W0; N.pool = room["chan"].argsort().tolist()[36:700]; slots(N, tok, [r for s in SKILLS for r in by[s][:40]])
    else:
        N = build(tok, W0, room, [r for s in SKILLS for r in by[s][:40]], codes=codes, kappa=1.0); ok = check(N, tok, te); print("calculator right at T:", ok.float().mean().item(), {s: ok[200 * i:200 * i + 200].float().mean().item() for i, s in enumerate(SKILLS)}, flush=True)
        for i in (~ok).nonzero()[:12, 0].tolist(): print("   wrong at T:", te[i]["messages"][0]["content"], te[i]["ans"])
    save = lambda kap: torch.save(dict(W={a: b.cpu() for a, b in N.W.items()}, codes=codes.cpu(), kappa=kap, c=N.c, mine=N.mine, O=N.O, rf=N.rf), "/work/out/wired.pt"); save(1.0)
    ev = Eval(tok, te, "train"); best = None; ids, kind, n = ev.ids, ev.kind, ev.n
    def confusion(W):
        M = torch.zeros(12, 13, device=dev, dtype=torch.long); E = W["embed_tokens.weight"]; tk = torch.full((E.shape[0],), 12, device=dev)
        for d in range(10): tk[ID[str(d)][0]] = d
        tk[ID["neg"][0]] = 10; tk[ID["."][0]] = 11
        for a in range(0, len(te), 200):
            m = (kind[a:a + 200][:, 1:] >= 1) & (kind[a:a + 200][:, 1:] <= 3); h = forward(W, ids[a:a + 200])[:, :-1][m]; M.index_put_((tk[ids[a:a + 200][:, 1:][m]], tk[(h @ E.T).argmax(1)]), torch.ones(len(h), device=dev, dtype=torch.long), accumulate=True)
        return M
    for beta in (60, 90):
        for kap in (8, 12, 16):
            Sc = attach(N, codes, kap, beta); r = ev(N.W, greedy=False); print(f"digit push {beta}, hour push {kap}: {r['acc']:.4f}", {s: v[0] for s, v in r["by"].items()}, {s: round(v, 4) for s, v in r["nll"].items()}, flush=True)
            q = (r["acc"], -sum(r["nll"].values()))                                        # most answers right, then lowest loss
            if best is None or q > best[0]: best = (q, kap, beta)
    print("sizes of the nine hour directions", [round(x, 1) for x in Sc.tolist()]); attach(N, codes, best[1], best[2]); print("best", best, "\nsymbol wanted (rows 0-9 - .) against written (last column: anything else)\n", confusion(N.W).tolist()); save(best[1])
