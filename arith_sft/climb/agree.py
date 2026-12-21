"""Do the LoRAs and the 300 knobs climb the same hill? The knobs were trained without ever seeing a LoRA. For every neuron and head,
G50's effective gain = regression slope of its activation in base + G50 on its activation in the base model (question, prefill
and answer tokens of 1,000 unseen training questions, first token excluded). Compared with the gain the knob training chose."""
from desk import *
from scipy.stats import spearmanr, pearsonr
torch.set_grad_enabled(False); tok = tokenizer(); W0 = load_base(); G = load_G(50); W1 = merged(W0, G); by = train_by_skill(200, 40000)
best = [r for r in map(json.loads, open("/work/out/sparse/sparse.jsonl")) if r.get("l1") == 0.02 and r["n"] == 300 and "refitted" in r["tag"]][0]["edits"]
xy = {"n": torch.zeros(24, 4864, device=dev), "h": torch.zeros(24, NH, device=dev)}; xx = {k: torch.zeros_like(v) for k, v in xy.items()}; yy = {k: torch.zeros_like(v) for k, v in xy.items()}
for s in SKILLS:
    ids, kind, n = encode(tok, by[s]); ids = ids.to(dev)
    for a in range(0, 200, 25):
        x = ids[a:a + 25]; m = (x != PAD); m[:, 0] = False; st = {}
        def mk(tag):
            def hook(p, l, v):
                if p == "neur": st[tag, "n", l] = v[m]
                if p == "z": st[tag, "h", l] = v[m]
                return v
            return hook
        forward(W0, x, hook=mk(0)); forward(W1, x, hook=mk(1))
        for l in range(24):
            for k in "nh":
                u, v = st[0, k, l], st[1, k, l]; d = (0,) if k == "n" else (0, 2); xy[k][l] += (u * v).sum(d); xx[k][l] += (u * u).sum(d); yy[k][l] += (v * v).sum(d)
eg = {k: (xy[k] / xx[k].clamp(min=1e-9)).cpu() for k in xy}; torch.save(eg, "/work/out/sparse/g50_gain.pt")
g0 = torch.load("/work/out/knobs/grads.pt") if os.path.exists("/work/out/knobs/grads.pt") else None
print("effective gain of G50 over all units: neurons median %.3f, 5-95%% %.2f to %.2f | heads median %.3f" % (eg["n"].median(), eg["n"].quantile(0.05), eg["n"].quantile(0.95), eg["h"].median()))
for k, nm in (("n", "neurons"), ("h", "heads")):
    K = [q for q in best if q[0] == k]; c = torch.tensor([best[q] for q in K]); e = torch.tensor([eg[k][tuple(map(int, q[1:].split(".")))].item() for q in K]); big = (c - 1).abs() > 0.25
    med = eg[k].median()
    print(f"{nm}: {len(K)} knobs, spearman {spearmanr(c, e)[0]:.2f} (p {spearmanr(c, e)[1]:.1e}); knobs moved by more than 0.25: {int(big.sum())}, spearman {spearmanr(c[big], e[big])[0]:.2f}, same side (up or down) as G50 relative to its median {((c[big] > 1) == (e[big] > med)).float().mean():.2f}")
    for q in sorted(K, key=lambda q: -abs(best[q] - 1))[:26]: l, i = map(int, q[1:].split(".")); print(f"   {q:9s} knob x{best[q]:+.2f}   G50 x{eg[k][l, i]:+.2f}")
print("AGREE DONE")
