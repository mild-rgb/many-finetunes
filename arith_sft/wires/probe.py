"""Debugging view: decoded registers, stage by stage, for a few questions."""
from wires import *
if __name__ == "__main__":
    tok = tokenizer(); W0 = load_base(); room = torch.load("/work/out/room.pt"); by = train_by_skill(40, 40000); cal = [r for s in SKILLS for r in by[s][:40]]; N = build(tok, W0, room, cal, quiet=True)
    Q = [r for s in SKILLS for r in by[s][20:23]]; ids, _, _ = encode(tok, Q); ids = ids.to(dev); print([r["messages"][0]["content"] + " = " + str(r["ans"]) for r in Q])
    def show(l, names, ref, L=None):
        v, x = look(N, ids, L or l, names + [ref]); print(f"-- layer {l} in units of {ref}  (rms {x.pow(2).mean(1).sqrt().median():.3g}, ref {v[ref].median():.3g})")
        M = torch.stack([v[a] / v[ref] for a in names], 1); [print("   ", " ".join(f"{z:.3g}" if abs(z) > 1e-3 else "0" for z in row)) for row in M.tolist()]
    a = lambda p: [f"{p}{k}" for k in range(NP)]
    show(7, [f"b{x}{k}" for x in ("V", "D", "aV", "aD") for k in range(1, 5)] + ["baRO" + o for o in OPS], "r7"); show(8, a("A") + a("B") + ["OT" + o for o in OPS] + ["S8", "b8"], "r8")
    for l in (9, 10, 11, 12, 13, 17): show(l, a(f"C{l}_") + (["TS"] if l == 10 else a("G") if l == 12 else []) + ([f"NEG{l}"] if l > 10 else []), f"r{l}")
    for l in range(9, 18): show(l, [f"S{l}", f"b{l}"] + ([f"q{k}" for k, v in {6: 9, 5: 10, 4: 11, 3: 13, 2: 14, 1: 16, 0: 17}.items() if v == l]), f"r{l}")
    show(18, a("Z") + ["NZ"], "r18"); show(19, [f"L{m}" for m in range(1, 8)] + a("Y") + ["NG"], "r19"); show(20, a("Q"), "r20")
