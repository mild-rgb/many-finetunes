"""Check that the retrained LoRAs match the Dec 9 originals, using what survived: per-LoRA val and the Gram matrix.
Usage: python compare_rerun.py NEW_DIR   (NEW_DIR holds val.jsonl and gram.npz from the rerun)
"""
import sys, json, numpy as np
old_d, new_d = "runs/many190", sys.argv[1]
ov = {json.loads(l)["lora"]: json.loads(l)["val_acc"] for l in open(f"{old_d}/val.jsonl")}
nv = {json.loads(l)["lora"]: json.loads(l)["val_acc"] for l in open(f"{new_d}/val.jsonl")}
ks = sorted(set(ov) & set(nv)); d = np.array([nv[k] - ov[k] for k in ks])
print(f"val: {len(ks)} LoRAs | exact match {np.mean(d == 0):.0%} | mean diff {d.mean():+.4f} | max |diff| {abs(d).max():.3f}")
Ko, Kn = np.load(f"{old_d}/gram.npz")["K"], np.load(f"{new_d}/gram.npz")["K"]
def st(K):
    n = len(K); E = np.diag(K).mean(); S = (K.sum() - np.trace(K)) / (n * (n - 1)); return E, S, (E - S) / S
for name, K in (("old", Ko), ("new", Kn)):
    print(f"{name}: E {st(K)[0]:.4f} | S {st(K)[1]:.4f} | rho {st(K)[2]:.2f}")
print(f"Gram entries: max relative diff {np.abs(Kn - Ko).max() / np.abs(Ko).max():.2e}")
