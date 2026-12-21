"""How close is each core to its own ideal? Two independent sets of 7 LoRAs (different windows, data order and rotation) give cosine c
between their means; each mean then has cosine about sqrt(c) with the ideal of that setting, the mean of both sqrt(2c / (1 + c))."""
import glob
from lib import *
C = "/work/out/cells"; W = load_base(); ev = Eval(tokenizer(), rows("val"), bs=250); out = {}
for f in sorted(glob.glob(f"{C}/*#1.safetensors")):
    k = os.path.basename(f)[:-len("#1.safetensors")]; a, b = load_D(f"{C}/{k}.safetensors"), load_D(f); c = cos(a, b); m = {n: (a[n] + b[n]) / 2 for n in a}
    r = ev(merged(W, m)); out[k] = dict(cross=c, one=math.sqrt(c), both=math.sqrt(2 * c / (1 + c)), acc=r["acc"], by=r["by"], loss=r["loss"]); print(f"{k:10s} between sets {c:.3f}, one set vs ideal {math.sqrt(c):.3f}, both {out[k]['both']:.3f}, accuracy of the mean of both {r['acc']:.4f}", {s: v[0] for s, v in r["by"].items()}, flush=True)
json.dump(out, open("/work/out/cells/cross.json", "w")); print("CROSS DONE")
