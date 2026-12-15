# Halving the steps: the shared update G at 3, 6, 12, 25 and 50 steps

Run on 2026-12-15. Scripts (in `arith_sft/`): `train_many.py OUT N STEPS`, `run_halving.py` (RunPod driver),
`eval_g.py` (accuracy of G), `summarize_halving.py` (tables and plot). Full tables: `summary.txt`. Plot: `halving.png`.
Every number as JSON: `summary.json`.

**Answer.** Each step count now has enough LoRAs for its mean to match the shared update G at cosine 0.90. Fewer steps
need more LoRAs (342 at 3 steps against 194 at 50). Added to the base weights as a full-rank update, G scores 59.6%,
74.2%, 77.8%, 81.3% and 83.2% at 3, 6, 12, 25 and 50 steps (base model 54.9%). At every step count G beats a single
LoRA by 1.3 to 2.2 points, and the plain mean is already at the right size: scaling it up or down does not help.

```
steps   LoRAs trained (cosine with G)              accuracy of G on 2,000 questions (base 54.9%)
   3    ██████████████████  350  (0.902)           █▉                    59.6%
   6    ███████████████     294  (0.901)           ███████▋              74.2%
  12    ████████████        231  (0.901)           █████████▏            77.8%
  25    ██████████          199  (0.901)           ██████████▌           81.3%
  50    ██████████          200  (0.903)           ███████████▎          83.2%
                                                   (bar = gain over the base model)
```

## Setup

Everything is as in the 190 original LoRAs (`train_many.py`: r 16, alpha 32, all seven linear layer types, batch 128,
lr 2e-4, the same 6,400 examples) apart from the number of steps. LoRA k at s steps has the same seed as LoRA k at
50 steps, so it starts from the same A and sees the first s batches of its 50-step twin. The cosine learning-rate
schedule is squeezed into s steps, with one warmup step.

```
steps                 3      6      12     25      50
examples seen        384    768   1,536  3,200   6,400
```

How the batch size was chosen at 12, 6 and 3 steps: train a pilot of 16, measure `rho` from its Gram matrix
(a LoRA's own part divided by the shared part), train `rho × 0.81 / 0.19` LoRAs plus 3%, then recompute `rho` from the
whole batch and add LoRAs until `1 / sqrt(1 + rho / n)` is at least 0.9. The pilots predicted 224, 285 and 339; the
full batches say 229, 290 and 342.

- 25 steps: the 32 existing LoRAs plus 167 new ones. 195 came out at cosine 0.899, so 4 more were trained (199).
- 50 steps: the 190 originals reach 0.898, so 10 more were trained on the pod with the same script (200). Earlier
  check: LoRAs retrained on a pod match the originals at cosine 0.99, so they are the same kind of LoRA but not
  bit-identical.

## Result 1: how many LoRAs it takes

```
steps  LoRAs    rho    needed for 0.9   cosine, formula   cosine, measured   one LoRA alone (500 questions, training-time eval)
   3    350    80.2        342             0.9019            0.9021              53.1%
   6    294    68.0        290             0.9012            0.9014              66.2%
  12    231    53.7        229             0.9008            0.9008              69.6%
  25    199    46.2        197             0.9008            0.9008              73.7%
  50    200    45.4        194             0.9027            0.9028              76.8%      (base 48.2% in this eval)
```

"Measured" does not use the formula: the LoRAs are split into even and odd seeds, and the inner product of the two
half-means gives the size of the shared part directly. The two columns agree to three decimals.

The same count by layer type (LoRAs for cosine 0.9 if only that type is scored):

```
steps   q_proj  k_proj  v_proj  o_proj  gate_proj  up_proj  down_proj    all
   3     337     336     316     316      337       314       1019       342
   6     307     307     283     262      292       269        521       290
  12     272     275     242     203      240       218        222       229
  25     248     242     206     178      217       193        130       197
  50     236     208     184     173      223       195        105       194
```

Two things stand out. `down_proj` changes most: it is the easiest type at 50 steps (105) and by far the hardest at 3
(1,019). And at 3 steps every other type sits near 320 to 340, well above the 239 that the "random 16-of-896 window"
picture predicts, so a 3-step LoRA carries noise beyond its random A. I have not tested why.

## Result 2: accuracy of G

How G is applied: `g = mean over LoRAs of (alpha/r) · B_i · A_i`, one dense matrix per layer, added to the base
weights. No random A is involved in the evaluation. Eval setup (the "Experiment 1" setup of
`always_on/gpu_causal.py`): all 2,000 validation questions, fp32, no system prompt, prefill "The answer is ", greedy,
10 new tokens. In this setup the base model scores 54.9% and the 50-step LoRAs with seeds 0-7 score 81.8%, both
matching the earlier run.

```
steps   one LoRA (8 seeds, min-max)   G      even-seed half   odd-seed half
   3      58.3%  (56.8 - 59.6)       59.6%       59.5%           59.7%
   6      72.1%  (70.5 - 73.2)       74.2%       74.1%           74.3%
  12      75.6%  (74.4 - 76.8)       77.8%       77.8%           77.9%
  25      79.4%  (78.5 - 80.3)       81.3%       81.3%           81.3%
  50      81.8%  (81.0 - 82.6)       83.2%       83.3%           83.0%
```

- G is better than the best of the 8 single LoRAs at every step count from 6 up, and ties the best at 3.
- Averaging only half of the LoRAs (cosine about 0.81 with G) gives the same accuracy within 0.2 points, so the noise
  still left in the mean at cosine 0.9 does not affect these numbers.
- One standard error on 2,000 questions is about 1 point for a single number; the G-versus-LoRA gap is on the same
  questions and shows up at all five step counts.

**Which scale?** `base + c × g` for a range of c. c = 1 is the mean as it is. In the window picture the mean is G
shrunk by `r / (3 · in)`, so undoing that would mean c = 168 (912 for `down_proj`).

```
accuracy (%) by multiplier c
steps   0.25   0.5   0.71     1    1.41     2    2.83     4    5.66     8    16+    c = 168
   3    57.9  59.7  60.2   59.6   59.4   57.0   51.6   43.7   30.9   19.7    0.0     0.0
   6    61.3  67.2  70.7   74.2   74.2   71.7   65.5   50.5   30.9    7.8    0.0     0.0
  12    65.8  74.2  76.3   77.8   78.0   73.2   57.5   36.0   17.5    1.2    0.0     0.0
  25    70.9  77.6  79.8   81.3   81.1   78.6   68.1   48.8   25.2    7.1    0.0     0.0
  50    73.2  79.5  81.8   83.2   82.6   80.3   75.8   68.7    9.2    5.2    0.1     0.0
```

c = 1 is the best, or within 0.6 points of the best, at every step count. The "undo the shrinkage" scale destroys the
model. So the right object to add is the plain mean, and a short-trained G cannot be turned into a long-trained one
by making it bigger: the 3-step G at c = 4 has the size of the 50-step G and scores 43.7%, below the base model.

By operation (c = 1):

```
                     +       -       ×       ÷      all
base               69.3    36.3    58.8    55.0    54.9
G at  3 steps      79.1    41.1    57.1    60.7    59.6
G at  6 steps      85.5    82.5    62.6    65.1    74.2
G at 12 steps      89.8    87.1    65.6    67.8    77.8
G at 25 steps      92.6    90.1    68.2    73.4    81.3
G at 50 steps      93.4    92.5    70.5    75.4    83.2
```

Subtraction is learned almost entirely between step 3 and step 6 (41% to 83%). Multiplication is slightly below the
base model at 3 steps and gains slowly afterwards.

## Result 3: how the G's relate to each other

Inner products are taken between the even-seed mean of one step count and the odd-seed mean of the other, so leftover
noise (and the noise shared by same-seed twins) does not inflate them.

```
direction: cosine between G's                    size: |G| relative to 50 steps
steps     3      6     12     25     50          steps    all    down_proj   other types
   3      1    0.965  0.871  0.762  0.664           3    0.246     0.106     0.24 - 0.27
   6    0.965    1    0.963  0.879  0.774           6    0.354     0.197     0.35 - 0.38
  12    0.871  0.963    1    0.965  0.872          12    0.540     0.411     0.51 - 0.56
  25    0.762  0.879  0.965    1    0.957          25    0.787     0.721     0.74 - 0.80
  50    0.664  0.774  0.872  0.957    1            50    1         1         1
```

Each doubling of the steps turns G by about the same amount (cosine 0.96 between neighbours) and makes it 1.3 to 1.5
times bigger. The 3-step and 50-step G's are at cosine 0.66. `down_proj` starts latest: at 3 steps it has a tenth of
its final size and cosine 0.47 with its final direction (0.62 to 0.70 for the other types).

## Where things are

- HF repo `mild-rgb/qwen2.5-0.5b-arith-lora`:
  - adapters: `steps03/` (350), `steps06/` (294), `steps12/` (231), `steps25/` (199), `steps50_extra/` (seeds
    190-199 at 50 steps; seeds 0-189 are `many190/`).
  - `halving/eval/G_stepsXX.safetensors`: the mean update per layer, float16 after dividing by its RMS;
    `G_scales.json` has the RMS values (tensor × rms = g). `halving/eval/` also has `results.jsonl` (every
    accuracy, with per-question right/wrong bits), `stats.json` (per-layer inner products between the G's).
  - `halving/stepsXX/`: `gram.npz`, `rho.json`, logs, per-LoRA validation accuracy. `halving/rho_by_type.json`.
- This folder: text copies of the above (`eval_results.jsonl`, `eval_stats.json`, `rho_steps*.json`,
  `rho_by_type.json`, `val_steps*.jsonl`), `summary.txt`, `summary.json`, `halving.png`.
- To redo the tables: download `halving/` from the HF repo and run `python summarize_halving.py halving OUT`.

Cost: 1,052 LoRAs in about 33 minutes on one RTX 5090 (two trainers side by side, about 11 GB of GPU memory each), 4
minutes for the evaluation, $0.95 in all.

Not done here (left for the follow-up): which differences between the G's account for the differences in accuracy.
