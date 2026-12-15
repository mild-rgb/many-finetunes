# 25-step LoRAs: how many must be averaged to reach cosine 0.9 with the shared update G?

Run on 2026-12-15. Scripts: `train_many.py OUT N 25`, `g_curve.py`, `summarize_g_curve.py`, `run_steps25.sh` (RunPod
driver). Full tables: `summary.txt`. Plot: `g_curve.png`. Every number as JSON: `summary.json`.

**Answer: about 195 LoRAs at 25 steps, against 194 at 50 steps. Halving the steps does not change the curve.**

## Setup

32 LoRAs (seeds 0-31) were trained with `train_many.py`, exactly as the 190 except for the step count:

```
                    the 190 LoRAs            this trial
steps               50                       25
batch, lr, r, ...   128, 2e-4, r16/a32       same
seed k              A init + data order      same seeds, so LoRA k has the same A init as its 50-step twin
data                6,400 examples,          same 6,400 and same order: the 25-step LoRA sees exactly the
                    order from seed k        first 25 batches (3,200 examples) of its 50-step twin
schedule            cosine over 50 steps,    cosine over 25 steps, 1 warmup step
                    1 warmup step            (so the learning rate falls twice as fast)
```

Check that the setup is reproduced: seeds 0 and 1 retrained at 50 steps on the pod give the same A (cosine 0.9999) and
nearly the same update as the originals (cosine 0.992 and 0.987; different GPU and library versions).

## How the cosine is measured

Each LoRA update is a shared part plus a part of its own, `dW_i = g + e_i`. `g` is what the average of infinitely many
LoRAs converges to, and it points the same way as `G` in every module (`g = G · r/(3·in)`). Averaging n LoRAs keeps `g`
and shrinks the own parts:

```
one LoRA:        |■|■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■|     1 part shared, rho = 46 parts its own
mean of n:       |■|■■■■■ ... own part divided by n ... |

cosine(mean of n, G) = 1 / sqrt(1 + rho / n)          n needed for cosine c = rho · c² / (1 - c²)
```

`rho` comes from the inner products between LoRAs (shared part = average product of two different LoRAs, total = a
LoRA with itself), so it needs no reference G. The formula was checked without using it: average two disjoint groups
of n LoRAs, take the cosine between the two averages, and take the square root. Formula and measurement agree to three
decimals at every n that could be measured (n up to 16 at 25 steps, up to 95 at 50 steps).

## Result 1: the curve, all modules together

```
LoRAs averaged      1      2      4      8     16     32     64    128    195    256    512
25 steps  cosine  0.146  0.205  0.283  0.386  0.509  0.641  0.763  0.858  0.900  0.921  0.958
50 steps  cosine  0.147  0.205  0.284  0.387  0.510  0.643  0.765  0.859  0.900  0.921  0.958

            rho     cosine 0.8   0.9    0.95    0.99
25 steps   45.8         81       195    424    2257      (95% range of rho 45.1-46.5, so 192-198 for 0.9)
50 steps   45.5         81       194    421    2240      (the 190 existing LoRAs average to 0.898)
```

The last quarter is expensive: 0.8 takes 81 LoRAs, 0.9 takes 195, 0.95 takes 424.

## Result 2: by module type (LoRAs for cosine 0.9)

```
            q_proj  k_proj  v_proj  o_proj  gate_proj  up_proj  down_proj   all
25 steps     246     247     208     177      216       192       125       195
50 steps     236     208     184     173      224       195       105       194
```

`k_proj`, `v_proj` and `down_proj` need about 15-20% more at 25 steps, `gate_proj` slightly fewer; these roughly
cancel. If one module is scored alone (no concatenation) the median is 239 at 25 steps and 221 at 50. That is close to
what the window picture predicts for a 896-wide input: each LoRA sees 16 of 896 directions, so rho = 897/16 = 56
and n = 239. `down_proj` is far below its window prediction (4864-wide, rho 304 predicted, 29-39 measured), which fits
the earlier finding that A moved in a shared direction there.

## Result 3: the shared update itself

```
                                        all modules
direction, cosine(G at 25, G at 50)        0.958
size, |G at 25| / |G at 50|                0.79
one 25-step LoRA vs its 50-step twin       0.949   (same seed; 0.02 for a different seed)
accuracy of a single LoRA, 500 val         73.7% at 25 steps, 76.8% at 50 steps (base 48.2%)
```

At 25 steps the shared update is 21% smaller and points almost the same way. A single LoRA's own part shrinks by the
same factor, which is why rho, and so the whole curve, does not move.

## Result 4: the window fit is not a shortcut

Ridge regression of `B_i = G·A_iᵀ` (the "window fit" from `recover_g.py`) was scored the same way, per module, median
over modules. Over all modules it is level with the plain mean or slightly behind, and the best ridge strength sits
at the end of the range where the fit turns into the mean. By type it is at most 0.02 ahead in the attention
`q/k/v` modules and behind in the MLP modules (`down_proj`: 0.78 against 0.92 at n = 158):

```
50 steps, n            16     32     64     95    128    158
plain mean           0.483  0.618  0.741  0.802  0.840  0.866
window fit           0.483  0.613  0.735  0.794  0.833  0.853
```

So about 195 is the number for either estimator (table: median over all modules).

## How small could the trial have been

```
LoRAs used to estimate rho       4      8     16     32
predicted n for 0.9 (25 steps)  185    195    194    195
```

8 LoRAs already give the answer.

## Notes and caveats

- Cosine in weight space is a strict score. `recover_g` found that the mean of 8 LoRAs already matches a trained
  LoRA's accuracy, where the cosine with G is only 0.39. Not re-tested at 25 steps.
- At 25 steps the curve above n = 16 is the formula with the measured rho, not a direct measurement (only 32 LoRAs).
  The same formula is exact on the 50-step set up to n = 95.
- "All modules" concatenates the updates of the 168 modules as they are applied (`dW = 2·B·A`), as in `gram.npz`.
- One set of seeds (0-31). Pod: L40S, torch 2.8, transformers 5.27, peft 0.22 (the 190 were trained on an L4).
- On Hugging Face (`mild-rgb/qwen2.5-0.5b-arith-lora`, folder `steps25/`): the 32 adapters `lora_00..lora_31`,
  `gram.npz`, and under `g_curve/` the per-module Gram matrices (`gram_modules.npz`) and window-fit scores (`ridge.npz`).
