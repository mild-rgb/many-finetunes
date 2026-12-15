# How many LoRAs does it take to recover G, and is the quadratic classifier a shortcut?

Run on 2026-12-15, all 168 modules, RunPod RTX 4090 (13 minutes). Scripts: `recover_g.py`, `recover_g_controls.py`,
`summarize_recover_g.py`. Full tables: `summary.txt`. Plots: `recover_g.png`, `recover_g_accuracy.png`.

## Setup

Each LoRA is roughly one shared update `G` read through its own random `A`:

```
B_i ~ G · A_iᵀ          dW_i = B_i · A_i ~ G · A_iᵀ·A_i
                                               └──┬───┘
                             a random 16-dim "window" out of 896 input dims
```

The 190 LoRAs are split once: 128 to estimate from, 16 to tune one ridge strength and one rescale per module, 46 to
test on. For n = 1, 2, 4, ..., 128 the estimate is made from n LoRAs (up to 4 disjoint draws) by:

| Estimator | What it is | Gives |
| --- | --- | --- |
| mean | average of the n updates, rescaled | `G` |
| window fit | ridge regression of `B_i = G·A_iᵀ` | `G` |
| second moment | sum of `dW_i·dW_iᵀ`, no training | output directions only |
| classifier, n noise | the quadratic classifier from `classify_quadratic.py`, n LoRAs against n noise samples | output directions only |
| classifier, 512 noise | the same against 512 noise samples ("enough noise") | output directions only |

## Result 1: the classifier finds exactly what the mean finds

Share of an unseen LoRA's energy inside the estimated top-4 output directions (median over 168 modules; the best
possible from 62 held-out LoRAs is 0.551):

```
n                      1      2      4      8     16     32     64    128
mean update          0.405  0.458  0.500  0.523  0.535  0.541  0.544  0.545
window fit           0.408  0.463  0.503  0.525  0.535  0.540  0.542  0.545
second moment        0.405  0.458  0.501  0.524  0.536  0.542  0.545  0.547
classifier, n noise  0.404  0.458  0.498  0.524  0.536  0.542  0.545  0.547
classifier, 512      0.405  0.458  0.501  0.524  0.536  0.542  0.545  0.547
```

The classifier is not more data-efficient. With 512 noise samples it matches the untrained second moment to within
0.001 at every n, and the mean to within 0.002. With only n noise samples it is the same or very slightly worse. The
picture is the same for top-1 and top-16 and for the two overlap scores in `summary.txt` (differences of at most
about 0.01, in either direction).

Why: write the n LoRAs' `B` side by side as `Bs` and look at what each method diagonalises.

```
mean update          Bs · [ every A·Aᵀ overlap, within and between LoRAs ] · Bsᵀ
classifier matrix    Bs · [ only each LoRA's own A_i·A_iᵀ block          ] · Bsᵀ   minus a flat noise floor
```

The two differ only in the overlaps between different LoRAs' `A`, and random `A`s barely overlap until they fill the
input space (n of about 56). More noise samples only make the floor flatter. The classifier also has no input side at
all (its matrix is out × out), so by itself it cannot give `G`. Keeping only the part of the mean inside the
classifier's top 16 directions changes R² by at most 0.013, exactly as much as keeping the mean's own top 16, and
the top 4 makes it worse (0.35 against 0.43 at n = 128).

One LoRA already gives 0.405 of the 0.551, so the main output directions are visible from a single LoRA.

## Result 2: G as a matrix needs the windows to cover the input space

R² of `B` predicted for unseen LoRAs from their `A` alone:

```
n                        1      2      4      8     16     32     64    128
ceiling (16n / 896)    0.018  0.036  0.072  0.143  0.286  0.572  1.000  1.000
mean, rescaled         0.021  0.039  0.076  0.132  0.211  0.298  0.369  0.432
window fit             0.021  0.039  0.073  0.124  0.202  0.299  0.399  0.511
```

Up to n = 32 the mean and the window fit are the same estimate and both sit on the coverage ceiling. The window fit
pulls ahead only once the `A`s cover the input space (n = 64 and 128), and it is still rising at 128.
`down_proj` is the exception at small n: the mean is better there (0.14 against 0.05 at n = 1), which fits the earlier
finding that `A` moved in a shared direction in `down_proj`.

## Result 3: as a working update, 8 LoRAs are enough, if the scale is right

Accuracy of an untrained LoRA `dW = (Ĝ·Aᵀ)·A` with a fresh random `A`, on all 2,000 val questions
(base model 54.9%, trained LoRAs 81.8%, about ±2 points per number):

```
n                                1     2     4     8    16    32    64   128
mean, unbiased scale (3·in/r)  62.4  73.0  78.4  80.6  81.6  82.0  82.3  82.3
mean, norm-matched             63.4  65.7  69.8  73.6  76.2  78.4  79.4  79.9
mean, scale that maximises R²  56.0  57.2  59.8  62.9  66.7  70.8  74.3  76.2
window fit (ridge)             55.6  56.5  58.7  62.3  66.7  70.2  74.0  79.2
mean in classifier's top 16    56.0  57.1  60.0  63.5  67.0  71.5  74.2  76.0
mean in classifier's top 4     55.8  57.1  59.6  62.6  65.2  68.4  71.2  72.9
```

- The mean of 8 LoRAs at the unbiased scale already scores 80.6%, and 16 LoRAs match a trained LoRA. In weight space
  the same estimate is far from `G` (R² is negative at that scale, and only 14% of the input space is covered at n = 8).
- The scale matters more than the estimator. The scale that predicts `B` best shrinks the update, and the ridge fit
  shrinks it too. Both cost accuracy: at n = 128 the ridge fit scores 79.2% and the unbiased mean 82.3%.
- The classifier's directions do not help here either.
- At n = 1 the result depends on the fresh `A`: 59.9% and 65.0% for two draws, and 71.5% with a second `A`.

Control (`recover_g_controls.py`): build `B` from one random `A` and read through a different one, `dW = (Ĝ·A₂ᵀ)·A₁`.
Same size, same output directions, but the input side no longer lines up.

```
n                        1      8    128
coupled   (A₁, A₁)     59.9   80.5   82.3
second A  (A₂, A₂)     71.5   81.7   82.9
decoupled (A₂, A₁)     16.9   45.5   54.5      base 54.9
```

The gain disappears completely. So the early recovery is not just "push along the right output directions": the
input side of `G` is needed. A likely reading, not tested here, is that the part of `G` that matters lies along the
few directions real activations occupy, while the estimation error is spread over all 896 input directions and mostly
misses them.

## Caveats

- One split of the 190 LoRAs; draws at each n are disjoint chunks of the same 128.
- The ridge strength and the "best R²" rescale use 16 extra LoRAs. The unbiased scale uses none.
- R² uses the trained `A` of each LoRA, as in `classify_quadratic.py`.
- The 512 noise samples borrow singular values (not directions) from all 128 pool LoRAs.
- For the two 4864-wide module types the classifier's top directions come from a block power iteration. It was checked
  against a dense eigendecomposition on one module (overlap 1.0000).
- `results.json.gz` holds every per-module number. `fresh_B.pt` (2 GB) was not kept.
