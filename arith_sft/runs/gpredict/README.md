# Can the earlier G's predict a later G? (G50 from G3..G25, then G200 from G3..G50)

Run 2026-12-21. `G_s` is the plain mean of the weight updates (alpha/r · B·A) of about 200 LoRAs trained for `s` steps, added to
Qwen2.5-0.5B-Instruct as a full-rank update at scale 1. Full tables: `summary.txt`. Code: `g_predict.py` (pod), `g_predict_fit.py`
(fits, numpy only), `run_gpredict.sh` (pod driver), `summarize_gpredict.py`.

## Short answer

The path of G through weight space is smooth enough to forecast one doubling ahead in the weight-space sense, and not at all in the
functional sense. For G200 the forecast is poor in both senses, because between 50 and 200 steps training turns away from its old heading.

|                                              | cosine with the real G | accuracy (2,000 val) | loss  |
|----------------------------------------------|------------------------|----------------------|-------|
| **G50**, real                                | 1                      | 83.2                 | 0.683 |
| baseline "G50 = G25"                         | 0.957                  | 81.2                 | 0.746 |
| best predictor from G3..G25                  | 0.983                  | 80.7                 | 0.820 |
| **G200**, real (trained, 200 LoRAs)          | 1                      | **85.3**             | 0.553 |
| baseline "G200 = G50"                        | 0.836                  | 83.2                 | 0.683 |
| prediction chosen beforehand, 3·G50 − 2·G25  | 0.848                  | 82.0                 | 0.737 |
| best possible mix of G3..G50 (fitted on G200)| 0.870                  | 77.8                 | 0.964 |

So a predictor of G50 exists and it is clearly better than "nothing changes" as a matrix (it removes 67% of the squared distance
between G25 and G50), but the model it gives answers no better than G25. The predicted G200 is slightly closer to the trained G200
than G50 is (19% of the squared distance removed), and answers worse than G50.

```
                                              . prediction made before training G200  (3·G50 − 2·G25)
                                           .      cosine with real G200 0.85, accuracy 82.0
                                        .
 G3 ---> G6 ---> G12 ---> G25 ---> G50
 59.6    74.2    77.8     81.2     83.2 \
                                         \      the real step 50 -> 200 has cosine 0.48 with the step 25 -> 50
                                          \     and only 32% of it lies in the span of ALL earlier G's
                                           v
                                          G200 (trained)   accuracy 85.3

 turn between one step and the next (cosine):   0.93      0.87      0.72      0.48
 size |G| relative to G50:               0.25    0.35    0.54     0.79     1.00           1.67
```

## What was done

1. **Predictors.** "Autoregressive over doublings": next G = sum of coefficients × the last p G's, fitted by least squares on the
   earlier transitions (6→12, 12→25, ...), with coefficients shared globally, per layer type, per layer or per module, and optionally
   separate coefficients inside the top-k output directions of each module. Plus fixed rules: "no change", straight line in log(steps)
   (2·new − old), parabola, and a momentum rule whose momentum decays as it did in the past. Every inner product is taken between an
   even-seed mean and an odd-seed mean, so averaging noise does not inflate the scores.
2. **Test on G50** (fit on targets up to G25, predict G50), also from G3, G6, G12 only (two doublings ahead, the same distance as 50→200).
3. **Prediction of G200** fixed before any 200-step LoRA was looked at: the rule with the best two-doublings-ahead score among the
   unbiased (scalar) predictors, which is the straight line in log(steps): G200 = 3·G50 − 2·G25.
4. **Trained G200**: 200 LoRAs at 200 steps (same seeds, same first 50 batches as the 50-step LoRAs, fresh examples after that),
   three RTX 5090 pods. Mean cosine of the 200-LoRA mean with the true G200: 0.92 (rho 35.2).
5. **Comparison** in weight space and by accuracy, on val (2,000), test (1,600), test_ood (400) and the new harder set (4,625).

## Results

**The measured G's** (val, base 54.9):

| steps | LoRAs | size / G50 | accuracy | loss  | one LoRA alone |
|-------|-------|-----------|----------|-------|----------------|
| 3     | 350   | 0.25      | 59.6     | 2.631 |                |
| 6     | 294   | 0.35      | 74.2     | 1.087 |                |
| 12    | 231   | 0.54      | 77.8     | 0.885 |                |
| 25    | 199   | 0.79      | 81.2     | 0.746 |                |
| 50    | 200   | 1.00      | 83.2     | 0.683 | 81.8 (8 LoRAs) |
| 200   | 200   | 1.67      | 85.3     | 0.553 | 84.9 (8 LoRAs) |

G200 gains over G50 mostly on division (75.4 → 79.8), addition (93.4 → 95.1) and subtraction; multiplication barely moves (70.5 → 70.9).

**G50 from G3..G25.** cosine / share of the squared error removed / accuracy:
no change 0.957 / 0 / 81.2; straight line 0.975 / 0.49 / 81.2; decaying momentum 0.973 / 0.52 / 81.6; best fitted (3 past G's)
0.983 / 0.67 / 80.7; best possible mix of the four G's (fitted on G50 itself) 0.985 / 0.74 / 80.5. Real G50: 83.2.
From G3, G6, G12 only: straight line 0.902 / 0.46 / 78.0 against "no change" 0.872 / 0 / 77.8.

**G200 from G3..G50** against the trained G200:

| prediction                               | cosine | error removed | size / real | accuracy | loss  |
|------------------------------------------|--------|---------------|-------------|----------|-------|
| no change (G50)                          | 0.836  | 0             | 0.60        | 83.2     | 0.683 |
| straight line, 3·G50 − 2·G25 (chosen)    | 0.848  | 0.19          | 0.94        | 82.0     | 0.737 |
| decaying momentum, G50 + 0.45 (G50 − G25)| 0.848  | 0.12          | 0.67        | 83.2     | 0.680 |
| fitted, 2 past G's rolled twice          | 0.783  | −0.14         | 0.92        | 77.8     | 0.995 |
| fitted, 3 past G's rolled twice          | 0.755  | −0.21         | 0.74        | 59.8     | 2.817 |
| best G50 + m (G50 − G25), m = 1.42 (hindsight) | 0.852 | 0.23      | 0.83        | 82.8     | 0.706 |
| best mix of all five G's (hindsight)     | 0.870  | 0.32          | 0.87        | 77.8     | 0.964 |

The flexible predictors that did best on G50 do worst on G200: their large alternating coefficients blow up when applied twice.

**Other question sets** (accuracy; the same picture everywhere: the trained G200 is ahead of G50, the predicted G200 is not):

| set                         | base | G25  | G50  | trained G200 | predicted G200 (3·G50 − 2·G25) | G50 + 0.45 (G50 − G25) |
|-----------------------------|------|------|------|--------------|--------------------------------|------------------------|
| val (2,000)                 | 54.9 | 81.2 | 83.2 | 85.3         | 82.0                           | 83.2                   |
| test (1,600)                | 50.8 | 74.1 | 75.0 | 78.5         | 74.9                           | 75.3                   |
| test_ood (400)              |  9.2 | 41.0 | 43.2 | 44.5         | 41.8                           | 44.0                   |
| harder set (4,625)          | 10.7 | 37.1 | 39.6 | 42.0         | 36.6                           | 39.7                   |
| - in_range_hard             | 15.0 | 30.2 | 32.6 | 38.9         | 31.3                           | 32.3                   |
| - longer (6-8 digits)       |  9.9 | 42.7 | 44.0 | 43.7         | 40.2                           | 43.4                   |
| - longer_hard               |  1.3 | 14.2 | 19.5 | 24.3         | 16.0                           | 21.6                   |
| - new_form                  | 16.8 | 54.8 | 59.6 | 63.0         | 57.0                           | 61.4                   |
| harder set, extra (1,000)   | 20.3 | 32.8 | 34.9 | 40.9         | 35.2                           | 35.0                   |

On the harder set (`hard.jsonl`, 37 levels of 125; built in the thread "Make harder arithmetic problems for G200") the trained G200
gets 304 questions that G50 misses and loses 193 that G50 gets; the two halves of G200 disagree with each other on only 65.
Its gains are on carry and borrow chains and cancelling operands inside the trained range (5d−5d borrow-chain neg 39 → 63) and on
division; it does NOT gain on plain longer operands (7d−7d neg 68 → 54, 8d+8d 48 → 44). Per-level tables: `summary.txt` here and
`../hard_eval/scores_by_level.txt`.

## Why the forecasts do not help the model

- **The accuracy gain is in the part of the step that cannot be forecast.** Split the real step G50 → G200 into the part along the
  old trend (G50 − G25) and the rest. G50 + trend part only: 82.8 (below G50). G50 + the rest only: 84.5. Both: 85.3.
  The same split for G25 → G50: trend part only 81.6 (with momentum 0.84 where the exact fit is 0.81), rest only 82.2, both 83.2 (G25: 81.2).
- **It is not noise.** A prediction is a combination of means, so it carries slightly more averaging noise (noise/signal 0.23 to 0.38
  against 0.23 for a plain mean). Adding 26 times more noise to G50 or G200 on purpose costs under 1 point; cutting G200 to rank 16 costs 0.7.
- **Size and direction both matter.** G200 shrunk to the size of G50: 83.5. G50 blown up to the size of G200: 81.8.
- **Between G50 and G200 the straight line is good.** G50 + t (G200 − G50): 83.8, 84.4, 84.6, 85.3 at t = 0.25, 0.5, 0.75, 1, and 85.5 at t = 1.5.
  So once both ends are known, interpolation works; extrapolating from the past does not.
- **Per layer type**, cosine of G50 with G200 is lowest for v (0.76), down (0.78) and o (0.80), highest for gate and up (0.86);
  the attention matrices grow most (× 1.83 to 1.93 against × 1.62 for gate and up).

## "Predictor and analyse"

Opening the fitted predictors: they are "newest G plus momentum × the last step", and the fitted momentum falls with every doubling
(1.54 → 1.19 → 0.81 for the steps ending at 12, 25, 50). The predictor therefore relies on one thing, the previous heading. The real
50 → 200 step keeps only 0.48 cosine with that heading, so the thing the predictor relies on is what stops being true.
Predictors with separate coefficients for the top directions of each module looked much better on paper (cosine 0.968 two doublings
ahead) and gave 18.9% accuracy: the even/odd noise correction is biased when the directions are chosen from the same data, so those
scores were discarded and only scalar predictors were allowed for the G200 forecast.

## Caveats

- 50 → 200 is two doublings with nothing measured at 100 steps, and the 200-step runs see fresh examples after step 50 with a
  learning-rate schedule stretched over 200 steps. Each G comes from separate runs, not from checkpoints of one run.
- Six points on a path are few. "Not predictable" here means: not by linear rules over the previous G's.
- Accuracy differences under about 1 point on 2,000 questions are within sampling error (the two halves of G200 give 85.1 and 85.3).

## Files

- HF `mild-rgb/qwen2.5-0.5b-arith-lora`: `steps200/lora_00..lora_199/` (the 200-step adapters), `gpredict/G_steps200.safetensors` and
  `gpredict/Gpred_steps200.safetensors` (trained and predicted G200, same format as `halving/eval/G_stepsXX.safetensors`: fp16 / RMS,
  scales in the `*_scales*.json` beside them), `gpredict/results.jsonl` (per-question bits for every model), `gpredict/pstats_*.json`,
  `gpredict/modestats_*.json`, `gpredict/fit_table.txt`, `gpredict/evalset_{hard,test,ood}/results.jsonl`, scripts in `scripts/gpredict/`.
- Here: `summary.txt` (every table), `fit_table.txt` (all fitted predictors and their weights).
