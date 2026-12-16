# Predictor and analyse on the step-halving LoRAs (2026-12-15/16)

Full report (tables, diagrams, caveats): https://claude.ai/artifact/6kHDfCvMiqqdWgR8g5ELiB
Every table in full: `summary.txt` (made by `python summarize_predictor.py runs/predictor`).

The trick: treat each of the 1,274 LoRAs (3 / 6 / 12 / 25 / 50 steps) as one row of features computed from its
weights, train a simple predictor of a label, open the predictor's matrix, and test what it points at by patching G.

## Result in one picture

```
               one module's update, output side (share of its energy, mean over 168 modules)

 3 steps      format      ########  37%        arithmetic  #           7%
 50 steps     format      ###       13%        arithmetic  #########  41%
                 |                                  |
                 v                                  v
  alone: the model says "The answer is",    alone: G3 goes from 59.6% to 78.9%,
  accuracy stays at the base 55%            negative answers from 4% to 87% right
```

## Findings

1. **Step count from one LoRA's weights** (size divided out, held-out seeds, chance 27.5%): output side dW dW^T 99.9%
   (one module alone 90%); nearest of the five G directions 100%; trained linear ridge 82-89%; A matrices 75-90%
   (cannot tell 3 from 6 steps); input side dW^T dW 77% (one module 33%). Total size alone gives 100%, and so does the
   shape of the spectrum, so reading the step count proves little by itself; the patch tests carry the claims.
2. **Inside the output-side predictor (3 vs 50 steps)**: per module one "growing" direction (6.6% of G3's energy,
   41.2% of G50's, 47% of G50 - G3) and one "shrinking" direction (37.5% of G3, 12.9% of G50).
3. **Patch test** (ADD = G3 + [G50 - G3] inside k directions per module): growing-1 78.9%, top singular direction of
   G50 - G3 77.2%, shrinking-1 59.5%, random 59.6% (G3 59.6%, G50 83.2%). Growing-16 82.3%. Removing growing-1 from G50
   costs 2.5 points, growing-16 costs 16.8 points.
4. **The shrinking direction is the reply format.** Loss of the tokens "The answer is": base 6.86, G3 0.01. Base + only
   the shrinking-1 part of G50: format loss 0.03, accuracy 55.7%. Base + only its growing-1 part: 1.68, 76.4%.
   G3 without its shrinking direction scores 62.3% (G3: 59.6%). G50 without its 16 growing directions: 57.8%,
   negative-answer subtraction 0.8%, format intact.
5. **Two LoRAs are enough**: the predictor fitted on one 3-step and one 50-step LoRA gives a growing direction worth
   76.3-77.0% (nine pairs); 8 per class 78.0%; 32 per class 78.3%; all 78.9%.
6. **Skill among same-step LoRAs** (loss on the 2,000 questions, z-scored within step count): split-half reliability
   0.98 / 0.89 / 0.78 / 0.36 / 0.08 at 3 / 6 / 12 / 25 / 50 steps. Held-out R^2 of the output-side predictor 0.65 at 3
   steps, 0.37 at 6, about 0 from 12 on; linear, input-side and A features 0. "Apparent age" (what the linear step
   predictor reads off a held-out LoRA, minus its true step count) alone gives R^2 0.73 at 3 steps (r = -0.85).
   Opened: G3 moved toward G50 inside the skill predictor's top "good" direction 72.5%, inside its "bad" one 59.3%.
7. **Negative control**: a ridge on per-module doses of the own-step G predicts nothing (R^2 0.02) and fails its patch
   test (its pattern and a shuffled pattern move the loss equally; predicted effect 8 times too large).

## Files

- `summary.txt` all tables; `fit.json` (parts A and B of predictor_fit.py); `matrix.json` (per-module statistics of the
  step predictors' matrices); `skill_matrix.json` (same for the skill predictors); `patch_results.jsonl` (one line per
  patched model, with per-question bits); `readout.json` (top tokens of the directions in layers 16-23);
  `dose_fit.json`; `labels.jsonl` (per-LoRA loss and accuracy, total and by operation); logs.
- On Hugging Face (adapters repo): `predictor/` (these files, plus loss.npy / ok.npy / dose.npy and
  `cache/dir_*.pt`, the direction files), `scripts/predictor/` (scripts as run).
- Code: `arith_sft/predictor.py` (labels, gram, spectrum), `predictor_fit.py` (A, A2, A3, B), `predictor_patch.py`
  (build, base, outdir, readout, parts, fewshot, fmt, skill, dose), `summarize_predictor.py`, `upload_predictor.py`.

## Caveats

- Sufficient, not necessary: removing one direction costs little.
- A direction found from two LoRAs is still filled with the difference of the two full G's.
- The fast accuracy label (one teacher-forced pass) is up to 21 of 2,000 questions low at 3 steps (other spellings of
  the minus sign); loss labels are unaffected and every patch test uses real greedy decoding.
- A seed fixes both the A init and the data order, so the run cannot say which one puts a 3-step LoRA ahead.
- The G's come from separate runs with squeezed schedules, not from checkpoints of one run.
