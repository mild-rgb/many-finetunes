# Where the minus sign is decided (comparator circuit, base vs G3 vs G6)

Question: which circuit forms between 3 and 6 training steps that works out "the answer is below zero, so write a `-`",
and how redundant is it? Report: https://claude.ai/artifact/HcN5wHPddzQCuv5GnNjkrh . Full tables: `summary.txt`.

Measure: LD = logit("-") - best digit logit at the answer position (after "The answer is "). "-" is written when LD > 0.

## Answer

1. No comparator forms between 3 and 6 steps. The base model already computes "a < b" and carries it to the answer
   position. Heads, direction and route are the same in base, G3 and G6.
2. What forms is a push toward "-" at the answer position (8.1 of the 10.0 logits gained on negative prompts come from the
   update acting there): many small, low-rank MLP updates in all layers put a mostly fixed vector into the residual stream,
   and MLPs 19-23 turn it into "-" logit. About +7 LD on every prompt, about +6 more when the comparator says "negative".
3. One route and one bottleneck, no backup circuit. Redundancy: several heads share the compare and copy stages, and the
   weight change is fully distributed (any random half at double strength works).

| model | LD neg | LD pos | gap | AUC | "-" on neg | "-" on pos |
| --- | --- | --- | --- | --- | --- | --- |
| base | -18.6 | -25.0 | 6.4 | 0.92 | 0% | 0% |
| G3 | -9.4 | -17.5 | 8.1 | 0.97 | 0% | 0% |
| G6 | +3.9 | -10.5 | 14.4 | 1.00 | 97% | 0% |
| G12 | +6.6 | -5.9 | 12.4 | 1.00 | 100% | 0% |
| G50 | +7.6 | -8.8 | 16.4 | 1.00 | 100% | 0% |

## Circuit (in the base model already)

```
 tokens     what is   3  4  7  1    -    6  3  0  5   ...  The answer is  [ ]
                      a1 a2 a3 a4   op   b1 b2 b3 b4                      answer position

 layers 8-11   COMPARE  a's digits and op --> b's digits   heads 8.7, 9.11, 10.2 (digits); 0.11, 1.9, 4.12 (length)
 layers 12-13  COLLECT  b1 b2 b3 --> b4                    head 12.8
 layer 14      COPY     b4 --> [ ]                         heads 14.13, 14.5, 14.12 (layer 16: weaker second copy)
 layers 15-18  a "negative" feature at [ ]
 layers 19-23  WRITE    MLPs 19, 21, 22 turn it into logit for "-"
```

## Key causal results (G6; same picture in base and G3)

- Block b's digits from a's digits in layers 8-11 only: "-" on 83% of positive prompts (default verdict is "negative").
  Layers 0-3, 4-7 or 12-15 instead: at most 6.5%; all of 0-7: 38%.
- Block b's last digit from b's earlier digits: "-" never written. Head 12.8 alone carries 0.36-0.73 of the gap.
- Block answer position from the operands in layer 14 only: "-" on negatives 98% -> 4.5% (length pairs 100% -> 3.5%).
  Any other single layer 8-21: at least 92.5%. Indirect routes through other tokens: 0-0.11 of the gap.
- Knock out 14.13: 42.5%; 14.13 + 14.5: 7%; all of layer 14: 2.5%. No backup heads appear after knocking out the top 8.
- Same tests on DIGa and LEN pairs (stage `fill`, 2026-12-27, `fill.json`). DIGa agrees with DIGb: layer 14 blocked 2.5%, 14.13 out 52.5%,
  14.13 + 14.5 out 15%, all of layer 14 out 1%, b <- a blocked in layers 8-11 99% of positives. LEN: head 14.5 matters more than 14.13
  (15.5% vs 77.5%), and blocking b <- a in layers 8-11 changes no verdict (all layers: 24.5% of positives, 0.27 of the gap left).
  `fill.json` holds the run in TF32 (as the first run, whose numbers it reproduces) and in full float32: rates move by up to 10 points.
- D = G6 - G3 at the answer position only: G3 goes from 0% to 83%. D everywhere else: 0%. G6 - D at the answer position: 0%.
- MLP part of D alone 81%, attention part alone 0%. No single layer is worth more than 1.2 logits. Top singular direction
  per module 71%, top eight 93%.
- One fixed vector (mean G6 - G3 residual at the answer position) added to G3 at layer 20-23: +10 LD for both classes,
  "-" on 44-55% of negatives, 0% of positives. Random vector of the same size: nothing.
- Direct effect on the "-" logit (neg / pos prompts): MLP 19 base 5.6 / 0.6, G6 5.5 / 1.1 (sign-dependent, unchanged);
  MLP 22 base -0.2 / -0.3, G3 1.3 / 1.1, G6 4.5 / 2.6; MLP 23 base 0.1 / 2.5, G3 6.4 / 5.9, G6 6.6 / 7.2 (sign-blind push,
  complete at 3 steps).

## Inside the compare stage (follow-up, same day)

See `compare_stage.md` (write-up) and `compare_summary.txt` (tables). In short: head 8.7 copies a's digit k onto the next
token, head 9.11 moves it from there to b's digit k and, one place earlier, from a's digit k to b's digit k-1, from where
head 10.2 passes it on. MLPs 9 to 11 at b's digit write an "equal" flag, a "smaller or larger" step and a mod-10 circle
code of the digit difference. The sign uses the step (removing that one direction at the deciding digit removes 54 to 78%
of the LD gap for digits 2 to 4) and not the circle (0 to 3%). Later places are gated off once a place has decided.

## Files

- `../../sign_circuit.py` stage `cmp`, `../../analyze_cmp.py cmp.json cmp_steer.json > compare_summary.txt`; raw json on
  Hugging Face `sign_circuit/` (cmp, cmp_steer, cmp_run1).

- `../../sign_circuit.py` stages `beh probe patch weights follow shift`; `../../run_sign.sh` pod driver;
  `../../summarize_sign.py DIR > summary.txt`.
- Raw json: Hugging Face repo, `sign_circuit/` (beh, probe, patch_dig, patch_len, weights, shift, follow_main,
  follow_len, follow_digk, follow_digk34). Scripts used on the pods: `scripts/sign/`.
- Caveat: `hidden_states[24]` from transformers is after the final norm for this model. Layer-24 rows of the probe and
  patch stages are dropped in the summary, and the logit attribution in the `patch` stage is relative only; the `follow`
  stage has the exact one.
