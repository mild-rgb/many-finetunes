# One sum, followed end to end

`trace.py` follows 2615+4738 through the base model Qwen2.5-0.5B-Instruct, from the tokens to the written digits. It needs only the public model
and a GPU (about 7 minutes on an A40). Output: `../runs/explain/trace.log`. The plain-language walkthrough with toy examples:
https://claude.ai/artifact/338RpGjN5p1fKRR28Pc9JL

New here (the rest repeats `../wires`, `../runs/mlp_trig` and chapters 9 to 12 of `../RESEARCH_STORY.md` on one example):

- **Layer 16 does all the fetching in addition.** One digit of the first number is swapped, only in what one attention layer brings to the position
  that writes the hundreds digit (4+4 digits, about 1,000 sums the model gets right). The written digit follows in .97 (own column) and .94 (next column,
  carry flips) for layer 16, .00 for every other single layer from 8 to 23, and .00 for all layers except 16 together.
- **How the answer position finds its column** (layer 16 attention, larger number first):
  - not by distance: a longer prefill changes nothing;
  - partly by counting: with random digits in place of the ones already written, the right column stays the favourite in most cells, but blurs into
    the column before it (head 16.8, second answer digit: .76 to .48);
  - not by counting alone: after a carried leading 1 the second answer digit still looks at column 1 (.78); in 4-digit answers it looks at column 2.
    What carries this is open.
- **A clean example of the carry fault.** 2661+4738 = 7399 is written as 7400: the tens add to 9 and p(4) for the hundreds is .78. With 2651 it is .15, with 2671 1.00,
  with 2665 (a real carry from the units) .96. So the units digit has some effect at a tie, but not enough.
- **Minus sign.** 2615-4738 is written as 2123. Without the space at the end of the prefill it is -2123. With n22.762 times -3 it is -1123.

The hour (the digit as it forms) is read by a predictor: class means and a shared covariance, fitted on 6,000 other sums per answer digit and layer.
Attention weights and hours in the HOUR and SIGN parts are from single questions. In sums, heads 16.0 and 16.7 read the larger number and 16.8 the smaller.

## Small sums (`small.py`, log `../runs/explain/small.log`)

Every one- and two-digit + and -, base model. `tools.py` holds what the two scripts share.

- Right: 100 of 100 one-digit sums, 7,840 of 8,100 two-digit sums, 54 of 55 and 4,069 of 4,095 differences that are not negative, 0 of 4,050 negative ones.
- **Two-digit sums already show the carry fault.** Of the 87 wrong sums below 100, 86 have a wrong first digit, and the units add to 8, 9 or 10 in 83 (47+43 is
  written as 80, 30+69 as 109).
- Layer 16 is again the only layer that brings operand digits: the written digit follows a swap in .73 to 1.00 of the sums there, .00 in every other layer from 8 to 23.
- A predictor fitted on two-digit sums reads the last digit of the 45 sums 5+5 .. 9+9 at 1.00 from layer 20 on: one-digit sums use the same code.
- In 26+47 and 63-27 the tens digit reads as the digit without the carry after layer 18 (6 and 4) and with it after layer 19 or 20. Single examples.

## The interactive page (`page/`)

Type a sum with + or - and follow it through every known step: tokens, embedding, notice board, attention, clocks, carry, written digit. The page runs a
small copy of the model in the browser, so any sum up to five digits works, and every number on it comes from that run.

- `shrink.py OUT R N STEPS` makes the copy: all 24 layers and 336 heads, the residual stream cut to its top R directions, N neurons per layer (the named ones always),
  fixed start of the prompt stored. It is then fitted to the full model on next-token probabilities, residual stream and attention at once.
- `export.py OUT` fits the readers (linear predictors of the digit, the clock hands, the operator and "is the second number larger", per layer), rounds the weights to 8 bits,
  compares the copy with the full model on 4,000 random sums, and writes `model.bin` and `model.json`.
- `page/first.js OUT` checks the JavaScript engine against the Python one and writes the example that shows while the weights load.
- `page/engine.js` runs the copy in a Web Worker (`mul.c` is its inner loop), `page/app.js` draws, `page/index.html` holds the text.
- The weights are not in git: Hugging Face repo, `explain/page/`.

Copy in use: R 448, N 1024, 9,000 steps (55 M numbers, 58 MB; logs `../runs/explain/page_shrink.log`, `page_export.log`). The page: https://claude.ai/artifact/N5rdRoKUPqic1zinQ6Yn9Z

| same written answer as the full model | share |
|---|---|
| 4,000 random sums | .81 |
| the 2,865 of them that were not in the fitting data | .75 |
| up to 2 digits (mostly in the fitting data) | .95 |
| 3 to 4 digits / 5 digits | .80 / .64 |
| negative answers with the space in the prompt | .59 |

Attention differs by .03 on average (total variation), next-token probabilities by .04. Turning the clock after layer 21 works as in the full model (.81 to .89 exact against .94).
Disagreements are mostly expected where the full model is unsure itself: 47+43 is 90 in the copy (p .86) and 80 in the full model. For exact numbers use `trace.py`.
A first copy (R 320, N 768, 40,000 sums) reached .76: it had memorised its sums (.90 on those, .76 on fresh ones, `diag.py`).
