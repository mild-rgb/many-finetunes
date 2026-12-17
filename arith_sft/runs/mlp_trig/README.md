# Inside the MLPs: do they use trig identities?

Follow-up to `runs/sub_circuit/`, `runs/gen_circuit/` and the compare stage in `runs/sign_circuit/`. Two questions:

1. Do the digit MLPs (16-22) compute the answer digit the way Nanda et al.'s modular-addition network does: take each operand
   digit as waves cos(kx), sin(kx), multiply them inside neurons, and so produce cos(k(x - y)) for the result?
2. In the compare stage (MLPs 9-11 at b's digit), is the step sign(b_k - a_k) computed from the mod-10 circle code?

Model: Qwen2.5-0.5B-Instruct and G50 (base + the mean LoRA update after 50 steps). Run 2026-12-17 on one RTX 4090, 11 minutes,
about $0.35. Full tables: `trig_summary.txt`.

## Method in one paragraph

Fix the two digits that matter (x, y) and average over everything else, so every quantity becomes a 10 x 10 table. Split
each table by its 2D Fourier frequencies on Z10 x Z10, which is a linear regression on wave features (the "predictor and
analyse" step: the fitted coefficients say which waves a neuron relies on):

```
 x-only (k,0)     a function of x alone           |  diff (k,-k)   a function of (x - y) mod 10  = the "circle"
 y-only (0,k)     a function of y alone           |  sum  (k, k)   a function of (x + y) mod 10
 additive = x-only + y-only                        |  parity (5,5)  (-1)^(x+y), the k = 5 wave of both
 other            everything else (64 of the 99 non-constant dimensions)
```

Shares are split-half (two halves of the prompts multiplied), so noise does not count. Causal tests remove one class from
an MLP's output or input per prompt (subtract that class of the cell-mean table, keep the rest of each prompt's activation).

Digit set: 4-digit operands, 4-digit result, the tens digit. x = the tens digit of the larger number (subtraction) or of a
(addition), y = that of the smaller number / of b. 30 prompts per (x, y, borrow) cell, 6,000 per condition.
Compare set: earlier digits tied, x = a_k, y = b_k at b_k, k = 2 and 3, 40 prompts per cell.

## Short answers

- **Yes, the digit circuit multiplies waves, and it does so in a few specific MLPs.** The two digits reach MLPs 16-20 as
  separate signals (86-99% of the gate and up input variance of the top neurons is x-only or y-only). MLP 17 multiplies the k = 5 waves
  (-1)^x and (-1)^y into the parity of the result. MLPs 19 and 20 multiply the k = 1 and k = 2 waves. MLPs 21 and 22 do not
  multiply: they read the circle that 19-20 wrote and pass it to the output.
- **In subtraction the product is literal.** In MLP 20, 64-73% of the top neurons' weight sits in neurons whose gate reads one
  digit and whose up projection reads the other, so the neuron computes silu(gate(x)) x up(y). In 94-96% the output wave has
  the same frequency as the input wave (chance about 0.2-0.3). As in Nanda's network, a product of two waves gives both
  cos(k(x - y)) and cos(k(x + y)): the neurons carry 40% of the wrong-sign term, and it mostly cancels when the neurons are
  summed (MLP 20 output: difference waves 0.33, sum waves 0.05).
- **The output that matters is exactly "separate digits + circle".** Removing the circle from the outputs of MLPs 16-22 drops the
  digit from 0.88 to 0.01 (G50 0.997 to 0.06). Removing everything else except the separate digits and the circle changes
  nothing (0.880 vs 0.881; G50 0.992 vs 0.997). The key frequencies are k = 1, k = 2 and parity; k = 3 and 4 hardly matter.
- **Addition uses the same MLPs and the same frequencies, with the sum instead of the difference.** There the gate and up of
  each neuron both read both digits (no split), and the products land on (x + y) waves.
- **The comparator's step is not computed from the circle.** On digits, sign(b - a) is exactly "separate digits + one direction
  of the circle" (73% / 27%), because [b < a] = (a - b + r) / 10 with r = (b - a) mod 10. MLP 9 writes the circle and the
  step side by side from the two separate digits. MLPs 10 and 11 copy and amplify the step from the step itself: removing
  the eight circle directions that carry no sign leaves 0.83-0.96 of the step they write.
- **New: the minus-sign verdict does not need the step's nonlinear part.** Removing every interaction (circle included) from
  the inputs of MLPs 9-11 leaves the LD gap at 0.88-1.02 of normal, although the step's circle part after layer 11 falls to
  0.07-0.22. Removing the separate-digit part instead drops the gap to 0.30-0.56 (MLPs 10-11) or -0.05 to 0.24 (MLPs 9-11). The
  verdict rides on the magnitudes of a_k and b_k (the 73% additive part of the old "step direction").
- Base and G50 are the same at this level; G50's MLP outputs carry slightly more circle (MLP 21: 0.75 to 0.82).

```
 operand digits                      MLP 17               MLPs 19-20                        MLPs 21-22         logits
 (fetched by the     x, y as    -->  (-1)^x * (-1)^y  ->  wave_k(x) * wave_k(y), k = 1, 2  -->  read the circle  --> digit
  layer 16 heads)    separate        = parity            = cos/sin k(x-y)  (+ k(x+y), which    and sharpen it
                     waves, all 5                          mostly cancels across neurons)
                     frequencies
```

## Part 1: digit MLPs

### Where the circle appears

Share of the (x, y) variance of each MLP's output that is a function of (x - y) mod 10 ("circle"), base, a > b:

| MLP | 16 | 17 | 18 | 19 | 20 | 21 | 22 |
|---|---|---|---|---|---|---|---|
| circle | 0.01 | 0.05 | 0.05 | 0.14 | 0.45 | 0.75 | 0.59 |
| separate digits | 0.98 | 0.93 | 0.89 | 0.73 | 0.43 | 0.16 | 0.27 |
| separate + circle | 0.99 | 0.98 | 0.94 | 0.87 | 0.88 | 0.91 | 0.85 |

G50: circle 0.02 / 0.05 / 0.06 / 0.17 / 0.51 / 0.82 / 0.68. Negative results and addition (with x + y) look the same.
The integer difference x - y (non-modular, the borrow included) adds little on top of the circle (MLP 21: 0.79 vs 0.75).

### Inputs: separate digits, all frequencies

The MLP input at the answer position after layer 16 is 98% additive. Its frequency content: k = 1 0.31, k = 2 0.29, k = 3-5
0.09-0.15 each. So the digits are not Fourier-sparse on the way in (unlike Nanda's network); the model uses k = 1, 2 and 5.

### Neurons (top 100 per layer, weighted by importance)

| layer | gate / up additive | gate and up read different digits | input k = output k | activation diff / (diff + sum) |
|---|---|---|---|---|
| 17 | 0.97 / 0.99 | 0.00 | 0.48 (output mostly parity) | 0.66 |
| 19 | 0.96 / 0.96 | 0.42 | 0.84 | 0.22 |
| 20 | 0.86 / 0.93 | 0.70 | 0.94 | 0.62 |
| 21 | 0.22 / 0.14 | 0.00 | 0.46 | 0.98 |

(base, a > b; G50 and a < b within 0.1 except the layer 19 diff / (diff + sum), which ranges 0.22-0.59; addition: split 0.00 in every layer, diff / (diff + sum) 0.41 in MLP 20 and 0.02 in
MLP 21, i.e. the sum.)

### Causal: what each MLP needs from its input

Remove a class from one MLP's input and measure how much of that MLP's own circle output survives (base, a > b; G50 within 0.05):

| MLP | separate digits | x only | y only | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 (parity) | circle |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 0.21 | 0.27 | 0.26 | 0.98 | 0.98 | 0.99 | 0.99 | 0.26 | 0.84 |
| 19 | 0.23 | 0.27 | 0.26 | 0.78 | 0.61 | 0.97 | 0.94 | 0.85 | 0.80 |
| 20 | 0.31 | 0.33 | 0.31 | 0.71 | 0.67 | 0.99 | 0.97 | 0.95 | 0.71 |
| 21 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.01 |

MLPs 17-20 need both digits, as separate waves, at the frequency they write: a product. MLP 21 needs only the circle.

### Causal: what the digit needs from the MLP outputs

Remove a class from the outputs of MLPs 16-22 together; digit accuracy (no edit: base 0.881 / 0.817 / 0.927 for a > b, a < b,
addition; G50 0.997 / 0.999 / 0.999):

| removed | base a > b | base a < b | base add | G50 a > b | G50 a < b | G50 add |
|---|---|---|---|---|---|---|
| all (x, y) dependence | 0.027 | 0.017 | 0.022 | 0.050 | 0.036 | 0.048 |
| separate digits | 0.133 | 0.120 | 0.100 | 0.158 | 0.150 | 0.101 |
| circle (of x - y; of x + y for add) | 0.007 | 0.003 | 0.006 | 0.057 | 0.044 | 0.039 |
| everything except separate + circle | 0.880 | 0.828 | 0.905 | 0.992 | 0.995 | 0.991 |
| circle wave k = 1 only | 0.327 | 0.306 | 0.352 | 0.337 | 0.311 | 0.384 |
| k = 2 only | 0.487 | 0.432 | 0.500 | 0.515 | 0.520 | 0.554 |
| k = 3 only | 0.814 | 0.736 | 0.848 | 0.982 | 0.983 | 0.971 |
| k = 4 only | 0.819 | 0.745 | 0.861 | 0.982 | 0.980 | 0.974 |
| parity only | 0.437 | 0.408 | 0.635 | 0.384 | 0.434 | 0.682 |

One MLP alone: removing all of MLP 20's (x, y) dependence gives 0.28-0.38 (base and G50, all three conditions); any other single
MLP 0.44-0.96.

### Comparison with Nanda et al. 2023

Same: digits as waves, products inside neurons, output as a function of (x - y) mod 10 at a few frequencies, the wrong-sign
product term cancelling across neurons. Different: (1) it is pretrained, not formed by training on this task, and the same
in base and G50; (2) the input is not sparse: all five frequencies are present and the model uses 1, 2 and 5; (3) in
subtraction the product is explicit, the gate reading one digit and up the other (SwiGLU), rather than the ReLU of a sum;
(4) it is split over layers: parity in MLP 17, k = 1 and 2 in MLPs 19-20, then MLPs 21-22 clean up; (5) the separate
digits are also needed in the output (removing them: 0.10-0.16), for a reason not traced here.

## Part 2: the compare stage

Templates on the 10 x 10 grid of (a_k, b_k):

| template | separate digits | circle | other |
|---|---|---|---|
| sign(b - a), the step | 0.733 | 0.267 | 0 |
| a == b | 0 | 1 | 0 |
| (b - a) mod 10 | 0 | 1 | 0 |

So "step" and "circle" are not two separate codes: the step is the two digits' magnitudes plus one direction inside the circle.

Remove a class from the inputs of MLPs at b_k (base k = 2; base k = 3 and G50 agree on every step ratio within 0.1, LD gaps below). Step = the step's circle
part written by each MLP or in the residual after layer 11, as a ratio to no edit. LD gap = mean LD (b_k > a_k) minus mean
LD (b_k < a_k) at the answer position, as a ratio:

| inputs of | removed | step by MLP 9 | MLP 10 | MLP 11 | residual after 11 | LD gap |
|---|---|---|---|---|---|---|
| 9 | separate digits | 0.02 | 0.02 | 0.04 | 0.06 | 0.87 |
| 9 | circle | 0.93 | 0.97 | 0.99 | 0.98 | 1.00 |
| 10, 11 | whole circle | | 0.02 | -0.12 | 0.39 | 1.02 |
| 10, 11 | circle except the step direction (8 dims) | | 0.92 | 0.84 | 0.88 | 1.05 |
| 10, 11 | 9 random interaction dims | | 0.95 | 0.93 | 0.96 | 1.00 |
| 10, 11 | separate digits | | 1.01 | 1.03 | 1.02 | 0.56 |
| 9, 10, 11 | all interaction | 0.81 | -0.16 | -0.30 | 0.20 | 0.99 |
| 9, 10, 11 | separate digits | 0.02 | 0.02 | -0.01 | 0.00 | 0.24 |

Other cases, LD gap when the separate digits are removed from MLPs 10-11: base k = 3 0.43, G50 0.32 / 0.30; from MLPs 9-11: 0.06,
-0.03, -0.05. All interaction removed from MLPs 9-11: 1.02, 0.88, 0.91.

Reading: MLP 9 makes the step and the circle together from the two separate digits. MLPs 10-11 keep the step going by
reading the step, not the rest of the circle. The verdict at the answer position does not need the step's circle part
at all; it needs what MLPs 9-11 do with the separate digits. This revises the earlier "step" story: the step direction
found before was 73% this additive part.

## Limits

- One place (the tens digit) and 4-digit operands; cells average over the other digits. How the borrow / carry bit enters
  was not traced (tables are kept per borrow value).
- The trig reading rests on Fourier shares, gate / up splits and input-frequency ablations. Explicit cos x cos formulas were not
  fitted neuron by neuron.
- The additive output part of the digit MLPs (needed: 0.10-0.16 without it) was not explained.
- Compare stage: the downstream reader of the additive part (head 12.8 and the copy in layer 14) was not re-tested here.

## Files

- `trig_summary.txt`: every table (section 1 digit MLPs, 2 compare stage, 3 digest).
- `trig_cmp.json` here; `trig_dig.json` (3.7 MB) on Hugging Face under `mlp_trig/`.
- Code: `arith_sft/mlp_trig.py` (stages dig, cmp; imports sign_circuit.py), `arith_sft/analyze_trig.py`.
  Pod: `SC_SCRIPT=mlp_trig.py SC_PATH=mlp_trig SC_G=3,6,50 SC_TF32=1 bash run_sign.sh run dig cmp`.
