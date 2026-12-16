# Subtraction at other operand lengths, and addition

Follow-up to `runs/sub_circuit/` (4-digit minus 4-digit). Two questions:

1. Do the subtraction findings hold for other operand lengths (2 to 8 digits, mixed lengths, results shorter than the operands)?
2. How does the model add: same mechanisms, same place, in the base model or added by training?

Model: Qwen2.5-0.5B-Instruct (24 layers, 14 heads). G6, G50 = base + the mean LoRA update after 6 / 50 training steps.
The LoRAs were trained on operands of 1 to 5 digits, so 6 to 8 digits were never seen in training.
Run 2026-12-16 on RunPod (RTX 5090 + RTX 4090, about 30 minutes, $1.15). Full tables: `gen_summary.txt`.

Notation: places are counted from the right (p0 = units). P = the position that writes the answer digit of place p.
The answer is teacher-forced. "share" = part of the logit gap between two candidate digits that moves under a patch.
Heads are written layer.head.

## Short answers

- **Other lengths: the same circuit, at every length tested.** The same four layer 16 heads fetch the operand digits in one hop,
  MLP 16 computes the borrow, MLP 20 is the largest step for the digit, and head 14.13 copies "which number is larger" to
  every answer position. Head maps of base and G50 correlate at 0.994 (median over 110 conditions).
- **The base model breaks on long negative results because its comparator breaks.** The sign verdict has AUC 0.96 up to
  5 digits and 0.81 / 0.77 / 0.70 at 6 / 7 / 8 digits. With a wrong verdict the layer 16 heads read the operands in the wrong
  order, and digit accuracy on negative results falls from 0.67 (5 digits) to 0.33, 0.28, 0.21.
  Training repairs the comparator at lengths it never saw (G50: AUC 1.000 at 8 digits).
  Tested directly: a correct verdict placed on one token (b's units digit) lifts the base model's 7-digit negative digits
  from 0.285 to 0.807 (G50: 0.900), and a wrong verdict collapses them to about 0.09 in both base and G50.
- **Addition uses the same digit circuit.** Same layer 16 heads, same one hop, carry in MLPs 16 and 17, digit in MLPs 17-22
  in the same mod-10 code (parity first). It is in the base model; training sharpens it, again through changes on the
  prompt tokens.
- **Addition reuses the comparator's bus, not its verdict.** The operator (+ or -) is never read directly by the answer
  positions. b's digits read it, b's units digit holds it, and head 14.13 copies it to the answer positions, on the same
  route as "which number is larger". The extra leading digit of a sum (9000+2000 = 11000) is not a comparator decision:
  the digit circuit computes it as an ordinary carry.

```
 what is  a3 a2 a1 a0  [+ or -]  b3 b2 b1 b0   ...  The answer is   [-]  c3  c2  c1  c0
                          |       |
                          +------>+   layers 8-11: b's digits read a's digits and the operator
                                  |   (which number is larger; which operation)
                                  v
                           b0, the units digit of b, holds both (layer 12)
                                  |
                                  |   layer 14, head 14.13: copied to EVERY answer position
                                  v
          "a is larger / b is larger"   and   "add / subtract"
                                  |
                                  v
   layer 16, at the position that writes the digit of place p (one hop from the operand tokens):
       16.11 (+16.7, 16.0)   digit p    of the larger number     \  the digit
       16.8                  digit p    of the smaller number    /
       16.6                  digit p-1  of the larger number     \  borrow (subtraction)
       16.10                 digit p-1  of the smaller number    /  or carry (addition)
                                  |
       MLP 16 (+17 for addition): borrow / carry        MLPs 17-22 (20 largest): the digit, in a mod-10 code
```

## Part 1. Subtraction at other lengths

### Accuracy (teacher-forced, 1,200 prompts per set)

Mean accuracy per answer digit, positive / negative results:

| operands | base | G6 | G50 | G50 exact match |
|---|---|---|---|---|
| 3 - 3 | 0.950 / 0.808 | 0.971 / 0.955 | 0.993 / 0.982 | 0.983 / 0.953 |
| 4 - 4 | 0.922 / 0.796 | 0.957 / 0.909 | 0.989 / 0.975 | 0.963 / 0.913 |
| 5 - 5 | 0.798 / 0.673 | 0.924 / 0.872 | 0.979 / 0.961 | 0.913 / 0.828 |
| 6 - 6 | 0.781 / 0.331 | 0.858 / 0.801 | 0.976 / 0.953 | 0.873 / 0.773 |
| 7 - 7 | 0.741 / 0.281 | 0.818 / 0.638 | 0.957 / 0.926 | 0.755 / 0.643 |
| 8 - 8 | 0.756 / 0.209 | 0.772 / 0.641 | 0.933 / 0.843 | 0.637 / 0.382 |
| 5 - 3, 3 - 5 | 0.885 / 0.705 | 0.932 / 0.925 | 0.964 / 0.964 | 0.836 / 0.829 |
| 7 - 4, 4 - 7 | 0.703 / 0.614 | 0.852 / 0.642 | 0.925 / 0.815 | 0.570 / 0.253 |
| 4 - 4, shorter result | 0.794 / 0.675 | 0.725 / 0.620 | 0.947 / 0.848 | 0.897 / 0.635 |
| 5 - 5, shorter result | 0.549 / 0.486 | 0.491 / 0.410 | 0.889 / 0.702 | 0.697 / 0.322 |
| 6 - 6, shorter result | 0.538 / 0.361 | 0.378 / 0.340 | 0.777 / 0.605 | 0.397 / 0.200 |

"Shorter result" = the operands share leading digits (52318 - 52107). Exact match also needs the model to stop after the
last digit. Long borrows (through tied places) stay weak at every length (G50, 6 - 6: 0.99 with no tied place, 0.86 with one,
0.62 with two or more).

- G50 generalises to 6 to 8 digits it never trained on: 0.93 to 0.98 per digit for positive results.
- The hard cases for every model are results shorter than the operands, and a short number minus a long one.
- The base model loses count on long numbers: after the last digit of a 7-digit result it stops only 41% of the time
  (99% at 3 digits, G50 100%).

### The same heads, at every length

Patching on pairs of prompts that differ in one operand digit (64 pairs per condition; 3-3, 5-5, 6-6, 7-7, 5-3, 3-5,
shorter results), G50, share of the logit gap:

| what changes | arrives at P in one hop | head | MLP |
|---|---|---|---|
| digit p of the larger number | 0.96 - 0.98 | 16.11, 16.7, 16.0 | 20: 0.69 - 0.77 |
| digit p of the smaller number | 0.92 - 0.97 | 16.8: 0.92 - 0.97 | 20: 0.75 - 0.84 |
| digit p-1 of the larger number (borrow) | 0.85 - 1.00 | 16.6: 0.88 - 1.01 | 16: 0.90 - 0.94 |
| digit p-1 of the smaller number (borrow) | 0.85 - 1.00 | 16.10: 0.85 - 1.01 | 16: 0.91 - 0.97 |
| first digit, flipping which number is larger (5-5) | 0.00 | 14.13: 0.61 - 1.19 | 15, 20 |

The roles swap between a and b when the result is negative, as at 4 digits. The sign pairs at 5 digits repeat the 4-digit
result: nothing is read from the first digits directly, the effect arrives through b's units digit (0.92 - 1.18) and head 14.13.
The base model gives the same table (same heads, shares within about 0.15) wherever it still subtracts correctly.
The ranges leave out the two places that lie above the end of the shorter number (see the end of this part).

Attention from P, averaged over places (600 prompts per set). "Right" = on the digit the head should read:

| | 3 | 4 | 5 | 6 | 7 | 8 digits |
|---|---|---|---|---|---|---|
| base, positive, 16.11 right | 0.86 | 0.82 | 0.75 | 0.72 | 0.71 | 0.70 |
| base, positive, 16.11 one place too high | 0.02 | 0.04 | 0.12 | 0.12 | 0.17 | 0.19 |
| base, negative, 16.8 right | 0.62 | 0.67 | 0.51 | 0.23 | 0.19 | 0.15 |
| base, negative, 16.8 on the other operand | 0.06 | 0.04 | 0.15 | 0.45 | 0.47 | 0.50 |
| G50, negative, 16.8 right | 0.91 | 0.89 | 0.86 | 0.82 | 0.78 | 0.72 |
| G50, negative, 16.8 on the other operand | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.00 |

Two things go wrong as numbers get longer. Attention slips to the neighbouring place (all models, mild). And in the base
model the swap for negative results stops happening from 6 digits on.

### Why the base model fails on long negative results

LD = logit of "-" minus the best digit logit at the first answer position. AUC of negative against positive results:

| operands | base | G3 | G6 | G12 | G50 |
|---|---|---|---|---|---|
| 2 to 5 digits | 0.93 - 0.96 | 0.97 - 1.00 | 1.00 | 1.00 | 1.00 |
| 6 - 6 | 0.806 | 0.948 | 0.998 | 1.000 | 1.000 |
| 7 - 7 | 0.770 | 0.909 | 0.982 | 0.999 | 1.000 |
| 8 - 8 | 0.704 | 0.903 | 0.985 | 0.998 | 1.000 |
| 5 - 5, shorter result | 0.856 | 0.950 | 0.986 | 0.985 | 0.999 |
| 6 - 6, shorter result | 0.799 | 0.884 | 0.961 | 0.981 | 0.994 |

So the comparator itself is unreliable in the base model beyond 5 digits. Three measurements tie the digit errors to it:
the layer 16 heads read the operands in the wrong order (table above); of the wrong digits, 0.16, 0.24 and 0.36 at 6, 7 and
8 digits are exactly the digit that the other order (a - b computed as if a were larger) would give, against about 0.12 for
positive results; and adding G50 - base on the
prompt tokens alone lifts the 7-digit negative digits from 0.21 - 0.43 to 0.86 - 0.96 (layers 0-7 alone: 0.75 - 0.91),
while adding it on the answer positions alone leaves them at 0.20 - 0.45.

### Direct test: a correct verdict repairs the base model's digits

The three measurements above are indirect, so the link was tested directly (stage `transplant`, 500 prompts per sign and
length, answer teacher-forced). The verdict sits on b's units digit before head 14.13 copies it, so the intervention is
made there, in the residual at the input of layer 14, on the same prompt.

```
            a's digits   -   b's digits ... b0        The answer is  -  c6 c5 ... c0
                                            |                           ^
 base model runs normally,                  |  layer 14 (head 14.13)    |
 except at this one token:  ----------->  [b0]  ---------------------> layer 16 heads choose
 its verdict is replaced                                                which operand is "larger"
```

Digit accuracy of the base model on negative results:

| what is done to the base model | 4-4 | 5-5 | 6-6 | 7-7 | 8-8 |
|---|---|---|---|---|---|
| nothing | 0.807 | 0.672 | 0.339 | 0.285 | 0.211 |
| G50's residual at b's units digit (one token) | 0.869 | 0.832 | 0.819 | 0.807 | 0.741 |
| control: G50's residual at b's first digit | 0.822 | 0.686 | 0.339 | 0.283 | 0.211 |
| own verdict direction at b's units digit set to "negative" (no G50 involved) | 0.801 | 0.743 | 0.676 | 0.667 | 0.599 |
| control: the same shift along a random direction | 0.802 | 0.678 | 0.355 | 0.293 | 0.215 |
| own verdict direction set to "positive" (the wrong verdict) | 0.122 | 0.107 | 0.091 | 0.097 | 0.096 |
| G50's attention layer 14 output at the answer positions | 0.862 | 0.862 | 0.811 | 0.750 | 0.711 |
| G50's head 14.13 output at the answer positions | 0.838 | 0.823 | 0.772 | 0.754 | 0.732 |
| G50's residual at all digits of b | 0.913 | 0.891 | 0.851 | 0.804 | 0.755 |
| G50's residual at all digits of a and the operator | 0.833 | 0.730 | 0.450 | 0.390 | 0.306 |
| G50's residual at all prompt tokens | 0.946 | 0.928 | 0.899 | 0.866 | 0.824 |
| G50 itself | 0.972 | 0.966 | 0.956 | 0.900 | 0.843 |

The "verdict direction" is one direction in the residual at b's units digit: the mean of negative minus the mean of
positive 5-digit prompts, taken from the base model itself (cosine 0.945 with G50's). Steering sets the projection on it
to the class mean and leaves everything else as the base model computed it.

- **Sufficient.** One token with a correct verdict lifts 7-digit negative digits from 0.285 to 0.807 (G50: 0.900), 85% of
  the way from base to G50 at 7 digits and 84% at 8. The sign verdict at the first answer position follows (AUC 0.770 to
  0.988 at 7 digits; LD itself stays below zero, so the base model still does not write the "-"). A control token
  (b's first digit) does nothing.
- **It is the verdict, not other content of G50.** Moving only the base model's own verdict direction gives 0.667 at
  7 digits (62% of the way); a random direction moved by the same amount gives 0.293.
- **Necessary.** Setting the verdict direction to the wrong class collapses the digits to about 0.09 to 0.12 at every
  length, also at 4 digits where the base model is otherwise fine, and also in G50 (0.972 to 0.095 at 4 digits, 0.900 to
  0.085 at 7). In G50, 0.54 to 0.68 of the wrong digits are then exactly the digits of the other order.
- **Same route.** Giving the base model only G50's head 14.13 output at the answer positions gives 0.754 at 7 digits.
- **Dose-response inside the base model.** Splitting its negative prompts into thirds by its own LD, digit accuracy rises
  with the verdict: 0.193 / 0.325 / 0.509 at 6 digits, 0.171 / 0.295 / 0.388 at 7, 0.144 / 0.168 / 0.322 at 8.

What is left over: a correct verdict takes the base model to 0.81 at 7 digits, G50's whole prompt state to 0.87, G50 has
0.90. So most of the training gain on long negative results is the repaired verdict, and a smaller part is something else
(positive results also improve with the one-token transplant, 0.723 to 0.871 at 7 digits, so that token carries more than
the sign). The reverse transplant (base's b units digit into G50) drops G50 to 0.12 at 7 digits, but it also damages
positive results at 4 and 5 digits where the base verdict is right, so it is not a clean test and is not used as evidence.

### Where the picture changes

- Shorter results: attention sits one place too high for 0.27 - 0.33 of the mass in the base model (positive results) and
  0.10 - 0.28 in G50.
  When leading digits cancel, the model is unsure which place the first answer digit belongs to.
- Mixed lengths, at the place just above the end of the shorter number: the borrow no longer comes through 16.10. Head 16.8
  carries 0.44 - 0.47 and the comparator route (14.13) 0.17 - 0.24.

## Part 2. Addition

### Accuracy (teacher-forced, 1,200 prompts per set)

| operands | base exact | G6 exact | G50 exact | base per digit | G50 per digit |
|---|---|---|---|---|---|
| 3 + 3 | 0.875 | 0.941 | 0.953 | 0.968 | 0.988 |
| 4 + 4 | 0.703 | 0.866 | 0.924 | 0.927 | 0.984 |
| 5 + 5 | 0.407 | 0.808 | 0.878 | 0.849 | 0.979 |
| 6 + 6 | 0.212 | 0.734 | 0.838 | 0.772 | 0.976 |
| 7 + 7 | 0.083 | 0.527 | 0.766 | 0.740 | 0.967 |
| 8 + 8 | 0.050 | 0.207 | 0.520 | 0.708 | 0.930 |
| 5 + 3 / 3 + 5 | 0.495 / 0.250 | 0.713 / 0.724 | 0.865 / 0.847 | | |
| 7 + 4 / 4 + 7 | 0.109 / 0.015 | 0.284 / 0.039 | 0.619 / 0.192 | | |

Errors are missed or extra carries. Carry chains are the weak spot, as long borrows are for subtraction: 4 + 4 in G50 is
1.00 with no chain, 0.80 when the carry passes through one place whose digits sum to 9, 0.76 through two or more
(base 0.94 / 0.66 / 0.49).

### The digit and the carry

Patching, 4 + 4 at every place, and 3 + 3, 5 + 5, 6 + 6, 5 + 3, 3 + 5 (G50; in the base model the one-hop shares and
the MLP shares are within about 0.1, and the split between the heads differs by up to 0.25):

| what changes | arrives at P in one hop, layer 16 | heads | MLPs |
|---|---|---|---|
| digit p of a | 0.87 - 0.98 | 16.11: 0.30 - 0.59, 16.8: 0.21 - 0.34 | 20: 0.63 - 0.75, 16: 0.47 - 0.67 |
| digit p of b | 0.92 - 0.98 | 16.8: 0.20 - 0.49, 16.7: 0.14 - 0.21 | 20: 0.69 - 0.78, 16: 0.54 - 0.65 |
| digit p-1 of a or b (carry) | 0.97 - 1.00 | 16.6 and 16.10, about half each | 16: 0.69 - 0.76, 17: 0.61 - 0.72 |
| first digit, flipping the extra leading digit | 0.67 - 0.87 | 16.11, 16.8, 16.7; 14.13 only 0.04 - 0.15 | 20: 0.76 - 0.85 |

The head and MLP ranges are for operands of equal length.

The operand digit stays on its own token up to layer 15 and is at P after layer 16, as in subtraction.

The heads keep their subtraction roles, "larger number" and "smaller number", although addition does not need them.
Attention in G50, 4 + 4:

| | 16.11 | 16.8 | 16.6 | 16.10 | 16.7, 16.0 |
|---|---|---|---|---|---|
| a > b | a's digit p 0.91 | b's digit p 0.83 | a's digit p-1 0.91 | b's digit p-1 0.72 | 16.0 on a 0.94, 16.7 on b 0.44 |
| a < b | a's digit p 0.68 | a's digit p 0.85 | b's digit p-1 0.96 | a's digit p-1 0.79 | both on b's digit p 0.90 |

16.8, 16.6 and 16.10 swap with the verdict exactly as in subtraction. 16.11 stays on a, and 16.7 and 16.0 cover b. With
operands of different lengths the roles follow the longer number (patching shares for 5 + 3 and 3 + 5: 16.6 carries the longer
number's lower digit 0.96 - 0.98, 16.10 the shorter number's 1.00 - 1.01, 16.8 the shorter number's digit p 0.93 - 0.97). The base model swaps less (16.8 on a's digit when a < b: 0.38 at
4 digits, 0.17 at 6).

A carry through a place whose digits sum to 9 has a small logit gap (1 to 2 against 15 to 19 for a plain carry) and up to half
of it comes through b's digits and head 14.13 (0.22), the same pattern as a borrow through a tied place.

### The extra leading digit is a carry, not a verdict

Whether a sum gets an extra digit is the nearest thing addition has to the minus sign: a decision about the whole number
taken at the first answer position. It does not use the comparator. The first answer position reads the two leading digits
directly in layer 16 (0.67 - 0.87; attention layer 16 as a whole 0.92 - 0.96, layer 14 0.10 - 0.19) with the ordinary digit
heads, and MLP 20 writes the "1". Head 14.13 contributes 0.04 - 0.15.

### How the answer positions know the operation

Pairs that differ only in the operator (a > b, 4-digit results on both sides):

- The answer positions never read the operator token: 0.00 - 0.02 in G50, at most 0.08 in the base model.
- b's digits read it: cutting that off removes 0.97 - 1.02 of the effect.
- In G50 the operator's identity is on its own token up to layer 7 and on b's digits from layer 8 or 9, most of it on the
  units digit (0.47 - 1.07 just before layer 14), none on b's first digit.
- It reaches the answer position in attention layer 14 (0.80 - 1.31; no other layer reads the operands for it). The copy is
  spread over the layer 14 heads; 14.13 is the largest (0.55 - 0.71 for an addition prompt at the hundreds digit, 0.06 - 0.24
  elsewhere). MLP 15 then carries 0.48 - 1.06.
- Layer 22 heads (22.0, 22.3) read the previous answer position for a further 0.15 - 0.30.

So "add or subtract" travels on the same bus as "which number is larger": b's digits, mostly the units digit, then
attention layer 14 with head 14.13, then MLP 15.

### The code of the digit

At P, class means by digit sum mod 10 (4 + 4, 4,000 prompts): parity first (mode 5 holds 0.75 - 0.81 of the energy after
layer 17), then modes 1 and 2 (0.46 - 0.50 and 0.37 - 0.40 after layer 21). Identical in base, G6 and G50, and the same
sequence as for the subtraction digit. A linear probe reads the digit sum at 0.97 - 1.00 from layer 17 on and the carry at
0.95 - 1.00 from layer 16 on. The carry is also readable at 0.85 - 0.92 before layer 16, but patching shows what the model
uses arrives in layer 16.

### Base model versus training

Present in the base model: the heads, the hop, the MLPs, the code. Head maps of base and G50 correlate at 0.994 (median over
all 110 conditions of both parts; 103 of 110 above 0.9).

What training adds, exact match when G50 - base is applied only at some positions:

| | base | prompt tokens only | prompt tokens, layers 0-7 | answer positions only | G50 |
|---|---|---|---|---|---|
| 4 + 4 | 0.675 | 0.910 | 0.876 | 0.796 | 0.922 |
| 5 + 5 | 0.432 | 0.878 | 0.816 | 0.633 | 0.895 |
| 7 + 7 | 0.085 | 0.726 | 0.567 | 0.187 | 0.747 |
| 7 - 7, positive | 0.100 | 0.730 | 0.612 | 0.110 | 0.752 |

As for subtraction, the digit gains come from weight changes that act on the prompt tokens, mostly in the early layers. The
answer positions carry the minus sign and little else.

## Limits

- Teacher-forced throughout. 64 pairs per patching condition, one or two places per length.
- The link between the base model's failed comparator and its wrong digits on long negatives is now tested directly
  (section "Direct test"). The test is at one layer (input of layer 14) and uses a direction fitted on 5-digit prompts.
  Why the base comparator fails beyond 5 digits was not traced.
- Not opened: what the early-layer change on the prompt tokens improves; how the model finds the place of the first digit
  when the result is shorter than the operands; the inside of MLPs 16-22.
- Multiplication and division were not looked at.

## Files

- `gen_summary.txt`: every table (accuracy, patching digest and detail, attention by place, spectra, sign verdict, direct test).
- `gen_beh.json`, `gen_train.json`, `gen_verdict.json`, `gen_transplant.json`: small result files. The larger ones (`gen_where.json`,
  `gen_where_G50.json`, `gen_align_all.json`, `gen_spec_all.json`) are on Hugging Face under `gen_circuit/`.
- Code: `arith_sft/gen_circuit.py` (stages beh, where, spec, train, align, verdict, transplant), `arith_sft/analyze_gen.py`.
  Pod: `SC_SCRIPT=gen_circuit.py SC_PATH=gen_circuit SC_TF32=1 bash run_sign.sh run beh spec train where`.
