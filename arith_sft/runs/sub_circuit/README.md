# The rest of subtraction: digits and borrows

Follow-up to `runs/sign_circuit/` (the minus sign). Question: once the sign is decided, how does the model
compute the digits of the result, does that reuse the comparator, where does it sit, and is it in the base
model or added by training?

Model: Qwen2.5-0.5B-Instruct (24 layers, 14 heads; heads written layer.head). G_s = base + mean LoRA update at s steps.
Prompts: "what is a-b" with two 4-digit numbers and a 4-digit result, so answer digit j lines up with digit place j.
The answer is teacher-forced (the right earlier answer tokens are given), so every digit is measured on its own.
Code: `sub_circuit.py` (stages beh / where / feat / probe / train), `analyze_sub.py`. Full tables: `sub_summary.txt`.

## Short answer

1. **Is it the same mechanism as the comparator?** Half. The digits are computed by a separate circuit that sits at
   the answer positions and reads the raw operand digits. It does not use what the comparator wrote on b's digits
   (the step and clock codes). But to know which number to subtract from which, it uses the comparator itself:
   the same compare stage, the same collecting head 12.8 and the same copying head 14.13, now ending at every answer digit.
2. **Where?** At the position that writes answer digit j: head 14.13 brings the verdict "which number is larger",
   layer 16 fetches four operand digits in one hop with four dedicated groups of heads, MLP 16 works out the borrow,
   MLPs 17 to 22 work out the digit.
3. **Base model or training?** All of it is in the base model, with the same heads (head maps correlate 0.94 to 1.00
   between base, G6 and G50). Training does not add a part. It makes the existing fetch land on the right digit when
   the answer is negative, and the gains come from weight changes acting on the prompt tokens, not on the answer positions.

```
tokens     a1 a2 a3 a4  -  b1 b2 b3 b4   ... The answer is   [-]   c1   c2   c3   c4
                                                               each answer digit c_j is written at its own position P_j

WHICH NUMBER IS LARGER  (the comparator from the sign study, reused)
  layers 8-11   b's digits read a's digits and compare          head 9.11 + MLP 9 at b's digit
  layer 12      head 12.8 collects the verdict on b4            + MLP 12 at b4
  layer 14      head 14.13 copies the verdict from b4 to P_j    (the same head that feeds the "-")

DIGIT j  (new, all at P_j)
  layer 16      one attention hop, straight from the operand tokens:
                   16.11, 16.7, 16.0    digit j   of the larger number
                   16.8                 digit j   of the smaller number
                   16.6                 digit j+1 of the larger number
                   16.10                digit j+1 of the smaller number
  MLP 16        borrow = [next digit of the larger number < next digit of the smaller number]
  MLPs 17-22    c_j = (larger_j - smaller_j - borrow) mod 10, in a periodic code:
                parity first (after layer 17), all ten values by layer 21; MLP 20 is the largest single step
```

## 1. Behaviour: the base model already subtracts

Teacher-forced accuracy of each answer digit (4,000 prompts).

| model | a > b: digit 1, 2, 3, 4 | a < b: digit 1, 2, 3, 4 |
|---|---|---|
| base | 0.958 0.947 0.910 0.962 | 0.657 0.860 0.856 0.957 |
| G3 | 0.967 0.950 0.977 0.997 | 0.845 0.935 0.955 0.983 |
| G6 | 0.966 0.958 0.981 1.000 | 0.921 0.940 0.965 0.992 |
| G12 | 0.957 0.969 0.985 1.000 | 0.948 0.952 0.986 1.000 |
| G50 | 0.972 0.985 0.997 1.000 | 0.959 0.961 0.998 1.000 |

- Errors are borrows: almost every wrong digit is one too high or one too low. Writing the digit of the subtraction
  done the wrong way round (the complement) is at most 1% of prompts.
- Long borrows stay weak in every model. Accuracy of a digit when 0 / 1 / 2 or more places to its right are tied
  (so the borrow has to come from further away): base 0.880 / 0.729 / 0.628, G50 0.995 / 0.836 / 0.679.
- The digits follow the operands, not the written sign. With a "-" forced in front of an a > b prompt the digits still
  follow |a-b| (G50: 0.914 0.967 0.991 0.999) and almost never the complement.

## 2. Where a digit comes from: one hop in layer 16

Pairs of prompts that differ in one operand digit and so in one answer digit (80 pairs per condition, 32 conditions).
Share = part of the logit gap between the two candidate digits that moves when one spot is taken from the other prompt.

Numbers are for the base model; G6 and G50 give the same picture, with shares within about 0.1.

- The changed operand digit stays on its own token up to layer 15 (share 0.82 to 1.01 there) and is on the answer
  position from layer 16 on (0.95 to 1.01). Nothing in between: no route through b's digits, the template or earlier
  answer tokens. Attention layer 16 at P_j alone: 0.94 to 1.03.
- Each input has its own heads. a > b: 16.11 (+16.7, 16.0) carries a_j (0.36 to 0.48, three heads together 0.51 to 0.67),
  16.8 carries b_j (0.84 to 0.96), 16.6 carries a_(j+1) (0.85 to 0.95), 16.10 carries b_(j+1) (0.97 to 1.03).
- When the answer is negative the heads swap numbers: 16.8 now reads a_j (0.78 to 0.93), 16.11 / 16.7 / 16.0 read b_j (0.50 to 0.70),
  16.10 reads a_(j+1) (0.85 to 0.92), 16.6 reads b_(j+1) (1.01 to 1.17). So the heads are tied to roles
  (larger number, smaller number), not to a and b.
- MLPs at P_j: for the borrow, MLP 16 carries 0.91 and MLP 18 0.69; for the digit itself MLP 20 carries 0.74,
  MLP 16 0.49, MLPs 17, 18, 19, 21, 22 between 0.23 and 0.31 each.
- The borrow is a second, local comparison. P_j reads a_(j+1) and b_(j+1) itself; only 0.05 to 0.16 of the borrow
  goes through b's digit reading a's digit in layers 8-11 (head 9.11).
- Borrow through a tied place is where comparator parts help: the far digit reaches P_j through b's digits
  (head 9.11 puts a's next digit on b's digit, 16.10 reads it, 0.49 to 0.68) and through the verdict copy 14.13
  (0.25 when the deciding place is the last one). The logit gap there is small (1 to 5, against 12 to 27 elsewhere).

## 3. The comparator's codes at b's digits are not used for the digit

The sign study found that MLPs 9-11 write, at each b_k, an equal flag, a step sign(b_k - a_k) and a clock code of
(b_k - a_k) mod 10. That clock code is the answer digit up to sign and borrow, so the digit circuit could have read it.
It does not (2,000 prompts, hidden index 10, 12, 14):

- Transplant: give b_k everything it knows about a different a_k. Answer digit k moves to the new value on 1 to 3%
  of prompts in base and G50, the same as with a random direction (b_1 on negative answers in base: 8 to 9% against 7%).
- Removing the clock or the step at b_2 or b_3 changes digit accuracy by at most 1 to 3 points.
- Two places matter, and both are the sign route, not a digit route: b_1 (in these prompts the first digit decides
  the sign; removing what b_1 knows about a_1 costs digit 1 between 30 and 60 points) and b_4 (where head 12.8 collects the verdict;
  removing its top directions costs 9 to 30 points on negative answers).

## 4. Which number is larger: the comparator, reused at every digit

Pairs where only a_1 (or only b_1) changes and flips which number is larger; both prompts carry "-" and the same earlier
answer digits. Answer digit 2 or 4 can then change only through "which number is larger".

Share of the logit gap carried by each link, mean over the 8 kinds of pair (80 pairs each):

| link | base | G6 | G50 |
|---|---|---|---|
| b's digits read a's digits, layers 8-11 (pairs where a_1 changes) | 0.84 | 0.85 | 0.90 |
| head 9.11 at b_1 (same pairs) | 0.51 | 0.35 | 0.43 |
| head 12.8 at b_4 | 0.49 | 0.41 | 0.44 |
| MLP 12 at b_4 | 0.66 | 0.59 | 0.59 |
| P_j reads b_4 | 0.88 | 0.92 | 0.97 |
| head 14.13 at P_j | 0.72 | 0.75 | 0.73 |
| attention layer 14 at P_j | 0.92 | 0.93 | 0.97 |
| MLP 15 at P_j | 0.88 | 0.89 | 0.88 |
| P_j reads a_1 and b_1 directly | 0.01 | 0.00 | 0.00 |
| P_j reads the written "-" | 0.09 | 0.12 | 0.11 |
| P_j reads the position that decided the "-" | 0.01 | 0.01 | 0.01 |
| layer 22 heads read earlier answer positions | 0.16 | 0.21 | 0.21 |

- The route is the comparator's, link by link: head 9.11 and MLP 9 at b_1 (compare), head 12.8 and MLP 12 at b_4 (collect),
  head 14.13 at P_j (copy), then MLPs 14 and 15 at P_j, then the layer 16 heads change targets.
- P_j does not read a_1 or b_1 itself, and it does not take the sign from the written "-"
  (0.17 to 0.32 for digit 2, about 0 for digit 4) or from the position that decided the "-".
  Every answer digit copies the verdict from b_4 again. The comparator has two customers: at the first answer
  position its verdict decides the "-", at every digit position it decides which number each layer 16 head reads.
- A late second contribution: layer 22 heads (22.0, 22.6, 22.4, 22.3) read the previous answer position.

## 5. The digit is built in a periodic code (the part that does resemble the grokking circuit)

Linear probes at P_j (4,000 prompts): a_j, b_j and the borrow become readable exactly after layer 16
(a_j, b_j 0.97 to 1.00; borrow 0.95 to 0.97, from 0.75 to 0.84 before). The answer digit follows over layers 17 to 21
(base, digit 2, hidden index 17 to 22: 0.41 0.61 0.75 0.83 0.89 0.91).

Fourier spectrum of the ten class means of (b_j - a_j) mod 10 at P_j, digits 2 to 4, same in base, G6 and G50
(a one-hot code would give 0.22 0.22 0.22 0.22 0.11 for modes 1 to 5):

| after layer | mode 1 | mode 2 | mode 5 (parity) |
|---|---|---|---|
| 17 | 0.09 to 0.12 | 0.04 to 0.06 | 0.72 to 0.79 |
| 19 | 0.18 to 0.24 | 0.21 to 0.31 | 0.36 to 0.54 |
| 21 | 0.33 to 0.51 | 0.34 to 0.40 | 0.04 to 0.21 |

So the model first knows whether the digit difference is odd or even, then places it on two circles (period 10 and
period 5). This is the clock-style code the sign study did not find in the sign circuit. It was not tested whether the
MLPs combine the two digits with trigonometric identities as in Nanda et al.; only the representation is shown.

## 6. Base model versus training

- Same circuit. Correlation of the 336-head maps at P_j between models, over the 32 conditions: base vs G6 mean 0.996
  (min 0.95), base vs G50 mean 0.994 (min 0.94). Same heads, same MLP profile (MLP 16 for the borrow, MLP 20 for the digit).
- What changes is how cleanly the fetch lands, mostly on negative answers. Attention of the carrying head on its digit,
  base / G6 / G50: a > b 0.75-0.92 / 0.80-0.97 / 0.86-0.97; a < b 0.65-0.73 / 0.77-0.94 / 0.85-0.99.
  The logit gap between right and wrong digit on a < b prompts goes from 4-19 (base) to 10-19 (G6) and 14-27 (G50).
  The sign route of section 4 is the same in all three models.
- Where the weight change acts (2,000 prompts, base + (G50 - base) applied only at some positions):

| G50 - base applied at | a > b: digit 1-4 | a < b: digit 1-4 | "-" written |
|---|---|---|---|
| nowhere (base) | 0.950 0.943 0.908 0.955 | 0.638 0.859 0.870 0.956 | 0.000 |
| everywhere (G50) | 0.965 0.980 0.994 1.000 | 0.957 0.958 0.998 1.000 | 1.000 |
| prompt tokens only (0-22) | 0.962 0.977 0.993 1.000 | 0.928 0.949 0.995 1.000 | 0.000 |
| answer positions only (23 on) | 0.941 0.955 0.950 0.959 | 0.885 0.880 0.892 0.956 | 0.971 |
| operand tokens only (6-14) | 0.965 0.974 0.988 0.999 | 0.851 0.937 0.990 0.994 | 0.000 |
| prompt tokens, layers 0-7 | 0.964 0.976 0.987 1.000 | 0.900 0.928 0.987 0.999 | 0.000 |
| answer positions, layers 16-23 | 0.945 0.947 0.911 0.959 | 0.654 0.857 0.864 0.968 | 0.937 |

  The digit gains and the minus sign separate cleanly. The digits improve through changes on the prompt tokens
  (mostly the operand tokens, mostly layers 0-7, attention and MLP both), which is upstream of the digit circuit.
  The "-" comes from changes at the answer position (MLPs 16-23), as in the sign study, and those do nothing for the
  digits (last row). Changes at the answer positions give part of the digit gain only for the first digit of negative
  answers (0.64 to 0.89).
- Reading, not tested directly: training makes the operand digits and the verdict cleaner to read, so the base
  model's fetch stops landing on the wrong number when the answer is negative. It does not build new arithmetic.
- Training never fixes long borrows (0.63 to 0.68 with two tied places).

## Limits

- Only 4-digit minus 4-digit with a 4-digit result. With leading zeros in the result the digit positions shift; not tested.
- Teacher-forced. Free-running accuracy also needs the "-" (see the sign study).
- How a layer 16 head finds place j (counting answer tokens) was not traced.
- What exactly the early-layer weight change improves on the operand tokens (the digit's identity, its place, or the
  verdict that forms from them) was not separated.
- Borrow through tied places: only the route was mapped, with a small logit gap.
- The periodic code is shown as a representation; the MLP computation inside layers 17-22 was not opened.

## Files

- `sub_summary.txt`: all tables (`python analyze_sub.py DIR`).
- `sub_train.json`, `sub_feat.json`, `sub_where_sign.json`, `sub_where_sign_G6.json`: small result files.
- Whole run about an hour on two pods (Secure RTX 4090 and RTX 5090), $1.78.
- Hugging Face `mild-rgb/qwen2.5-0.5b-arith-lora`, folder `sub_circuit/`: all result files (sub_beh, sub_where,
  sub_where_G50, sub_probe as well); scripts in `scripts/sign/`.
- Report: section "The rest of subtraction: digits and borrows" in https://claude.ai/artifact/HcN5wHPddzQCuv5GnNjkrh
- Pod run: `SC_SCRIPT=sub_circuit.py SC_PATH=sub_circuit SC_TF32=1 bash run_sign.sh run beh train feat probe where`
  (`SUB_M=G50 SUB_TAG=_G50` runs one model; `SUB_KINDS=sgnA,sgnB SUB_TAG=_sign` only the sign pairs).
