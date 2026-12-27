# How the compare stage works (layers 8 to 11), and how it differs from Nanda's grokking circuit

Run 2026-12-16. Follow-up to `README.md` in this folder (the minus-sign comparator circuit).
Model: Qwen2.5-0.5B-Instruct plus the mean LoRA update at 6 steps ("G6"). The base model gives the same picture; differences are noted.
Prompts: `what is a-b` with two 4-digit numbers, 6,600 prompts stratified by the first digit place where a and b differ
(1,500 per place, 600 with a = b). "Digit k" means the k-th digit from the left. `a_k`, `b_k` are the digits at place k.
Measure: LD = logit("-") minus the best digit logit at the answer position. "hN" = residual stream after layer N-1.
Full tables: `compare_summary.txt` (written by `analyze_cmp.py`). Code: `sign_circuit.py`, stage `cmp`.

## Summary

For each digit place k, b's digit fetches a's digit of the same place through two short routes, three MLPs compare
the two digits, and only the first place where the digits differ is allowed a strong verdict.

```
token:      a_k            next token          b_(k-1)             b_k
            (a's digit k)  (a_(k+1) or "-")    (b's digit k-1)     (b's digit k)

layer 8     a_k ---8.7---> copy of a_k                                             previous-token head
layer 9                    copy of a_k -----------------9.11-----> a_k arrives     route A
            a_k ---------------------9.11----> a_k arrives                         route B, same head one place earlier
layer 10                                       a_k ------10.2----> a_k arrives     previous-token head
layers 9-11                                                        MLP 9, 10, 11:  equal?  smaller or larger?
layer 12                                                           head 12.8 on b's last digit reads the deciding place
```

1. **Alignment is by digit place.** Head 9.11 looks from b's digit j to the token just after a's digit j
   (attention 0.63 to 0.95). It does the same for 3-, 4- and 5-digit numbers, so it matches places counted from the left,
   not a fixed distance. Head 9.13 does the same more weakly.
2. **Two routes, each worth about half.** Route A (8.7 then 9.11) carries 0.33 to 0.56 of the LD gap,
   route B (9.11 one place earlier, then 10.2) 0.38 to 0.52. Together 1.00. b's digit never uses a's digit directly (0.00 to 0.01).
3. **MLPs 9, 10 and 11 at b's digit do the comparing.** They write three things that depend on both digits:
   an "equal" flag, a "smaller or larger" step, and a code of the digit difference on a 10-step circle (mod 10).
4. **The sign circuit reads the step, not the circle.** Removing the single step direction at the deciding digit removes
   54 to 78% of the sign signal for digits 2 to 4. Removing the three circle directions removes 0 to 3%.
5. **Priority: the first differing place wins by gating.** Where an earlier place has already decided, the local
   verdict is about 5 times weaker. Head 12.8 then puts most of its attention on the deciding place.
6. **Nothing of this is new at 6 steps.** The base model has the same heads, the same attention and the same patterns.

## 1. Alignment: which token does b's digit read?

Mean attention of head 9.11 from each digit of b (6-step model, 200 random prompts per length pair):

| a, b digits | b1 reads | b2 reads | b3 reads | b4 reads | b5 reads |
| --- | --- | --- | --- | --- | --- |
| 3, 3 | a2 0.68 | a3 0.47 | "-" 0.85 | | |
| 4, 4 | a2 0.72 | a3 0.49 | a4 0.57 | "-" 0.94 | |
| 5, 5 | a2 0.71 | a3 0.46 | a4 0.59 | a5 0.57 | "-" 0.86 |
| 3, 4 | a2 0.65 | a3 0.45 | "-" 0.84 | "-" 0.70 | |
| 5, 4 | a2 0.71 | a3 0.44 | a4 0.58 | a5 0.57 | |

b's digit j always looks at the token after a's digit j. That token holds a copy of a's digit j, written by
head 8.7 in the layer before (8.7 attends to the previous token with weight 0.90 to 0.95).
Heads 8.7 and 10.2 are plain previous-token heads at every length.

## 2. The two routes (causal)

Pairs of prompts that differ only in a's digit k (a_k below b_k against a_k above b_k, earlier digits equal), 150 pairs per k.

Residual stream patched from the "negative" prompt into the "positive" one at a single position, k = 3
(share of the LD gap that moves):

```
            a3     a4     "-"    b1     b2     b3     b4    answer
h8         0.95   0.03                                             a's digit still sits on its own token
h9         0.51   0.58   0.03                                      after layer 8: also on the next token (head 8.7)
h10        0.09                         0.43   0.59   0.05         after layer 9: on b2 and b3 (head 9.11, twice)
h11        0.09                         0.04   0.80   0.11         after layer 10: on b3 (head 10.2 moved b2's copy)
h13        0.08                                0.18   0.86         after layer 12: on b's last digit (head 12.8)
h15        0.09                                              0.92  after layer 14: at the answer position
```

Value patching on single attention edges (the reader keeps its own attention pattern and receives the other prompt's
values from the named source; to-negative share of the gap, k = 1, 2, 3, 4):

| Edge | k=1 | k=2 | k=3 | k=4 |
| --- | --- | --- | --- | --- |
| b_k reads a_k itself | 0.01 | 0.01 | 0.01 | 0.00 |
| b_k reads the token after a_k (route A) | 0.33 | 0.42 | 0.56 | 0.55 |
| the other b digits read a's tokens (route B) | 0.38 | 0.52 | 0.49 | 0.39 |
| any b digit reads any a token or "-" | 1.00 | 0.99 | 1.01 | 1.03 |
| positions after b read a's tokens | 0.10 | 0.07 | 0.07 | 0.14 |
| the token after a_k reads a_k (the 8.7 hop) | 0.83 | 0.54 | 0.62 | 0.57 |

Route A happens in layer 9 only (layers 0 to 7 and 12 to 23: 0.00 to 0.01). By head: 9.11 carries 0.30 to 0.53, 9.13 0.02 to 0.09.
Head outputs swapped at b_k: 9.11 0.33 to 0.53, 10.2 0.22 to 0.37 (10.2 has no role for k = 1).
MLP outputs swapped at b_k: MLP 9 0.35 to 0.52, MLP 10 0.28 to 0.50 (0.02 for k = 1), MLP 11 0.18 to 0.27. MLPs 0 to 8: 0.00 to 0.04.

**Readable is not the same as used.** A linear probe already reads a's digits at b's positions long before layer 9
(at b1 and b2: 0.89 to 1.00 by h4; at b3 and b4: 0.6 to 0.9 by h6; chance 0.10; fitted where all eight digits are independent).
Yet patching b's residual stream before layer 9 moves the verdict by 0.00 to 0.02. The comparator ignores the early copy.

## 3. What MLPs 9 to 11 write

For each place k, take the prompts whose earlier digits are equal and average the residual stream at b_k for every
pair (a_k, b_k). Remove the part that depends on b_k alone. What is left ("R") is what b_k knows about a_k.
R is split against three patterns (energies are cross-validated over two halves of the prompts):

- **equal**: a_k = b_k
- **step**: sign(b_k - a_k)
- **circle**: a function of (b_k - a_k) mod 10, split by Fourier mode (mode 1 = one turn per 10)

Energy of each pattern at b_3 by layer (6-step model):

```
            R total   equal   step    circle mode 1 (after removing equal and step)
h4            1.0      0.75   0.01    ~0
h9            1.9      1.35   0.02    ~0        before layer 9: only a weak "equal" flag (head 3.4, MLP 3)
h10           6.9      3.11   0.63    1.3       after layer 9:  the circle appears, the step is still small
h11          11.8      3.84   2.54    2.5       after layer 10: the step arrives
h12          13.4      4.22   3.27    2.5       after layer 11
```

Shares of R at h12 (10 largest directions, 91 to 95% of R), digits 2, 3, 4: equal 0.41, 0.32, 0.43; step 0.19, 0.25, 0.24;
circle mode 1 0.15, 0.19, 0.13; mode 5 (parity of the difference) 0.05, 0.05, 0.09; modes 2 to 4 0.01 to 0.04 each;
other functions of the difference 0.05 to 0.07; remainder 0.03 to 0.06.
"Wrap" test: after removing equal and step, the patterns for a difference r and for r - 10 have cosine 0.63 to 0.81 at h10
and 0.51 to 0.72 at h12 (1 = a pure mod-10 code).

Who writes the step pattern at h12 (shares, digits 2 to 4): MLP 9 0.17 to 0.23, MLP 10 0.25 to 0.29, MLP 11 0.48 to 0.49;
every attention layer 0.00 to 0.02. Attention moves the digit, the MLPs compare.

The step direction is nearly the same at every place (cosine 0.68 to 0.95 between places), and so is the equal direction
(0.35 to 0.92). Step and equal are close to orthogonal (0.07 to 0.19).

Shape of the verdict by the deciding difference b_k - a_k (k = 3):

```
difference        -9    -5    -2    -1    +1    +2    +5    +9
step at b_3      -2.0  -2.1  -2.7  -3.4  +3.0  +2.8  +1.9  +2.1     a step, strongest for neighbouring digits
answer position  -0.59 -0.36 -0.40 -0.57 +0.32 +0.38 +0.33 +0.38    flat step
LD               -6.6  -7.7  -7.3  -7.5  +0.3  +0.4  +0.5  +2.2     flat step
```

## 4. Causal check of the three patterns

At the deciding digit b_k, after layer 11, on the 1,500 prompts of stratum k (6-step model).
"Removed" = the coordinate along the direction is set to its average. Share of the LD gap that is left:

| Removed at b_k | k=1 | k=2 | k=3 | k=4 |
| --- | --- | --- | --- | --- |
| step (1 direction) | 0.82 | 0.46 | 0.34 | 0.22 |
| equal (1 direction) | 0.99 | 1.00 | 0.99 | 0.99 |
| circle, modes 1 and 5 (3 directions) | 0.99 | 1.01 | 0.99 | 0.97 |
| 3 random directions | 1.00 | 1.00 | 1.00 | 1.00 |

Removing step at b_4 takes "-" on negative answers from 72% to 1%.
Adding the step direction to a > b prompts (by the size of the class gap along it) crosses 0.69, 0.76, 0.88 of the LD gap
for k = 2, 3, 4 (0.16 for k = 1); twice that amount writes "-" on 81 to 95% of them. A random direction of the same size: at most 0.12.

Digit 1 is different: its step direction carries only 18% of the gap. The first digit's verdict already reaches b's last
digit by h11 (0.62 of the gap) by another path that was not traced.

## 5. Priority: how the first differing place wins

- **Gating.** Where an earlier place has already decided, the step read-out at b_k still follows the local comparison
  but about 5 times weaker (k = 3: +0.5 and -0.3 for differences +1 and -1, against +2.7 and -3.1 when the prefix is tied).
  The equal flag falls from 6.2 to 0.9. So the MLPs compare strongly only while everything to the left is equal.
- **Collecting.** Head 12.8 on b's last digit attends 0.51, 0.55, 0.35 to b1, b2, b3 when that place decides
  (0.19 to 0.21, 0.27 to 0.33, 0.09 to 0.20 when another place decides).
- **Outcome.** LD regressed on "sign x which place decides" gives R2 0.886 (weights 6.8, 5.0, 4.0, 4.4).
  A weighted sum of the four local comparisons gives 0.646. The later places leak a little: 0.65, 0.36, 0.27 logits.
- **Knock-outs.** Hiding b's earlier digits from b's later digits in layers 8 to 11 drops "-" on negative answers to
  21 to 37%: the "still tied" signal travels along b's digits in these layers. Hiding b1..b3 from b's last digit in
  layer 12 only leaves negatives intact but puts a "-" on 15 to 28% of positive answers decided at places 1 to 3,
  mostly where a later place points the other way (25% against 9%): without the collector a later local verdict can win.

## 6. Base model

Same heads and attention (9.11 0.64 to 0.94, 8.7 0.90 to 0.93, 10.2 0.64 to 0.68), same emergence by layer,
same shares at h12 (digits 2 to 4: equal 0.27 to 0.35, step 0.20 to 0.24, circle mode 1 0.16 to 0.20), and larger energies
(R at b_3: 21.1 against 13.4). The compare stage is a pretrained circuit that training leaves alone.

## 7. Comparison with Nanda et al., "Progress measures for grokking via mechanistic interpretability" (2023)

Their network: one layer, trained from scratch on (a + b) mod 113, each number one token. It embeds a and b as sines and
cosines at about five frequencies, multiplies them in the MLP (trig identities) to get cos and sin of w(a + b), and reads
the answer c off cos(w(a + b - c)): addition as rotation about a circle. Everything is periodic. Training has three phases
(memorisation, circuit formation, cleanup), and test accuracy jumps late ("grokking") although the circuit grows gradually.

| | Grokking network | Compare stage here |
| --- | --- | --- |
| Task | modular addition, periodic | order (is a < b), not periodic |
| Operands | one token each | 4 digit tokens each: needs alignment and priority |
| Number code | a few Fourier frequencies carry nearly all | digit tokens spread over all frequencies (0.39, 0.21, 0.16, 0.15, 0.08 for modes 1 to 5; random 0.22 x 4, 0.11); largest direction is a magnitude ramp (25%) |
| Clock code | the whole algorithm | present: (b_k - a_k) mod 10 on a circle, mode 1 (period 10) plus parity, written first (layer 9) |
| What the answer uses | the clock | not the clock (0 to 3% of the sign). A separate step direction (54 to 78%) |
| Where the non-linear step is | MLP | MLPs 9, 10, 11 |
| Role of attention | bring a and b to "=" | place matching (9.11), two-hop copies (8.7, 10.2), collecting (12.8) |
| Origin | formed in training | already in the base model |
| Sudden jump in accuracy | circuit forms, then memorisation is removed | a fixed circuit's read-out crosses a threshold between 3 and 6 steps |

The clock here is the natural code for the answer digit of a subtraction, (a_k - b_k) mod 10. What the clock cannot say is
whether the difference wrapped past zero, which is the borrow, and that is the sign of the digit difference. The step is
that missing bit. A circle code with a parity component is the kind of feature reported for numbers in pretrained language
models: Zhou et al. 2024 ("Pre-trained large language models use Fourier features to compute addition", arXiv 2406.03445)
find frequency-sparse Fourier features, with high-frequency ones such as even/odd doing modular addition; Kantamneni and
Tegmark 2025 ("Language models use trigonometry to do addition", arXiv 2502.00873) find numbers on a generalised helix and a
"Clock" algorithm for addition. The MLP-based comparison matches Hanna et al. 2023 ("How does GPT-2 compute greater-than?",
arXiv 2305.00586), where GPT-2 small's final MLPs raise the years greater than the start year. Nanda et al.: arXiv 2301.05217.

One parallel with the grokking paper does hold: a hidden continuous quantity explains a sudden jump. There it is the
slowly forming Fourier circuit. Here it is LD, which climbs steadily (-18.6, -9.4, +3.9 for base, 3 and 6 steps) and crosses zero.

## Limits and next steps

- Tables and causal checks are for 4-digit minus 4-digit prompts. Other lengths were checked for attention only.
- Whether the step is computed from the circle code or beside it was not tested (they appear one layer apart).
- How b_k learns that the earlier places are tied (the gate) is shown by its effect and by knock-outs, not traced head by head.
- Digit 1 has a second path to b's last digit that was not traced.
- Neurons inside MLPs 9 to 11 were not opened.
- Broad attention knock-outs between a and b also disturb the length comparison, so the routes rest on patching, not knock-outs.

## Files

- `sign_circuit.py` stage `cmp` (pod: `SC_G=3,6 SC_TF32=1 bash run_sign.sh run cmp`; `SC_CMP_LIGHT=1` runs only the per-model
  analyses and the causal checks). Value patching on single attention edges is `run_with(..., vp=...)`.
- `analyze_cmp.py cmp.json cmp_steer.json > compare_summary.txt`.
- Hugging Face `sign_circuit/`: `cmp.json` (7 MB: tables, probes, per-prompt read-outs, knock-outs, routes, lengths),
  `cmp_steer.json` (causal checks), `cmp_run1.json` (first run, older table format).
- Cost: one RTX 4090 for under 40 minutes, $0.58. The full stage takes 7 minutes.

## Linear-probe check of who writes "smaller or larger" (2026-12-27, stage `wprobe`, `wprobe.json`)

Probes for a_k < b_k at b_k after layer 11, trained on 3,000 prompts per digit whose first k-1 digits are tied, tested on 1,000. G6, digits 1 to 4.
"Attention" is all 12 attention layers together; shares are along the probe's direction with b_k's own effect removed.

| direction | held-out accuracy | MLP 9 | MLP 10 | MLP 11 | attention | LD gap left when removed |
| --- | --- | --- | --- | --- | --- | --- |
| logistic regression | 1.00 all | .29 .19 .16 .18 | .10 .25 .31 .33 | .37 .51 .48 .42 | .12 .04 .04 .05 | .94 .62 .28 .20 |
| averaged (section 3) | .87 1.00 1.00 .99 | .34 .22 .18 .17 | .10 .24 .29 .29 | .45 .49 .49 .49 | .07 .04 .04 .04 | .83 .50 .33 .22 |
| LDA (small shrinkage) | 1.00 all | .25 .11 .13 .13 | -.01 .24 .18 .15 | .34 .48 .53 .61 | .34 .22 .12 .15 | 1.00 .99 .99 .99 |

The logistic probe agrees with the averaged direction (cosine .75 .87 .89 .89). The LDA direction separates the classes just as well but is
nearly unrelated to it (cosine .17 to .23) and removing it changes nothing: a perfect probe need not find the direction the model uses.

## Controls for the averaging method (2026-12-27, stage `avgctrl`, `avgctrl.json`, figure script `plot_averaging_controls.py`)

G6, h12, 13,200 new prompts, digits 2 to 4 (numbers below: digit 3; the others agree). Directions fitted on half the prompts.

- The recipe returns a direction for any label. What separates real from nonsense labels is whether a direction fitted on half of the digit pairs gives back
  the label on the other half: equal .94, step .93, clock 10 .86; coin flips .02, shuffled digits .06, "a is prime" -.09, clock of a+b -.04.
- Labels that overlap with a real one pass in part. A base-8 clock: .74, share .36 (base 10: .47, base 11: .48). So the SIZE of a clock does not pick out base 10.
  Given equal, step and clock 10, clock 8 adds .02; given clock 8 instead, clock 10 adds .10.
- Wrap test (difference r against r - P after removing equal and step) does pick out base 10: after layer 9, mean of 3 digits and 2 models, .73 at P = 10, .51 at 8, .29 at 9, .13 at 11.
  P = 10 is the highest in all 12 model x digit x layer cases.
- Removing a direction as found is misleading for any label that correlates with the step: "a+b > 9" leaves .46, shuffled digits .64 (.32 to 1.01), clock 8 and clock 10 .67.
  With the step direction taken out first they leave .96 to 1.02. The clock ablation in section 4 already did this.

## The clock's base measured, not assumed (2026-12-27, `plot_clock_base.py`, from cmp.json)

Average state at b_k for each difference n = b_k - a_k (-9 to 9), b_k's own effect and the mean removed, no pattern taken out. G6 and base, digits 2 to 4.
- Cosine similarity by separation after layer 9 (mean of 6 cases): .44 at 1, .42 at 2, -.77 at 5, .78 at 10, .34 at 11. The peak at 10 is there in all six. Before layer 9 there is no such peak.
- Separation 1 alone misleads: arccos(.44) = 64 degrees, i.e. base 5.6, because the odd/even part flips at every step.
- Best linear map from n to n + 1 (5 main directions): strongest rotation 35.8 to 36.5 degrees per step, size .97 to .98, so base 9.9 to 10.1. 3 to 5 directions give 35.4 to 38.5 degrees.
  With 6 or 7 directions a slow rotation is sometimes the strongest. After layer 11 it is noisier (36.5 to 41.5 degrees, base 8.7 to 9.9).
- Controls: made-up states with a clock of base 7 to 12 give back their base (12 reads 11.6); shuffling the order of the differences never gives a lasting rotation (0 of 300).
  Smooth bumps without any clock can give a rotation of 32 to 33 degrees, but no similarity peak near 10, so both measurements are needed.

### How many directions, and all 100 digit pairs (2026-12-27, `clock_map_rank.py`, `clock_map_cells.py`)

- 19 difference averages, 4 to 10 directions kept: a lasting rotation of 35 to 38 degrees is there in all six cases. Held-out prediction of an unseen pair is best at 5 (R2 .40) and falls to .01 at 10: overfitting with 18 pairs.
- All 100 (a, b) averages, b's own effect removed, 180 one-step pairs (b up by 1, or a down by 1): 5 directions give 36 to 38 degrees, size .95 to .97, held-out R2 .58 to .71 (mean .66); 10 directions .70, so no overfitting.
  Moving b up and moving a down, fitted apart, give the same turn (36 to 39 degrees). So the clock follows the difference, not a alone.
- Shuffling the digit order 200 times: largest rotating part .57 at most, held-out R2 .14 at most.
- The other parts at 5 directions: odd/even flip (-.94 to -.98), a quickly fading equal part. cmp.json stores only 10 directions per layer (about 89% of the a x b table for G6, 3rd digit).
