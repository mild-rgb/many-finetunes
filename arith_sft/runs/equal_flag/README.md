# How layers 8-11 compute, write and use the "equal flag"

Question: at each digit b_k of "what is a-b", the model writes a direction that says "a_k = b_k". Which neurons write it, which
attention heads feed them, and is it used? Follow-up to the compare stage in `runs/sign_circuit/compare_stage.md`.

Model: Qwen2.5-0.5B-Instruct (base), G6 and G50 (base + the mean LoRA update after 6 / 50 steps). 4-digit minus 4-digit prompts.
Run 2026-12-23 on Secure RTX 4090s. Full tables: `equal_summary.txt`. Raw json: here, except `eq_map.json` (HF `equal_flag/`).
Names are layer.head and layer.neuron. "hN" is the residual stream before layer N. Digits count from the left.

## The story

```
 layer 0-7   an early previous-token copy tells every digit what stood just before it
 layer 2-3   heads 2.2, 3.0, 3.4: b_k looks back at a_k if this digit (and the one before) repeats  -> small early flag
             MLPs 3 and 7 enlarge it
 layer 8     head 8.7 copies a_k onto the token after a_k
 layer 9     heads 9.10, 9.13: b_k looks at the token after a_k, only if a_k = b_k and digit k-1 matched too
             head 9.11: always looks there and fetches a_k itself
             MLP 9: turns "I found a match" into the flag; at digit 1 it also compares a_k with b_k directly
 layer 10    MLP 10 enlarges the flag (reads MLP 9, 9.10)
 layer 11    heads 11.10, 11.12 match once more; MLP 11 enlarges the flag (reads MLPs 9, 10, 11.10, 9.10)
 readers     10.2 carries it to b_(k+1): the gate for the next digit's comparison
             12.8 uses it to skip matched places and carries it to b's last digit
```

## Findings

All numbers are G6 at digits 1 / 2 / 3 / 4 unless noted; base and G50 are alike where they were run.

**The flag.** One digit-agnostic direction: 94-98% of the joint (a_k, b_k) signal at matched digits lies along it, equal for all ten digits
(cosine between places 0.35-0.92, nearly orthogonal to the step direction, 0.09-0.13). A small version exists from h4 (AUC 1.0), and it
grows in layers 9-11 (digit 3 along u: h4 1.2, h9 1.8, h10 3.6, h11 5.0, h12 6.8), then fades. It drops to about a fifth when an earlier digit differs.

**Writers at h12, digit 3:** MLP 11 1.52, MLP 10 1.40, MLP 9 1.25, MLP 3 0.57, MLP 7 0.33, all heads 1.45 (3.4 0.50, 9.10 0.38).

**The match is found by attention patterns, not by copied content.** Nine matching heads: 2.2, 3.0, 3.4, 7.7, 7.11 look at a_k itself;
9.10, 9.13, 11.10, 11.12 at the token after a_k. Attention to the partner at digit 3, matched / a_k differs / digit k-1 differs:
3.4 .83/.08/.21, 9.10 .70/.03/.06, 9.13 .95/.25/.32, 11.10 .67/.11/.22, 11.12 .41/.03/.03. The rest goes to the start token.
Giving only their matched pattern creates .40/.66/.61/.71 of the flag, the unmatched pattern removes .69/.90/.85/.89; nine other heads .00.
The late four depend on 8.7's copy of a_k onto the next token (.84-.97 of their match lost at digit 1 without it). The "digit before
matched too" part is on a_k already by layer 3, from heads 0.11, 2.9, 2.12. Erasing the early flag (h4-h9) leaves .68/.32/.33/.24 of the final one.

**What each MLP reads** (share of its flag removed by one direct input):

| Writer | Input | digits 1 / 2 / 3 / 4 |
| --- | --- | --- |
| MLP 9 | 9.10 | .11 / .52 / .62 / .72 |
| MLP 9 | 9.13 | .30 / .28 / .37 / .19 |
| MLP 9 | 9.11 | .85 / .24 / .20 / .13 |
| MLP 9 | the three together | 1.17 / .98 / 1.11 / 1.01 |
| MLP 10 | MLP 9 | .79 / .43 / .51 / .63 |
| MLP 10 | 9.10 | .14 / .31 / .32 / .27 |
| MLP 11 | MLP 9 | .40 / .34 / .51 / .56 |
| MLP 11 | MLP 10 | .43 / .39 / .49 / .20 |
| MLP 11 | 11.10 | .22 / .25 / .14 / .20 |

**Neurons.** Spread out: top 30 write about 45%, top 100 about 75% (swapping the top 100 removes .70-.78, 100 random ones .03-.12). The
same in base, G6 and G50 (78-85 of the top 100 shared). Most relay the match signal: with only the separate digits as input MLPs 3, 7, 10
and 11 make 0-5% of their flag. MLP 9 makes .88/.30/.26/.17 of its flag from the separate digits. Main names: 11.2799 (first digit, 21%), 10.749 (fires on a match for
any digit), 9.1158 (negative on a match, writes negatively), 11.3806 (last digit), 7.2672, 3.534.
Four comparing neurons in MLP 9 (3119, 3263, 864, 239): gate reads a_k, up reads b_k, both one wave per ten digits, a quarter turn apart, so
their sum is cos(a_k - b_k), a broad "about the same digit". Fixing them leaves .66/.90/.88/.93 of the flag; four other busy neurons .93-1.01.

**Use.** Flag removed at the matched digits before the deciding one: whole answer right .52/.42/.59 -> .03/0/0 (first difference at digit 2/3/4),
a = b answers "0" 1.0 -> 0, "-" on negatives .91/.69/.69 -> .20/.02/.00. The older result "removing equal changes nothing" tested only the deciding digit,
where the flag is off. Readers: **10.2** values (previous-token head; the next digit's verdict falls as much as with full removal) and **12.8** values
and keys. Free-running answers without the flag are too long in 100% of prompts with 2+ matched digits (G50: 4400-4468 -> 952). Taking it only from 12.8's
values: G50 sign right .91-.97 but 94-96% too long; only from 10.2's values: sign .71.

**Controls.** A random push of the same total size (5 draws, mean, worst in brackets): answers .48 (.31) / .28 (.15) / .40 (.15), "-" on negatives unchanged,
a = b 1.00. G50 .92 / .65 / .59. Fixing the 300 other neurons that change most: answers .64 / .63 / .78. (The random direction in stage `use` pushes about twice
the flag's size and is too harsh; use stage `ctrl`.)

**General.** The same direction fires for repeated tokens elsewhere (AUC 1.0): digits with + .82-.89 of the size, letters .71-.76, digits with * .60-.65, words .37-.49,
digits with a comma .33-.53. With b = a shifted by one place, 9.13 follows the shifted copy.


## Definitions

- **Flag direction** u[k][l]: mean residual over the (a_k, b_k) cells with a_k = b_k minus the mean over cells with a_k != b_k, every
  cell weighted equally, so that only joint dependence on the two digits counts. Fitted on one half of the prompts and read on the other.
- **Creates / removes**: the flag's size along u at h12, as a share of the matched minus unmatched gap, after giving the unmatched prompt
  one component from its matched partner (creates) or the other way round (removes). Partners differ in one digit of a.
- **Direct input of an MLP**: swap one component of the MLP's input at b_k and recompute only that MLP. No other path changes.
- **Whole answer right**: every token of the answer is the top choice, with the correct earlier tokens in place.
- **Share of a neuron**: its activation gap times its write weight along u at h12. Attribution, not causation; the swaps are the causal test.

## Limits

- 4-digit minus 4-digit prompts only. Longer or unequal lengths are not tested here.
- Negative contributions are large (about -2 in total against a net of 1), so "share of the flag" for a neuron set is a net number.
- The direction pushed out in stage `use` is one direction per place; the flag also has parts outside it at earlier layers.

## Files and how to run

- `equal_flag.py` (imports `sign_circuit.py`): stages `map` (direction, writers, tuning, sources, sparse probe), `path` (what each MLP reads,
  swaps of heads, MLPs, neurons and attention edges), `use` (remove or forge the flag, find the readers), `match` (attention patterns of the
  matching heads, pattern versus content, behaviour, other tokens), `ctrl` (controls of equal total size), `err` (what the wrong answers look
  like), `four` (the four comparing neurons of MLP 9).
- `analyze_equal.py DIR > equal_summary.txt` prints every table from the json files.
- Pod: `SC_SCRIPT=equal_flag.py SC_PATH=equal_flag SC_G=3,6,50 SC_TF32=1 bash run_sign.sh run map` and so on, `EQ_M=G6,base` picks the models.
  One process at a time on a 24 GB card: two side by side run out of memory.
