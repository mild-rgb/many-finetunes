# Wiring arithmetic by hand

Two goals: bring Qwen2.5-0.5B-Instruct to 100% on the arithmetic eval **with manual weight edits only**, and learn from the repairs how
its own arithmetic works and why it fails. No weight here was trained. The numbers are chosen by hand or read off the model (class means,
scales, which channels it needs least). Prompt, prefill (`The answer is `), greedy decoding and scoring are as in the rest of the repo.

## Results

| question set | base | G50 (trained) | by hand, first | by hand, wide |
|---|---|---|---|---|
| `val` (2,000) | 54.9 | 83.2 | 100 | **100** |
| `test`, held out (1,600) | 50.8 | 75.0 | 100 | **100** |
| `test_ood`, longer numbers (400) | 9.3 | 43.3 | 60.3 | **100** |
| `hard` (4,625) | 10.7 | 39.6 | 45.4 | **94.6** |
| `hard_extra` (1,000) | | | 79.4 | **87.5** |

Percent right, first integer of the reply, as in the rest of the repo. For the wide circuit the stricter count is the same on every set: the reply is the answer and nothing else, then the turn ends.

`first` is `wires.py` (7 places). `wide` is `wide.py` (8 digits in, 9 out, a leading minus, three numbers), written after looking at the *kinds* of
question the first one missed. It was built and debugged on training questions and on questions of our own (`practice()`), not on the
scored files. `hard` and `test_ood` are therefore new questions of kinds we had seen fail, not a blind test. `val` and `test` were 100% on the
first version, before any of that.

Every miss of the wide circuit is a division by a 3-digit number, which it cannot do (0 of 375). On all other levels of `hard` and `hard_extra` it is at 100%: 8 digits ± 8 digits,
4 × 4 digits, carry and borrow chains, near-cancellations, a leading minus, three numbers.

**What this is and is not.** The edit does not repair the model's own arithmetic. It is a calculator written into the weights that reuses one part of the
model: the clock that turns an hour into a digit. The diagnosis below says why. It also costs something on ordinary text:

| KL from base | prose | code | chat |
|---|---|---|---|
| wide circuit | .59 | .44 | .94 |
| of which: only the room it takes (circuit silent) | .37 | .18 | .59 |
| G50, for comparison | .05 | .02 | 1.15 |

(Nats per token, on a small set of texts. The calculator takes 7 of the 48 groups of 7 attention heads, 2,972 of 116,736 neurons, and 44 channels of the residual stream that are emptied for good. Channels it uses
only at T are shared with the model.) It still answers "The capital of France is Paris." and names Armstrong and Aldrin, but it is a worse chat model than before: a haiku repeats itself, and "3 apples and buy 4 more" gives 6 where the base model says 7.
Asked for `48213 - 77105` *without* the prefill `The answer is `, it writes nonsense, because the answer heads only start after those words (the base model writes a fluent wrong answer, -9992).

## 1. Is the clock involved? Yes, and it is not what fails

Digits of an answer are written by a clock, for + and for −, in the base model and in G50 (`clock.py`; hundreds digit, 2,000 questions per case):

```
  layer 16-18        layer 19-20          MLP 21                 layer 21-22         output
  digits of x, y ──► rough hour      ──►  neurons that fire  ──► hour on circles ──► digit
  fetched            (parity strong)      on waves of x+y        of period 10, 5
                                          (not of x or y)
  hour readable:  .25 at 18   .56 at 19   .91 at 20   .92 at 21   .93 at 22         (chance .10)
```

- **It is used.** Turn the hour planes by m after layer 21 and the digit moves by exactly m in 94% (+) and 93% (−) of the prompts. The same turn in planes of
  shuffled hours: 24% and 22%. One period alone does almost nothing (at most .15 for a single plane), so the periods work together.
- **It reads correctly.** Set the hour to the right one after layer 21 and digit accuracy goes from .906 to .999 (+), .900 to 1.000 (−), .790 to .996
  (negative results; base model with its minus-sign neuron turned over). The part after the clock needs no repair.

## 2. How it fails: a hand that stops halfway

The hand must show `x + y + carry`. The carry is a yes/no question about everything to the right, but the hand moves *gradually* with the sum
of the next column (`clock.py`, part 4; base model, +, hundreds digit):

```
  sum of the tens digits    carry should add    the hand has moved    digit wrong
         0-4                      0               -.06 ... +.00           0%
          7                       0                   +.10                7%
          8                       0                   +.24               19%
          9   <- a tie            0 or 1              +.46               38%      hand stands between two digits
         10                       1                   +.76                4%
       11-18                      1               +.91 ... +1.07       0-3%
```

For − the same happens where the two tens digits are equal (hand −.47, 26% wrong) or differ by one (−.20, 17%). So the model has a *ramp* where a
column needs a *step*, and at a tie it does not look one column further:

```
  what is needed                         what the model has
  carry  1 |        ┌──────              carry  1 |          ....---
           |        │                             |      .-'
         0 |────────┘                           0 |--''
             0 ... 9|10 .. 18                       0 ... 9 10 .. 18
             (9: ask the next column)               (9: about one half)
```

- **Training sharpens the ramp but does not add the missing wire.** In G50, 98% of the wrong hundreds digits in + are ties, and 65% in − (base: 54% and 53%). Its wrong
  answers are exactly one carry off in 91% (+), 87% (−) and 90% (negative) of the cases (base: 35%, 39%, 16%).
- **The same mistake can be made on purpose.** `cut.py` cuts the look-ahead of the hand-made circuit, so each column sees only its neighbour. The cut circuit
  fails on 5 to 11% of the questions. On those G50 is wrong 27 to 33% of the time, elsewhere 4 to 6%. The base model is worse there too (.59 against .30 for +), but it
  has many other faults.

| questions | with a tie: cut circuit / G50 / base wrong | without a tie: cut circuit / G50 / base wrong |
|---|---|---|
| + | .55 / .28 / .60 | .00 / .02 / .26 |
| − | .29 / .29 / .58 | .00 / .04 / .27 |
| − with a negative result | .38 / .20 / .80 | .00 / .05 / .64 |

### Other faults, by operation

| operation | fault | evidence |
|---|---|---|
| + and − | about half of the base model's errors are not ties: a digit fetched from the wrong place, or blurred | rewriting the digits at layer 16 fixes .66 (+) and .54 (−) of the wrong digits, but breaks 4% of the right ones |
| negative results | missing "-" (neuron 22.762, see `../climb`), then carries and digits | with the neuron turned over: 6% to 40% |
| × | first and last digit fine, the middle is guessed | 6-digit answers, digit by digit: .93 .56 .12 .16 .38 .94 |
| ÷ | the first quotient digit is fine, the later ones are not: nothing holds a remainder | 4-digit quotients: .96 .67 .49 .58 |

The × and ÷ faults are not a loose wire. A middle digit of 3 × 3 digits is a sum of up to three products plus carries, and long division needs one step
after another. We found no place where the model does either.

### Why not repair the model's own wires

That was the first attempt (`fault.py`). Writing correct digits (layer 16) and carries (layer 18) into the places where the model keeps them gives .93 of
the digits at best, because the carry arrives by several routes and the patch does not switch off the others. Setting the hour itself gives .996 to 1.000. So the repair point is the clock.

## 3. The hand-made circuit

One token does all the work: T, the first token after the last number. The answer tokens only read from it.

```
 what is  8 1 6  -  4 3 5 8 6 <|im_end|> ...  The answer is  _   -   4   2  ...
          └─┬─┘     └───┬───┘      T                         P0  P1  P2  P3
            │ layer 3   │           ▲ ▲
            │ each token sees the   │ │ layer 6: T fetches the number before the operator
            └─ 8 digits before it ──┼─┘
                                    │
   layer 9       columns   C_k = ±a_k ±b_k ±c_k    or   sum of a_i·b_j, i+j = k     (÷: long division, layers 9-17)
   layer 10-11   balance   37 -> -3 here, +4 to the next place      (every column now lies between -9 and 9)
   layer 12-13   sign      = sign of the first column that is not zero; turn all columns over if it is minus
   layer 14-15   borrow    = the next column to the right that is not zero is negative          <- the wire the model lacks
   layer 18-20   digits, length, "-" and "."
   layer 21      one-hot table: symbol j is t
                                    │
   layer 22      P_j looks at T, takes symbol j and turns the MODEL'S OWN clock to that hour ──► digit
```

Everything is built from one trick. A Qwen MLP neuron computes `silu(g·x) · (u·x)`. With a large `g` the first factor is a ramp:

```
  one neuron            two neurons, opposite signs      a step times a value
       /                      ┌────                      = "if A then copy B"
  ____/                  ____/                             products, ANDs, table look-ups, sign flips
```

What made it work, each found by a failure:

- **RMSNorm removes absolute size**, so every stage carries a "1" beside its values and compares with that. A very loud constant channel keeps the norm steady.
- **Each stage must be louder than all the ones before**, or old values blur the new ones. The signal grows 2 to 2.5 times per layer.
- **All neurons are silent except at T**, by a large negative weight on one constant channel. Otherwise the calculator would shout over ordinary text.
- **An idle head must rest somewhere.** Softmax always adds up to 1. A head with nothing to fetch looks at token 0. If it wins by only a little, a leak of e⁻¹⁰ of a loud value is still loud.
- **The clock sets the hour, not the kind of token.** With only the hour pushed, the model wrote "-nine" for 9. A second push says "a digit character".

### Bugs that were instructive

- Three numbers: the digits behind an earlier operator were read as higher digits (`385 + 3 +` read as `…5, 3`). The number was right, the *end of the number* was missing.
- `100 - 3 - 7`: "the operator nearest to T" and "any token that has seen two operators" looked alike to the idle heads, and they all fetched.
- **A leak of one trace.** The idle answer heads rest on token 0 and should read nothing there. They read a trace of the symbol channels, and pushed the clock at *every token of every text*. The arithmetic
  scores were 100% all the same, while the model answered "What is the capital of France?" with underscores and wrote stray "38"s. KL from base showed it (4.2 on chat); `leak.py` found the layer; making the flag on token 0 louder (one weight) fixed it (0.9).
  An eval of only the task would not have seen this.
- **The right integer, then decimals.** After `10038.` the model went on: `10038.457`. "First integer" scores that as right. The last symbol is now the end of the turn instead of a full stop.

## 4. Limits

- 3-digit divisors: long division then carries remainders up to 9,990, and the rounding error of 32-bit numbers grows tenfold per quotient digit. It needs more re-rounding layers than are free.
- The circuit reads digits, `+ - * /` and at most one minus in front. No words, no brackets, no decimal results.
- It needs 32-bit weights.
- As an ordinary checkpoint in `transformers`: 100% in float32 (400 questions, batches and one by one, sdpa and eager), about 7% in bfloat16.
- A calculation inside ordinary text that looks like "number operator number" also triggers it.

## 5. Files

| file | what |
|---|---|
| `census.py`, `clock.py`, `fault.py` | which digits are wrong, the clock, the repair point |
| `room.py`, `quiet.py` | which channels, heads and neurons the model needs least |
| `wires.py`, `connect.py`, `probe.py` | first circuit, its connection to the clock (the scored one uses hour push 12, digit push 60), a look at its registers |
| `wide.py` | wide circuit |
| `cut.py` | cut a wire of the first circuit, compare with the model's mistakes |
| `leak.py` | what the circuit does to ordinary text, part by part |
| `score.py`, `hard.py`, `export.py`, `upload.py` | scores, scores by kind of question and whole replies, ordinary Hugging Face checkpoint, upload |
| `../runs/wires/` | logs and tables |

The scripts run on a GPU pod with `desk.py` and the other helpers of `../climb` beside them. Weights: private Hugging Face repo, `wires/wide_hf`.
