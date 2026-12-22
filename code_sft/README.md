# What will this code print? Coding against arithmetic in weight space

Follow-up to `../arith_sft/climb/README.md`. Three questions:

1. How well does Qwen2.5-0.5B-Instruct predict the output of short LeetCode-style Python programs? (a benchmark)
2. What do LoRAs trained on it share? (mean updates, "cores")
3. Do the updates that improve coding overlap with the updates that improve arithmetic?

## Short answer

```
                       weight space                               function
   arithmetic (English) ──── 0.31 ──── the same sums as code      each helps the other a lot
           │                                   │
          0.08                                0.22
           │                                   │
           └────────── code programs ──────────┘                  almost no transfer in either direction beyond
                                                                  what an unrelated list-and-word task also gives
```

1. **The benchmark is hard for this model.** Answering directly it gets 14.1% of the test set. Always giving the most common answer of
   each program family gets 9.7%.
2. **Fine-tuning learns the programs, not how to run code.** The core of 14 LoRAs (200 steps) reaches 50.5% on unseen programs from the
   69 training families, and 9.3% on 16 families it never saw, where the base model gets 8.8%. Adding thousands of random programs to the training data
   does not change that.
3. **Coding and arithmetic updates are close to orthogonal.** Cosine 0.08 with averaging noise removed. Arithmetic has the same cosine with an unrelated
   control task (0.085). What little the two share lies along the update for "the same sums, written as code".
4. **They can be taken apart.** Subtract half the arithmetic core from the code core: arithmetic falls from 63% to 14%, code stays (34% to 33%). In
   the other direction code falls from 11% to 0% and arithmetic stays at 83%.
5. **Better arithmetic does not make programs with arithmetic easier.** Neither the arithmetic core nor the sums-as-code core raises the score on
   programs that compute with numbers, alone or added to the code core.

## 1. The benchmark

`families.py` holds 85 program families (two-sum, maximum subarray, valid parentheses, binary search, ...), 69 for training and 16 held out.
A program is a family with random arguments, random variable names and often a mutation (`max` becomes `min`, `>` becomes `<`, another slice, another
constant), so recognising the problem is not enough. The answer comes from running the program.

| File in `data/` | Rows | |
|---|---|---|
| `code_test`, `code_val` | 1,500 each | training families, programs that do not occur in training (also not under other variable names) |
| `code_new` | 1,000 | the 16 held-out families |
| `code_long` | 600 | training families, inputs up to twice as long |

"Contains arithmetic" is measured, not judged: every program is run once with its integer operations counted. Operations that only step by one
are counted apart. Each row carries these counts, the number of executed lines, and whether the program is mutated or has a telling function name.

The prompt is the question and the code, and the model continues `The answer is`. Greedy decoding. A lenient reader accepts quotes, code blocks, missing list brackets and
trailing words, but no other value.

**Untrained model**, `code_test`:

| all | with arithmetic | counting only | no arithmetic | telling name | mutated | answer is a list | answer is True/False |
|---|---|---|---|---|---|---|---|
| .141 | .097 | .197 | .153 | .189 | .066 | .044 | .357 |

- Wording matters little. On `code_val`: "The answer is" .137, "The output is" .161, "Output:" .155, an open code block .159, "This code prints" .039.
- Letting it reason first does not help: .076 against .144 on the same 500 questions. This is a lower bound, because only 44% of the replies contained the
  requested answer line within 400 tokens.
- On mutated programs it is at half its average, and a telling function name helps. It partly answers from the name.

## 2. Cores

All tasks use one format, and the loss is on the answer only, so that the format cannot create an overlap. Recipe as in `climb/`: 7 LoRAs of rank 128 whose windows
do not overlap, 50 steps of 128 questions. Two independent sets per task.

| Task | What it is | between the two sets | both sets vs the ideal |
|---|---|---|---|
| `arith` | the arithmetic questions, in English | .49 | .81 |
| `snip` | the same kind of sums as a small program (`print(a + b)`) | .58 | .86 |
| `words` | list and word questions in English, no arithmetic | .75 | .93 |
| `code` | all 69 families | .68 | .90 |
| `code_ar` / `code_noar` | only programs with / without arithmetic | .71 / .74 | .91 / .92 |
| `code_shuf`, `arith_shuf` | answers swapped between questions of one family | .80 / .77 | .94 / .93 |
| `code`, 200 steps | | .82 | **.95** (one set of 7: .90) |

Strict accuracy (every token right; the base model often fails this on format alone):

| Core | arithmetic | sums as code | words | code | programs with arithmetic | programs without | held-out families |
|---|---|---|---|---|---|---|---|
| none | .574 | .402 | .087 | .072 | .073 | .047 | .054 |
| `arith` | **.830** | .597 | .182 | .115 | .081 | .130 | .096 |
| `snip` | .774 | **.802** | .141 | .121 | .075 | .141 | .072 |
| `words` | .671 | .468 | **.811** | .149 | .090 | .167 | .091 |
| `code_ar` | .656 | .499 | .197 | .201 | .289 | .128 | .087 |
| `code_noar` | .618 | .487 | .278 | .313 | .123 | **.459** | .100 |
| `code` | .628 | .485 | .264 | .337 | .239 | .397 | .105 |
| `code`, 200 steps (mean of the two sets' scores) | .646 | .505 | .302 | **.508** | **.364** | .599 | .095 |
| `code_shuf` | .510 | .218 | .176 | .116 | .075 | .108 | .047 |

How to read it: training on anything sensible lifts arithmetic to .62 to .67, including `words`, which has no arithmetic in it. Most of this is the minus sign (negative answers .29 to .47
or more). Compare with `words` and `code_shuf`, not with the base model.

Greedy decoding, lenient reading (the headline numbers):

| Core | `code_test` | with arithmetic | no arithmetic | mutated | `code_new` (held-out families) | `code_long` |
|---|---|---|---|---|---|---|
| none | .141 | .097 | .153 | .066 | .088 | .088 |
| `arith` | .159 | .083 | .203 | .086 | .097 | .087 |
| `words` | .163 | .097 | .195 | .097 | .090 | .107 |
| `code_shuf` | .109 | .051 | .105 | .062 | .046 | .107 |
| `code` | .337 | .235 | .411 | .252 | .109 | .208 |
| `code`, 200 steps | .505 | .381 | .593 | .437 | .093 | .292 |

**What is learned.** After 50 steps the large gains are in programs that move or compare values: `flatten` 0 to .62, `removeDuplicates` 0 to .67, `sortArray` 0 to .61,
`searchBinary` .12 to .76. Programs that accumulate a computed number hardly move: `dotProduct` .04 to .08, `sumIfDivisible`, `subtractProductAndSum` and `romanLookup` 0 to 0
(9 to 34 questions per family, so single families are rough).

**More variety does not buy generality** (single LoRAs, 200 steps, strict):

| Trained on | same families | held-out families | random programs |
|---|---|---|---|
| nothing | .072 | .054 | .116 |
| 8 families | .218 | .102 | .214 |
| 24 families | .325 | .094 | .258 |
| 69 families | .493 | .090 | .307 |
| 69 families + random programs | .426 | .088 | .641 |
| random programs only | .118 | .060 | .703 |

## 3. Overlap in weight space

Every number is an inner product between independent sets, divided by the two noise-free lengths. So a cosine here is an estimate for the ideal updates and does not
shrink because a core is noisy.

| | arith | snip | words | code_ar | code_noar | code | code_shuf | arith_shuf |
|---|---|---|---|---|---|---|---|---|
| **arith** | 1 | **.31** | .085 | .093 | .054 | **.076** | .042 | .093 |
| **snip** | .31 | 1 | .066 | .22 | .17 | .22 | .11 | .06 |
| **code** | .076 | .22 | .15 | .56 | .81 | 1 | .37 | .05 |

- With `words` and both shuffled controls partialled out, `arith` x `code` is .054. With `snip` also partialled out it is -.001. For `arith` x `code_ar`: .078, then .020.
  So the shared part is calculation, as met in code form, and it is small.
- The updates do live in similar *input* subspaces: the 32 strongest input directions of the arithmetic core (of 896) hold 29% of the code core, where chance is 3.4%. But they hold 32% of the
  `words` core too. This is where activations are large, whatever the task. On the output side it is 10%, chance 2.1%, `words` 9%.
- By depth, `arith` x `snip`: .24 in layers 0 to 7, .35 in 8 to 15, **.54** in 16 to 23. English and code sums are read differently and finished similarly. `arith` x `code` stays between .07 and .10.

The late part has a high cosine but carries little of the gain. Layers 0 to 7 of the arithmetic core alone give arithmetic .800 and sums-as-code .548, layers 16 to 23 alone .602 and .417 (base .574 and .402).

### Named parts

Gradient of each task's loss with respect to a gain on every neuron and head of the base model, noise removed in the same way:

| neurons | arith | snip | words | code_ar | code_noar | code_shuf |
|---|---|---|---|---|---|---|
| arith | 1 | .38 | .09 | .24 | .13 | .17 |
| snip | .38 | 1 | .02 | .73 | .58 | .57 |

Here everything that looks like code goes together, even with shuffled answers (.57 to .84). These gains are mostly about being in a code question, such as n5.2256 (down) and n0.1375 (up), which lead for
every code task. Shared by the three tasks with arithmetic and weak elsewhere: n19.1808 (writes the minus sign) and n1.1711 ("this is a digit"), both known from `climb/`. They matter
far less in programs. The 16 hand-made gains of `climb/` lift arithmetic to .655 and sums-as-code to .464, and leave code at .073.

## 4. Does the overlap do anything?

**Removing one skill** (strict accuracy). A random update with the same size per matrix changes nothing at any dose.

| | arithmetic | sums as code | code | programs with arithmetic |
|---|---|---|---|---|
| code | .628 | .485 | .337 | .239 |
| code - 0.25 arith | .355 | .423 | .341 | .239 |
| code - 0.5 arith | **.136** | .353 | **.330** | .232 |
| code - 1 arith | .005 | .233 | .298 | .197 |
| code - 1 snip | .151 | .025 | .195 | .096 |
| code - 0.5 random | .628 | .485 | .341 | .246 |
| arith | .830 | .597 | .115 | .081 |
| arith - 0.5 code | **.827** | .026 | **.000** | .000 |
| arith - 1 code | .240 | .000 | .000 | .000 |

The code model does not route its computing through what the arithmetic core improves. It depends more on the code form of the sums. Subtracting an update is a crude tool: on the plain base
model, half the arithmetic core subtracted breaks every task. What the table shows is that the code core protects code from that.

**Adding.** arith + code gives .822 on arithmetic and .306 on code, so the two fit side by side with a small loss. But programs with arithmetic get no better: .239 with code alone, .222 with
arith added, .119 with snip added. With `code_ar`: .287, .279 with arith, .156 with snip. Being good at sums is not what is missing there.

**Cutting.** Split the code core row by row into the part along the arithmetic core (2.8% of its energy) and the rest. The rest keeps all of code (.335) and none of the help for arithmetic (.575, base .574).
The 2.8% alone gives arithmetic .652. So the small overlap is real and is the whole channel to arithmetic. The `words` core does the same job through its own small part.

**Which matrices** (integrated gradients, `ig.py`): all cores work mainly through the input side of the MLPs (50 to 63%) and layers 0 to 15. This profile is similar for every pair of tasks, related or not, so sharing layers
says little about sharing a mechanism.

## 5. Train a predictor, then analyse it

44 updates were trained on random mixtures of ten kinds of data. Predict the loss on each skill for a mixture that was left out:

| R² | arithmetic | sums as code | programs with arithmetic | programs without | words |
|---|---|---|---|---|---|
| training recipe | .75 | .86 | .82 | .64 | .65 |
| size of the update | .07 | .18 | -.09 | -.09 | -.06 |
| update matrices (linear) | .49 | .58 | .64 | .63 | .62 |
| gain on every neuron | .74 | .81 | .64 | .56 | .78 |
| neurons at the first answer position | .64 | .56 | .65 | .74 | .79 |
| shuffled losses | -.06 | -.11 | -.12 | -.07 | -.07 |

Inside the predictors:

- The weight direction that predicts arithmetic has cosine .40 with the one for sums-as-code, .21 with programs with arithmetic, .15 with programs without, .17 with words.
- Over all neurons, how well a neuron tracks arithmetic says nothing about how well it tracks programs with arithmetic (correlation .08). Of the 200 best neurons for each, 1 is shared.
- Over the mixtures the two losses are uncorrelated (-.02): a mixture that is good for one is not better or worse for the other.
- Effect of the data (linear fit): each kind of data improves its own skill. None of the five arithmetic kinds moves programs with arithmetic (all within .02 in log loss), and arithmetic programs do not move arithmetic (-.01).

This agrees with the geometry and does not depend on it. As in `climb/`, these predictors show what goes along with a skill, not what causes it. They were not tested as edits here.

## 6. What this does not show

- "Coding ability" here is predicting outputs in one step, on short programs, in a model that learns the families and not execution. A model that really runs code in its head could
  well use its arithmetic, and the overlap could be larger. The same holds for writing code, which was not tested.
- Cosine .08 is small, not zero, and in this space unrelated tasks also have about .03 to .09.
- The arithmetic core of this folder is trained without the space before the answer and with the loss on the answer only, unlike G50 in `climb/`. They were not compared directly.
- `arith` cores are noisier than the others (.81 to their ideal). The noise is removed from the cosines but not from the accuracies.
- Accuracies have a standard error of about 1.2 points on code (1,500 questions) and 2 on programs with arithmetic (544). Predictor results rest on 44 mixtures.
- Strict and lenient scores differ mostly for the untrained model (.082 and .141 on `code_test`).

## Files

| | |
|---|---|
| `families.py`, `make_bench.py` | the benchmark and the matched tasks. `python make_bench.py OUTDIR` |
| `rand_programs.py`, `pilot2.py` | random programs, and the variety test |
| `lib_code.py` | tokens, strict and lenient scoring, LoRA sets with sliced windows |
| `baseline.py`, `cores.py` | untrained model, mean updates |
| `geometry.py`, `neurons.py` | overlap of updates, of neuron and head gradients |
| `transfer.py`, `extra.py`, `ig.py` | cores on every task, sums, cuts, removal, layers, integrated gradients |
| `mixes.py`, `predictor.py` | section 5 |
| `boot.sh`, `run_all.sh`, `up.py` | pod setup, the whole run (about 2 hours on an RTX 4090), upload |
| `results/` | tables and logs |

The benchmark files were built with Python 3.12. Other versions give the same questions, but may count executed lines differently.
Cores (mean of both sets) are in the Hugging Face repo `mild-rgb/qwen2.5-0.5b-arith-lora` under `code_sft/cores/`.
