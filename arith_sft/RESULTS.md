# How the arithmetic LoRAs work: results of two experiments

15 December 2026. This is a markdown copy of the shareable document at https://claude.ai/artifact/LuGqszqHGoTcm3wBSodyZE

## Summary

A 50-step arithmetic LoRA on Qwen2.5-0.5B is mostly one shared weight update, read through a random 16-dimensional window, and it is switched on at every token. Two experiments on 190 such LoRAs reach this picture from opposite sides: the first looks at what a LoRA does to activations, the second at the weights alone.

```
                      one LoRA, one adapted layer

  input x ──►  A  (16 × d_in)  ──►  B  (d_out × 16)  ──►  added to the layer's output
               │                    │
               │                    └─ starts at zero and carries the learning.
               │                       It ends up close to G · Aᵀ: one shared
               │                       update G, seen through whatever A is.
               │
               └─ starts random and is still 99.8% its starting value.
                  A random A passes every token equally, so the LoRA
                  never switches off.

  weight update:   dW  =  B · A   ≈   G · Aᵀ · A
                                      │   └──── random window, different for every seed
                                      └──────── shared update, the same for all 190 LoRAs
```

| Experiment | Question | Finding | Key number |
| --- | --- | --- | --- |
| 1 | Does a LoRA fire only on arithmetic? | It fires on every token of every kind of text. | Its output is 0.8% to 1.3% of the layer's output on every token type |
| 1 | Does `A` point at the attention sink or the chat-format tokens? | Neither. `A` is still its random start. The small learned change points at places where a number is about to be written. | cos(`A`, start) = 0.998. Gain of the change: 103 just before the first answer digit, 8.7 at the sink |
| 1 | Does the attention sink matter? | Yes, through `B`, but the effect is redundant. | LoRA on at the first token only: 36% of the gain. LoRA on everywhere else: 98% |
| 2 | Can a classifier tell LoRA weights from noise? | Yes, perfectly. The stable signal is on the output side of the update. | 100% after 2 training examples. Output-side similarity 0.56 between LoRAs, 0.006 between noise samples |
| 2 | What is the classifier detecting? | A few output directions that all LoRAs write to, which is one shared update `G`. | `B` predicted from `A` alone: R² 0.53 on held-out LoRAs |
| 2 | Is the shared update the mechanism? | A LoRA that was never trained, built from `G` and a fresh random `A`, works as well as a trained one. | 80.6% never trained, 80.2% trained, 52.6% base |

The accuracy figures come from three slightly different evaluation setups. Each number in this document is labelled with its setup, and the setups are listed at the end of the training setup section.

## Training setup of the 190 LoRAs

All 190 LoRAs use the same 50-step recipe on the same 6,400 examples, and only the random seed differs. The script is `arith_sft/train_many.py`, and the recipe comes from `arith_sft/config.yaml`.

### The model and the adapters

The base model is Qwen2.5-0.5B-Instruct, which has 24 layers and a hidden width of 896. It stays frozen. Each layer has seven linear maps, and every one of them gets a rank-16 adapter, so a LoRA has 24 × 7 = 168 adapted modules.

```
  adapted layer output  =  W·x  +  (alpha / r) · B·A·x          alpha / r = 32 / 16 = 2
                           │       └─ the LoRA.  A is 16 × d_in,  B is d_out × 16
                           └─ frozen base weight

  at the start:  A = small random numbers (drawn from the seed),  B = 0,  so the LoRA adds nothing
```

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, frozen, 16-bit (bf16 on the L4 GPU used) |
| Method | LoRA, rank 16, alpha 32, dropout 0, LoRA weights in 32-bit |
| Adapted modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention) and `gate_proj`, `up_proj`, `down_proj` (MLP) in all 24 layers: 168 modules |
| Trainable parameters | 8.8 million, about 35 MB per adapter |
| Training steps | 50, at batch size 128 |
| Training examples | 6,400: the first 6,400 of the shuffled 100,000-example training set, identical for every LoRA |
| Seed | LoRA k uses seed k for both the starting `A` and the order of the 6,400 examples |
| Optimiser | AdamW, learning rate 2e-4, weight decay 0.01, gradient clipping at 1.0 |
| Schedule | Cosine decay after a 1-step warmup (3% of 50 steps) |
| Loss | Next-token loss on the assistant's reply only; the question is masked |
| Time | About 30 seconds per LoRA on one NVIDIA L4, about 95 minutes for all 190 |

The input and output widths differ by module type, which matters in Experiment 2. `q_proj` and `o_proj` are 896 to 896, `k_proj` and `v_proj` are 896 to 128, `gate_proj` and `up_proj` are 896 to 4,864, and `down_proj` is 4,864 to 896.

### Fifty steps is a very short run

Each LoRA sees 6,400 examples once, which is 6.4% of the 100,000-example training set. The full recipe in `config.yaml` is one epoch of about 781 steps, so these LoRAs stop after about one sixteenth of it. This is why `A` has had little time to move from its random start, and the findings below should be read as findings about short training.

### The data

Every example is one arithmetic question and a fixed-format answer, with no working shown and no system prompt.

```
<|im_start|>user
what is 816 - 43586<|im_end|>
<|im_start|>assistant
The answer is -42770.<|im_end|>
                                   loss covers the assistant's reply: "The answer is -42770.<|im_end|>"
```

- **Operations.** Addition and subtraction of numbers with 1 to 5 digits, multiplication with 1 to 3 digits, and exact division with a 1 to 4 digit quotient and a 1 to 2 digit divisor. In the full training set the mix is about 30% +, 30% −, 21% × and 20% ÷.
- **Negative answers.** About half of the subtractions have a negative answer, because that was the untuned model's weakest spot.
- **Phrasing.** 60% of questions use the wording `what is a+b`. The other 40% use variants such as `Compute a * b` or `a/b=?`.
- **Splits.** Validation has 2,000 questions from the same distribution. The test set is 1,600 questions from the original baseline evaluation, and a harder set of 400 has longer numbers than anything in training. No question appears in two splits.

### What the LoRAs achieve

Fifty steps are enough to lift accuracy by 20 to 30 points. The 190 LoRAs are very consistent: validation accuracy at the end of training averages 76.8%, with a range of 74.0% to 79.8%.

| Split | Base model | One LoRA (seed 0) | Mean of all 190 weight updates |
| --- | --- | --- | --- |
| Validation, first 500 questions (%) | 48.2 | 76.8 | 79.0 |
| Test, 1,600 questions (%) | 50.1 | 70.8 | 71.7 |
| Harder set, 400 questions (%) | 11.0 | 40.3 | 41.7 |

These figures are from `runs/many190/mean_log.txt`, with the update merged into the 32-bit weights. The per-LoRA scores logged during training used the same 500 questions under bf16. Scoring is the same everywhere: the reply is started with "The answer is ", decoding is greedy for 10 tokens, and the first integer in the output must equal the answer.

### How accuracy is measured

Three evaluation setups appear in this document, and the base model scores differently in each. Comparisons are only made within one setup.

| Setup | Used for | Questions | Precision and decoding | Base model (%) | Trained LoRA (%) |
| --- | --- | --- | --- | --- | --- |
| Training-time | The table above | First 500 of validation | 32-bit merged weights, Hugging Face `generate` with the model's default settings | 48.2 | 76.8 |
| Experiment 1 | Position-masking tests | All 2,000 of validation | 32-bit, RTX 4090, plain greedy decoding | 54.9 | 81.8 (mean of seeds 0 to 7) |
| Experiment 2 | Never-trained LoRA test | First 500 of validation (first 200 for LoRA 0) | 32-bit, CPU, greedy, repetition penalty off | 52.6 | 80.2 (LoRA 1) |

Both experiments ran in full 32-bit precision. The 54.9% and 52.6% base scores differ in the number of questions (2,000 against the first 500), not in precision. On 500 questions one standard error is about 2.2 points, so the two are consistent. The training-time setup leaves `generate` on the model's defaults, which include a repetition penalty according to a note in `classify_noise.py`; that is the likely reason its scores are lower.

## Experiment 1: the LoRAs are always on

Each LoRA adds about 1% to every adapted layer's output on every token of every kind of text, and its `A` matrices do not single out the attention sink or the chat-format tokens. The full report is [Are the arithmetic LoRAs always on?](https://claude.ai/artifact/XSBKUwmXrSMse2aAz4fFWp)

### What was measured

The base model was run once over 338 short texts (9,415 tokens): training-style arithmetic prompts, ordinary chat, prose, code and plain sums. The input to every adapted layer was saved and passed through all 190 LoRAs. Two quantities are reported per token.

- **Relative output.** The size of the LoRA's output, 2·B·A·x, as a percentage of the base layer's output W·x.
- **Gain.** How strongly a matrix responds to this token's activation compared with a matrix that has no preferred direction. A gain of 1 means no preference.

### A LoRA fires at the same strength everywhere

A single LoRA's output is 0.8% to 1.3% of the layer's output on every token type, so it never switches off. Arithmetic tokens get at most 1.6 times what prose gets. The one outlier is the first token of the sequence, at 2.9%.

| Token type | One trained LoRA (%) | Same LoRA with `A` reset to its random start (%) | Shared part of all 190 LoRAs (%) |
| --- | --- | --- | --- |
| Prose | 0.8 | 0.8 | 0.43 |
| Code | 0.8 | 0.8 | 0.48 |
| Chat, assistant reply text | 0.8 | 0.8 | 0.49 |
| Chat, user text | 0.9 | 0.8 | 0.58 |
| Arithmetic question, digits | 1.0 | 0.9 | 0.76 |
| Arithmetic question, operator | 1.1 | 0.9 | 0.85 |
| Prefill "The answer is " | 1.3 | 1.0 | 1.11 |
| Answer digits | 1.0 | 0.9 | 0.78 |
| First token of the sequence (the sink) | 2.9 | 2.9 | 2.36 |

Values are means over all 190 LoRAs and all 168 modules. The middle column explains the flat response: a random `A` passes every input equally, and `B` on a random `A` already produces almost all of the output. The learned change in `A` only adds the small lift on arithmetic tokens.

### `A` is still its random start

The trained `A` has cosine 0.998 with its starting value, which can be rebuilt exactly from the seed. The learned change, dA = `A` minus its start, is about 5% of `A`'s size (12% in `down_proj`). The trained `A` has a gain of 1.0 to 1.2 on almost every token type, which means it points nowhere in particular.

| Version of the LoRA | Validation accuracy (%) |
| --- | --- |
| Base model, no LoRA | 54.9 |
| Trained `B` with trained `A` | 81.8 |
| Trained `B` with `A` reset to its random start | 80.9 |
| Trained `B` with only the learned change dA | 60.1 |

Accuracy is in the Experiment 1 setup: 2,000 validation questions, 32-bit, mean of seeds 0 to 7. Resetting `A` costs 0.9 points, so `A` is close to random in function as well as in its weights.

### The small learned change in `A` points at "a number comes next"

The learned change is small but strongly directed, and it points at arithmetic content. Its gain is highest on the last prefill token, where the next token is the first digit of the answer, and lowest at the sink.

```
  gain of the learned change dA along one training prompt      (1 = no preference, one block = 5)

  <|im_start|>   ██ 9                        <- first token, the attention sink: lowest in the prompt
  user           ████ 18
  \n             █████ 24
  what is        █████ 24
  27 + 82        ██████ 31                   digits 31, operator 29
  <|im_end|>     ███ 13
  \n             ██████ 32
  <|im_start|>   ██ 11
  assistant      █████ 25
  \n             ██████████ 51               <- the model must now write "The"
  The            ██████ 28
   answer        ██████ 31
   is            ████████████ 62
   (space)       █████████████████████ 103   <- the next token is the first answer digit
  1              █████████ 43                first answer digit
  0 9            ███████ 34
  .              █████ 26
  <|im_end|>     ██ 11
```

For comparison, the same gain is 3.7 on prose, 4.3 on code, 5.8 on chat reply text, 11 on digits inside ordinary text and 24 on digits in plain sums without the chat template. The special tokens `<|im_start|>` and `<|im_end|>` score 11 to 13 away from the first position. The effect is strongest in `down_proj`, where the gain on the prefill reaches 157.

### The attention sink matters through `B`, and it is redundant

The first token is a textbook attention sink, and the LoRAs do use it, but through `B` and not through `A`. In the base model its residual norm is about 1,700 through the middle layers, against 10 to 40 for other tokens. Later tokens put roughly 40% to 75% of their attention on it in layers 3 to 21.

| Measure | At the sink | At other arithmetic tokens |
| --- | --- | --- |
| Gain of the learned change in `A` | 8.7 | 11 to 103 |
| LoRA output relative to the layer output, all modules (%) | 2.9 | 0.9 to 1.5 |
| Same for `v_proj` only (%) | 11.2 | 1.5 to 2.5 |
| Same for `k_proj` only (%) | 4.3 | 0.3 to 0.4 |
| Size of the base model's `v_proj` output | 3.8 | 8.0 |
| Size of the LoRA's `v_proj` output | 0.17 | 0.10 |

The LoRA is relatively largest at the sink, and the numbers are the same with `A` reset, so this is `B`'s doing. The first token is always `<|im_start|>` and sees nothing before it, so whatever the LoRA adds there is one fixed vector in every prompt. Every later token then reads that vector through attention.

### Where in the prompt the work is done

The effect is spread over every position and is heavily redundant. Any one group of positions gives part of the gain, and removing any one group costs little. In these tests the LoRA's output is kept only at the listed positions while the model answers.

| LoRA switched on at | One LoRA, mean of 8 seeds (%) | Mean of all 190 updates (%) | Share of the full gain |
| --- | --- | --- | --- |
| Nowhere (base model) | 54.9 | 54.9 | 0% |
| Everywhere | 81.8 | 83.2 | 100% |
| First token only (the sink) | 64.6 | 64.8 | 36% |
| Other chat-format tokens only | 61.4 | 61.4 | 24% |
| Question only | 71.6 | 72.6 | 62% |
| Prefill and answer only | 66.6 | 67.3 | 44% |
| Question, prefill and answer | 80.5 | 82.0 | 95% |
| Everywhere except the first token | 81.3 | 83.0 | 98% |
| Everywhere except the question | 76.2 | 77.1 | 79% |
| Everywhere except prefill and answer | 71.5 | 72.2 | 62% |

Accuracy is in the Experiment 1 setup, and the share column uses the one-LoRA figures. The spread across the 8 seeds is under 1 point in every row. The shares add to more than 100% because the position groups overlap in what they fix.

Nearly all of the first-token effect comes from `v_proj` in the early layers. With the LoRA on at the first token only, `v_proj` alone gives 60.7% and layers 0 to 3 alone give 60.1%.

### Much of a LoRA acts like a fixed bias

A LoRA reduced to one constant vector per layer keeps about 84% of its accuracy gain (22.3 of 26.6 points). In this test every layer's LoRA is fed the average activation instead of the real one, so its output is identical at every token.

```
  accuracy, Experiment 1 setup, mean of seeds 0 to 3

  base model                           54.9  ███████████
  full LoRA                            81.5  ████████████████
  constant vector per layer only       77.1  ███████████████
  input-dependent part only            78.3  ████████████████
                                             one block = 5 points
```

Either half is nearly enough alone. In the activations, about 39% of a LoRA's output energy is one fixed vector that is the same for every token, and 57% for the shared part of the 190 LoRAs.

### Which questions improve

The biggest change is on subtractions with a negative answer, which go from 5.5% to 88.5%. Addition goes from 69% to 93%, multiplication from 59% to 69% and division from 55% to 74%. The MLP adapters alone reach 79.8%, and the attention adapters alone 74.3%.

### Behaviour away from arithmetic

The weights fire everywhere, but the model's predictions barely move on prose and code, and move a lot inside the chat format. The measure is the KL divergence between the base model's next-token prediction and the LoRA model's, averaged over 5 LoRAs.

| Text | KL (nats) | Top prediction changed (%) |
| --- | --- | --- |
| Code, no chat template | 0.01 | 4 |
| Prose, no chat template | 0.04 | 12 |
| Chat, assistant reply text | 0.24 | 13 |
| Chat, user text | 0.58 | 36 |
| Plain sums like 27+82=109 | 0.61 | 35 |
| Chat, the newlines after the role names | 3.8 | 63 |
| Arithmetic prompt, prefill "The answer is " | 9.3 | 53 |

On ordinary chat the change comes in through the chat-format tokens. With the LoRA on only at those tokens, the newline that opens the assistant's reply still shifts by 2.6 nats out of 3.1. With the LoRA on everywhere except those tokens, it shifts by 0.02. The same 1% push is harmless on free text and is amplified when the text looks like a chat turn.

## Experiment 2: a LoRA is one shared update read through a random window

A classifier that looks at which output directions a weight update writes to separates trained LoRAs from every kind of noise tried, and what it detects is one update shared by all 190. The full report is [How the arithmetic LoRAs work: one shared update through a random window](https://claude.ai/artifact/4GjVFYDdufMtBnt2dPtJoH)

### The question and the features

An earlier linear classifier on the raw weight update only ever found the mean LoRA, because two LoRAs are about 2% alike as raw weights. The reason is that each `A` is random, so two LoRAs read from unrelated input directions. This experiment uses a feature that ignores the input side.

```
  dW = 2 · B · A            the weight update of one module (d_out × d_in, rank 16)

  dW · dWᵀ    which output directions does the update write to?     <- main feature
  dWᵀ · dW    which input directions does it read from?            <- control
  dW          the raw update                                       <- the earlier linear classifier
```

A linear classifier on dW · dWᵀ is a quadratic classifier on the weights. All 190 LoRAs and all 168 modules were used, and each module was scaled to the same size so that overall size carries no information.

### Two LoRAs are alike on the output side only

On the output side two different LoRAs are 0.56 alike, against 0.006 for two noise samples. On the input side and as raw weights they are nearly unrelated.

| View of the update | Two LoRAs | Two noise samples | Ratio |
| --- | --- | --- | --- |
| Output side, dW · dWᵀ | 0.56 | 0.006 | 100 |
| Input side, dWᵀ · dW | 0.0066 | 0.0053 | 1.25 |
| Raw update, dW | 0.019 | 0.000 |  |

Values are the mean similarity between two different samples, as a median over modules, where 1 means identical. The raw-weight figure of 1.9% is what random windows predict: two unrelated 16-dimensional windows in an 896-wide input overlap by 16/896 = 1.8%.

### The classifier beats every step of the noise ladder

The classifier reaches 100% on held-out LoRAs after seeing two examples of each class. Each step of the ladder keeps more of a real LoRA's structure, so each is harder to tell apart.

| Step | Noise the classifier had to beat | Accuracy on held-out LoRAs |
| --- | --- | --- |
| 1 | The LoRA's own singular values, with random subspaces on both sides | 100% after 2 training examples |
| 2 | The real `B` with its output space randomly rotated, times a fresh random `A` | 100% after 2 training examples |
| Control | Step 2 noise against step 1 noise | 49%, which is chance, so nothing leaks through the spectrum |
| 3 | Real LoRAs with the mean update's top k output directions removed, against noise in the same remaining space | 100% for every k up to 64 |

The input-side and raw-weight classifiers also reach 100% against steps 1 and 2, but they are not stable. Two output-side classifiers fit on disjoint halves of the LoRAs have cosine 0.97. The same check gives 0.52 on raw weights and 0.09 on the input side.

### The shared structure is a handful of directions with a long tail

The shared output structure is wider than the mean update's top few directions, but it fades steadily and is nearly gone once 64 are removed.

```
  how much more alike real LoRAs are than matched noise, after the top k shared
  output directions are removed     (1.0 = no different from noise)

    k   energy left   ratio
    0      100%       53.7  ███████████████████████████
    1       68%       25.3  █████████████
    2       56%       15.9  ████████
    4       44%        9.1  █████
    8       34%        4.6  ██
   16       27%        2.7  █
   32       22%        1.8  █
   64       18%        1.4  ▌
                            one block = 2
```

These ratios pool all modules and use directions found on one half of the LoRAs and removed from the other, so the k = 0 row differs from the per-module median of 100 above. Removing the single top direction takes away 32% of a LoRA's energy and halves the ratio. About 18 shared output directions per module stand above the largest one found in noise, from 6 in `v_proj` to 25 in `gate_proj`.

### What the classifier reads

The classifier asks one thing: does this update write into the few output directions that all the LoRAs share? 94% of its matrix lies in the mean update's top 4 output directions per module, and 71% in the top one.

Read through the unembedding, the top directions in the last layers point at the minus sign and punctuation at one end, and at "answer" or "The" at the other.

| Module | One end | Other end |
| --- | --- | --- |
| Layer 23 `down_proj` | `The`, ` The`, ` answer`, `答案` | ` -`, ` -:`, `1` |
| Layer 22 `down_proj` | `-`, `/`, `(`, `_` | rare tokens |
| Layer 21 `o_proj` | `-`, `答案`, ` answer` | ` to`, `unction` |
| Layer 20 `o_proj` | ` -`, ` conf`, ` to` | `答`, `答案`, ` answer` |

This fits Experiment 1, where the largest single improvement is writing the minus sign on negative answers.

### `B` can be predicted from `A`

Given only a LoRA's `A`, one shared matrix `G` fit on other LoRAs predicts its `B` with R² 0.53 and cosine 0.73. This is the direct test of `B` = `G` · `A`ᵀ.

```
  R² of the predicted B on held-out LoRAs, by how many LoRAs were used to fit G
  (median over 168 modules)

  n = 10     0.15  ██████
  n = 20     0.22  █████████
  n = 40     0.32  █████████████
  n = 80     0.43  █████████████████
  n = 152    0.53  █████████████████████
                   one block = 0.025

  control: predicting B from another LoRA's A gives cosine −0.002, against 0.73
```

The fit had not levelled off at 152 LoRAs, so 0.53 is a lower bound on how much of `B` the shared update explains. By module type it runs from 0.47 in `gate_proj` to 0.61 in `v_proj`.

### A LoRA that was never trained works

A LoRA built from the shared update and a random `A` scores the same as a trained one. `G` is fit on the other 189 LoRAs, then read through an `A` that no training run produced: dW = `G` · `A`ᵀ · `A`.

| Variant | LoRA 0, first 200 questions (%) | LoRA 1, first 500 questions (%) |
| --- | --- | --- |
| Base model | 51.5 | 52.6 |
| Trained LoRA | 78.0 | 80.2 |
| Trained `B`, with `A` put back to its starting value | 76.0 | 79.2 |
| Never trained: `G` through that LoRA's own starting `A` | 76.5 | 80.4 |
| Never trained: `G` through a fresh random `A` | 77.5 | 80.6 |

Accuracy is in the Experiment 2 setup: validation questions, 32-bit on CPU, greedy decoding. One standard error is about 3 points on 200 questions and about 2 on 500, so the four LoRA rows cannot be told apart.

### Where `A` moved

`A` moves by 5% of its size, and 18% of that movement lies along a single direction: the top input direction of the shared update. Chance would be 0.1%.

| Module type | Size of the move, relative to `A` | Share of the move on the top shared input direction | Shared update carried by the starting `A` | By the cross term | By the move |
| --- | --- | --- | --- | --- | --- |
| `down_proj` | 11.7% | 34% | 7% | 14% | 79% |
| The other six types | 4.8% to 5.2% | 10% to 24% | 60% to 70% | 6% to 17% | 16% to 30% |
| All modules | 5.2% | 18% | 62% | 14% | 23% |

Values are medians over modules, so the last three columns need not add to 100%.

- **`down_proj` is the exception.** Its input is the 4,864-wide MLP hidden layer, so a random 16-dimensional window covers only 0.3% of it. There the model relies on moving `A` toward the useful direction, and that movement carries about 79% of the shared update.
- **Small but aligned.** The part of a LoRA that goes through the movement is about 1% of its energy (5% in `down_proj`), yet it carries about a quarter of what the LoRAs have in common.
- **The window still dominates elsewhere.** With `A` reset to its starting value, two LoRAs are 1.2% alike as raw weights, against 1.9% with the trained `A`.

## How the two experiments fit together

Both experiments describe the same object: one shared update `G`, cut down by each seed's random `A` to a 16-dimensional slice of the input. Experiment 1 sees its consequences in the activations, and Experiment 2 sees it in the weights.

```
  seed k ──────────► random A_k  (barely changes in 50 steps)
                          │
  6,400 examples ──► the training signal wants one update G, the same for every seed
                          │
                          ▼
                     B_k ≈ G · A_kᵀ                 Exp. 2: B predicted from A, R² 0.53
                          │
                          ▼
                     dW_k ≈ G · A_kᵀ · A_k          G seen through a random 16-dimensional window
                          │
        ┌─────────────────┼───────────────────────────────┐
        ▼                 ▼                               ▼
  a random window     G writes to a few            two seeds' windows
  has no preferred    output directions            barely overlap
  token                    │                              │
        │                  ▼                              ▼
        ▼             output side 0.56 alike,       raw weights only 1.9% alike
  fires on every      classifier 100%               (16/896 = 1.8% predicted)
  token at about 1%   (Exp. 2)                      (Exp. 2)
  (Exp. 1)
```

| Claim | Evidence from Experiment 1 | Evidence from Experiment 2 |
| --- | --- | --- |
| `A` stays at its random start | Cosine 0.998 with the start. Resetting it costs 0.9 points on 2,000 questions | `A` moves by 5.2% of its size. Resetting it costs 1.0 point on LoRA 1 and 2.0 on LoRA 0, both within noise |
| The small move in `A` is aligned, not noise | It points at the token just before the first answer digit, gain 103 | 18% of it lies on the shared update's top input direction, and it carries about 23% of the shared part |
| `down_proj` is where `A` moves most | The move is 12% of `A` there, and its gain on the prefill is 157 | The move is 11.7% there and carries 79% of the shared update |
| What the LoRAs share is on the output side | One constant vector per layer keeps 84% of the gain | Output-side similarity 0.56, with about 18 shared output directions per module |
| The shared update is about starting the answer and its sign | Negative subtractions go from 5.5% to 88.5%, and off-task changes enter at the chat-format tokens | Last-layer shared directions read as the minus sign and punctuation against "answer" and "The" |
| The shared update alone works as a LoRA | The mean of all 190 updates scores 83.2%, against 81.8% for one LoRA | `G` through a fresh random `A` scores 80.6%, against 80.2% for a trained LoRA |

In plain terms, 50 steps of training push every seed toward the same change to the model. Each seed can only express the part of that change that passes through its own random `A`, so the 190 LoRAs look unrelated as raw weights while doing nearly the same thing. Because a random `A` treats all inputs alike, that change is applied at every token, and the model's own attention and chat format decide where it has an effect.

## Caveats and open questions

- **Short training.** These LoRAs saw 50 steps each. In a longer run `A` may move further and the window picture may weaken. The longer adapters in the repo, such as `long3`, were not tested.
- **Accuracy setups differ.** The base model scores 54.9% in Experiment 1 and 52.6% in Experiment 2. The earlier always-on report puts this down to mixed precision, but `window_eval.py` runs in 32-bit, so the difference is the question sample: 2,000 questions against the first 500. This was not confirmed by re-scoring the first 500 in the Experiment 1 setup.
- **The window fit is a lower bound.** The shared update is estimated from at most 152 LoRAs, and the fit was still improving at that size.
- **Two LoRAs in the never-trained test.** It was run on LoRA 0 with 200 questions and LoRA 1 with 500, so differences of 1 to 2 points between its rows mean nothing.
- **Small off-task sample.** The prose, code and chat texts in Experiment 1 are a small hand-written sample, so those numbers are indicative.
- **Where the shared update comes from is untested.** The obvious guess is that `G` is what full fine-tuning would do in the same 50 steps.
- **One more noise step was proposed and not run.** Step 4 would build each noise sample by taking every module from a different LoRA.

## Code and data

Everything is on `main` in [mild-rgb/many-finetunes](https://github.com/mild-rgb/many-finetunes/tree/main/arith_sft) under `arith_sft/`. The numbers in this document were checked against the output files listed here. The one exception is the cosine of 0.998, which is recorded in the always-on README and agrees with the 5% movement measured in Experiment 2.

| What | Where |
| --- | --- |
| Training script and recipe | `train_many.py`, `config.yaml`, `make_dataset.py`, `README.md` |
| Training logs and per-LoRA accuracy | `runs/many190/log.txt`, `runs/many190/val.jsonl`, `runs/many190/mean_log.txt` |
| Experiment 1 scripts and outputs | [`always_on/`](https://github.com/mild-rgb/many-finetunes/tree/main/arith_sft/always_on): `out_firing_by_token_type.txt`, `out_by_position_and_layer.txt`, `out_sink.txt`, `out_gpu_position_masking.txt`, `out_bias_share.txt`, `out_kl.txt`, `out_kl_mask.txt` |
| Experiment 2 scripts | `classify_quadratic.py`, `summarize_quadratic.py`, `a_movement.py`, `window_eval.py`, `fetch_qwen_readout.py` |
| Experiment 2 outputs | [`runs/quad_clf/`](https://github.com/mild-rgb/many-finetunes/tree/main/arith_sft/runs/quad_clf): `summary.txt`, `window_eval_log.txt`, `a_movement_log.txt` |
| Follow-up: how many LoRAs it takes to recover `G`, and whether the classifier is a shortcut (it is not) | `recover_g.py`, `recover_g_controls.py`, `summarize_recover_g.py`, [`runs/recover_g/`](https://github.com/mild-rgb/many-finetunes/tree/main/arith_sft/runs/recover_g) (start with its `README.md`) |
| The 190 adapters, kernel matrices and classifier eigenvectors | Hugging Face repo `mild-rgb/qwen2.5-0.5b-arith-lora`, folders `many190/` and `quad_clf/` |
| The shareable version of this document | https://claude.ai/artifact/LuGqszqHGoTcm3wBSodyZE |
