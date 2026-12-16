# How arithmetic LoRAs work: the full research story

16 December 2026. This is a markdown copy of the document at https://claude.ai/artifact/3jXWJyX6u7ejNUB6WqrUGP

## The short version

A short LoRA that makes Qwen2.5-0.5B better at arithmetic does not build new arithmetic. The base model already contains circuits that compare, subtract and add. Fifty steps of training do three things: they teach the reply format, they push the model to actually write a minus sign, and they clean up the operand information that the existing circuits read.

The research reached this in two halves. The first half studied the weights of about 1,300 LoRAs and found that each one is the same shared update seen through a random filter. The second half studied the running model and found what that shared update acts on. Each chapter below answers the question the previous one raised.

```
  PART ONE: THE WEIGHTS                                 PART TWO: THE RUNNING MODEL

  190 LoRAs do the same job but look                    where is "this answer is negative" decided?
  unrelated (2% alike)
        |                                                     |
  A is random, B is trained              (Ch. 2)        in a comparator that the base model
        |                                               already has                            (Ch. 9)
  so a LoRA fires on every token         (Ch. 3)              |
        |                                               it compares digit by digit, using a
  every LoRA is one shared update G                     step and not a clock                   (Ch. 10)
  seen through its random A              (Ch. 4, 5)           |
        |                                               a second circuit computes digits and
  G measured at 3, 6, 12, 25, 50 steps   (Ch. 6)        borrows, and reuses the verdict        (Ch. 11)
        |                                                     |
  the jump from 3 to 6 steps is the                     the same circuit runs at 3 to 8 digits
  minus sign                             (Ch. 7)        and for addition; a correct verdict on
        |                                               one token repairs the base model       (Ch. 12)
  G is a format direction plus an                             |
  arithmetic direction                   (Ch. 8) ---->  bigger models are better, but the minus
                                                        sign fails at every Qwen size          (Ch. 13)
```

| Ch. | Question | Answer | Key number |
| --- | --- | --- | --- |
| 1 | What was trained? | 190 LoRAs, 50 steps each, same data, different seeds | Accuracy 54.9% for the base model, 81.8% with one LoRA |
| 2 | Why do the LoRAs look unrelated? | `A` stays at its random start and only `B` learns | `A` has cosine 0.998 with its start. Two LoRAs are 2% alike |
| 3 | Does a LoRA fire only on arithmetic? | No. It fires on every token of every text | Its output is 0.8% to 1.3% of the layer’s output everywhere |
| 4 | What do the LoRAs share? | One update `G`, read through each LoRA’s random `A` | A LoRA that was never trained scores 80.6%, a trained one 80.2% |
| 5 | How many LoRAs does it take to find `G`? | 8 for a working update, about 195 for a close match in weight space | The average of 8 LoRAs scores 80.6% |
| 6 | How does `G` change with training length? | It turns steadily and grows | 59.6%, 74.2%, 77.8%, 81.3%, 83.2% at 3, 6, 12, 25, 50 steps |
| 7 | What happens between 3 and 6 steps? | The model starts writing the minus sign | Negative-answer subtraction goes from 3.6% to 78.7% |
| 8 | What are the directions inside `G`? | A reply-format direction and an arithmetic direction | The arithmetic direction alone takes G3 from 59.6% to 78.9% |
| 9 | Where is the sign decided? | In a pretrained comparator. Training lifts its output over a threshold | The base model already separates negative from positive answers with AUC 0.92 |
| 10 | How does the comparator compare? | Digit by digit, with a step signal. A clock code is present but unused for the sign | Removing the step removes 54% to 78% of the signal. Removing the clock removes 0% to 3% |
| 11 | How are the result digits computed? | By layer 16 heads and MLPs 16 to 22, all pretrained, reusing the comparator’s verdict | The base model gets 91% to 96% of digits right when a > b |
| 12 | Does it hold at other lengths and for addition? | Yes. The base model fails on long negative results because its comparator fails | A correct verdict on one token lifts the base model from 0.285 to 0.807 |
| 13 | Are bigger base models better? | Yes, but none writes negative answers under this prompt | 54.9%, 63.2%, 65.8%, 76.0% for Qwen 0.5B to 7B. Negative answers 0% to 6% at every size |

Accuracy figures come from several evaluation setups, described near the end. Unless a chapter says otherwise, accuracy means all 2,000 validation questions with plain greedy decoding.

## Chapter 1. The training setup

The project studies many small LoRA adapters that all teach the same skill to the same small model. The skill is answering arithmetic questions directly, with no working shown.

### The model and the task

The base model is Qwen2.5-0.5B-Instruct. It has 24 layers and a hidden width of 896, and it stays frozen. Every training example is one question and one fixed-format answer, with no system prompt.

```
<|im_start|>user
what is 816 - 43586<|im_end|>
<|im_start|>assistant
The answer is -42770.<|im_end|>

  when the model is scored, the reply is started for it with "The answer is "
  (this start is called the prefill), the model writes up to 10 more tokens,
  and the first whole number it writes must equal the true answer
```

| Part of the data | Detail |
| --- | --- |
| Operations | Addition and subtraction of numbers with 1 to 5 digits, multiplication with 1 to 3 digits, exact division |
| Mix | About 30% +, 30% -, 21% x, 20% / |
| Negative answers | About half of the subtractions, because that was the untuned model’s weakest spot |
| Training set | 100,000 questions |
| Validation set | 2,000 questions from the same distribution. Almost every accuracy in this document is measured on it |
| Harder set | 400 questions with longer numbers than anything in training |

### What a LoRA is

A LoRA adds a small trainable detour next to a frozen weight matrix. The detour is two matrices, `A` and `B`.

```
   input x ----> [ frozen weight W ] ------------------------+
      |                                                      +--> layer output
      +--> [ A : 16 x d_in ] --> [ B : d_out x 16 ] -- x2 ---+

   A squeezes the input down to 16 numbers.   B expands those 16 numbers back out.
   At the start A is random and B is zero, so the detour adds nothing.

   The weight change made by one LoRA in one module is   dW = 2 * B * A
```

Each of the 24 layers has seven weight matrices: four in attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and three in the MLP (`gate_proj`, `up_proj`, `down_proj`). All of them get a detour, so one LoRA has 24 x 7 = 168 adapted modules and 8.8 million trainable numbers.

### The 190 LoRAs

All 190 LoRAs use the same recipe on the same data. Only the random seed differs, and the seed sets two things: the random starting `A` and the order of the examples.

| Setting | Value |
| --- | --- |
| Rank and scale | Rank 16, alpha 32, so the detour is multiplied by 2 |
| Steps | 50 steps at batch size 128 |
| Examples seen | 6,400, the same 6,400 for every LoRA |
| Optimiser | AdamW, learning rate 2e-4 with cosine decay and 1 warmup step |
| Loss | On the assistant’s reply only: “The answer is”, the sign and digits, the full stop and the end token |
| Cost | About 30 seconds per LoRA on one NVIDIA L4 GPU |

Fifty steps is a very short run. It covers 6.4% of the training set, about one sixteenth of the full one-epoch recipe. Every finding in this document is a finding about short training.

### What the training buys

Fifty steps lift validation accuracy by 25 to 30 points, and the 190 LoRAs are very consistent with each other.

| Model | Validation, first 500 questions (%) | Original test set, 1,600 questions (%) | Harder set (%) |
| --- | --- | --- | --- |
| Base model | 48.2 | 50.1 | 11.0 |
| One 50-step LoRA (seed 0) | 76.8 | 70.8 | 40.3 |
| Average of all 190 weight changes | 79.0 | 71.7 | 41.7 |
| One LoRA trained for the full epoch (781 steps; its validation score is on the first 1,000 questions) | 84.0 | 77.5 | 43.3 |

These numbers use the scoring that ran during training. Later chapters score all 2,000 validation questions with plain greedy decoding, and there the base model scores 54.9%. The section “Which accuracy number comes from which setup” explains the difference.

The starting question for everything that follows was: what do these 190 weight changes have in common, and how does that common part make the model better at arithmetic?

## Chapter 2. First look at the weights: A is random, B is trained

The first look at the 190 weight changes gave a puzzle. The LoRAs all do the same job, yet as raw numbers they look almost unrelated to each other.

### Two LoRAs are only 2% alike

The cosine between the weight changes of two different LoRAs is about 0.02, where 1 would mean identical and 0 unrelated. A LoRA can be split into a part that all LoRAs share and a part of its own.

```
  one LoRA's weight change, by energy

  |#|##############################################|
   ^                      ^
   shared with every      its own part: about 45 times larger,
   other LoRA (2%)        different for every seed
```

The ratio of own part to shared part is called `rho` in the rest of this document. For the 50-step LoRAs it is 45.5.

### The small shared part does the work

Averaging the 190 weight changes cancels the own parts and keeps the shared part. The average is only 16% the size of a single LoRA, yet it scores slightly better than any single LoRA (79.0% against 76.8% in the table above). So the 2% that is shared carries the skill, and the other 98% is close to harmless noise.

### Why the LoRAs look unrelated

`A` is still its random starting value after training. The trained `A` has cosine 0.998 with the random matrix it started from. `B` starts at zero, so everything in `B` was learned.

```
   before training        after 50 steps

   A = random             A = the same random matrix, moved by about 5%
   B = 0                  B = trained
```

Each seed has its own random `A`, so each LoRA reads the input through a different random 16-dimensional slice. Two random slices of an 896-wide space overlap by about 16/896 = 1.8%. That is where the “2% alike” comes from, as Chapter 4 confirms.

### The first classifier found nothing new

A linear classifier was trained to tell real LoRA weight changes from random noise. It succeeded, but when its weights were examined it had only rediscovered the average LoRA. That left two open questions, and each became its own experiment.

1. A random `A` cannot choose which tokens to respond to. Does a LoRA fire on every token, or does `A` point at something special such as the first token or the chat-format tokens? This is Chapter 3.
2. Is there structure in the weights beyond the average, which a classifier that looks at products of weights could find? This is Chapter 4.

## Chapter 3. The LoRAs are always on

A LoRA fires at about the same strength on every token of every kind of text. Its `A` does not point at the attention sink or at the chat-format tokens.

### The question

Two guesses were on the table. The first token of a sequence is an “attention sink”: it has a huge activation and later tokens put much of their attention on it, so a LoRA might work through it. The chat-format tokens `<|im_start|>` and `<|im_end|>` are the other natural target, because every training example has them in the same places.

### How it was tested

The base model was run over 338 short texts (9,415 tokens): arithmetic prompts, ordinary chat, prose, code and plain sums. The input to every adapted module was saved and fed through all 190 LoRAs. Two things were measured per token.

- **Relative output:** the size of the LoRA’s output as a percentage of the frozen layer’s output.
- **Gain:** how strongly a matrix responds to this token compared with a matrix that has no preferred direction. A gain of 1 means no preference.

Then, on a GPU, the LoRA was switched on at chosen token positions only, and accuracy was measured on all 2,000 validation questions.

### Finding 1: the same strength everywhere

| Token type | One trained LoRA, output as % of the layer’s output | Same LoRA with `A` reset to its random start |
| --- | --- | --- |
| Prose | 0.8 | 0.8 |
| Code | 0.8 | 0.8 |
| Arithmetic question, digits | 1.0 | 0.9 |
| Prefill “The answer is “ | 1.3 | 1.0 |
| Answer digits | 1.0 | 0.9 |
| First token (the sink) | 2.9 | 2.9 |

A random `A` passes every input equally, and `B` sitting on a random `A` already produces nearly all of the output. That is why the two columns match.

### Finding 2: A is random in function too

| Version of the LoRA | Validation accuracy (%) |
| --- | --- |
| Base model | 54.9 |
| Trained `B` with trained `A` | 81.8 |
| Trained `B` with `A` reset to its random start | 80.9 |
| Trained `B` with only the small learned change in `A` | 60.1 |

Putting `A` back to its random start costs 0.9 points. The starting `A` could be rebuilt exactly from the seed, which made this test possible.

### Finding 3: the small change in A points at “a number comes next”

The learned change in `A` is only 5% of `A`’s size, but it is strongly directed. It responds most at the last prefill token, where the next token is the first digit of the answer, and least at the sink.

```
  gain of the learned change in A along one training prompt   (1 = no preference)

  <|im_start|>   ##  9                      <- first token, the sink: lowest
  what is        #####  24
  27 + 82        ######  31
  <|im_end|>     ###  13
  assistant      #####  25
  The            ######  28
   answer        ######  31
   is            ############  62
   (space)       #####################  103   <- next token is the first answer digit
  1              #########  43
  0 9            #######  34
  <|im_end|>     ##  11

  for comparison: ordinary prose 3.7, code 4.3
```

So both guesses were wrong about `A`. It points at neither the sink nor the chat tokens.

### Finding 4: the sink does matter, through B, and it is not needed

The LoRA’s output is relatively largest at the first token (11% of the layer’s output in `v_proj`). The first token is always the same, so the LoRA adds one fixed vector there, and every later token reads it through attention.

| LoRA switched on at | Accuracy (%) | Share of the full gain |
| --- | --- | --- |
| Nowhere (base) | 54.9 | 0% |
| Everywhere | 81.8 | 100% |
| First token only | 64.6 | 36% |
| Question only | 71.6 | 62% |
| Prefill and answer only | 66.6 | 44% |
| Question, prefill and answer | 80.5 | 95% |
| Everywhere except the first token | 81.3 | 98% |

The shares add to more than 100% because the effect is redundant. Any group of positions gives part of the gain, and leaving any one group out costs little.

### Finding 5: much of a LoRA acts like a fixed bias

When every module’s LoRA is fed the average activation instead of the real one, its output is one constant vector per module. That constant alone keeps about 84% of the accuracy gain (77.1% against 81.5% for the full LoRA on the same four seeds).

### Finding 6: which questions improve, and what happens off-task

- The biggest gain is on subtractions with a negative answer: 5.5% to 88.5%. Addition goes from 69% to 93%, multiplication from 59% to 69%, division from 55% to 74%. This detail returns in Chapter 7.
- On prose and code the model’s predictions barely move (KL 0.04 and 0.01 nats). On chat replies they move more (0.24), and that change enters through the chat-format tokens.

### What it meant

A LoRA is not a detector that switches on for arithmetic. It is a small constant-like push applied everywhere, and the model’s own attention and the chat format decide where the push has an effect. The interesting structure had to be in `B`, which led to the second experiment.

## Chapter 4. The quadratic classifier and the shared update G

A LoRA is mostly one shared weight update, called `G`, read through that LoRA’s own random `A`. A classifier that compares the output sides of weight changes found this, and a LoRA that was never trained confirmed it.

### The idea: train a predictor, then open it up

This approach later became the project’s standing method, “predictor and analyse”: train a simple predictor on the weights, then study what the predictor relies on. The earlier linear classifier looked at the raw weight change `dW` and was blinded by the random `A`. The new classifier uses a feature that ignores the input side.

```
  dW = 2 * B * A              the weight change of one module

  dW * dW^T    which output directions does it write to?     <- main feature
  dW^T * dW    which input directions does it read from?     <- control
  dW           the raw change                                <- the earlier classifier
```

A linear classifier on `dW * dW^T` is a quadratic classifier on the weights. Every module was scaled to the same size, so overall size gives nothing away.

### Two LoRAs are alike on the output side only

| View of the weight change | Similarity of two LoRAs | Similarity of two noise samples |
| --- | --- | --- |
| Output side | 0.56 | 0.006 |
| Input side | 0.0066 | 0.0053 |
| Raw weights | 0.019 | 0.000 |

All LoRAs write to the same few output directions. They read from unrelated input directions, because each has its own random `A`.

### The noise ladder

The classifier had to tell real LoRAs from fake ones. Each step of the ladder makes the fakes more like real LoRAs.

| Step | The fake it had to beat | Accuracy on held-out LoRAs |
| --- | --- | --- |
| 1 | Noise with a real LoRA’s singular values but random directions | 100% after 2 training examples per class |
| 2 | A real `B` with its output space randomly rotated, times a fresh random `A` | 100% after 2 training examples per class |
| Control | Step 2 fakes against step 1 fakes | 49%, which is chance |
| 3 | Real LoRAs with the top k shared output directions removed, against noise in the space that is left | 100% for every k up to 64 |

### Opening the classifier

94% of the classifier’s matrix lies in the top 4 output directions of the average LoRA, per module. The classifier asks one thing: does this weight change write into the few output directions that all LoRAs share? About 18 shared directions per module stand above the noise level, with a long fading tail.

Read as vocabulary tokens, the top shared directions in the last layers point at the minus sign and punctuation at one end, and at “The” and “answer” at the other. This was the second hint, after Chapter 3, that the minus sign and the reply format are central.

### The window picture

If all LoRAs want the same update but each can only express the part that passes through its own `A`, then `B` should be predictable from `A`.

```
  every seed's training wants the same update:  G   (d_out x d_in, shared)

  a LoRA can only move B, so B settles at:      B_k  =  G * A_k^T        (roughly)

  its weight change is then:                    dW_k =  G * A_k^T * A_k
                                                        |   '----.----'
                                                        |   a random 16-dimensional "window",
                                                        |   different for every seed
                                                        the same for all 190 LoRAs
```

The test: fit one matrix `G` on some LoRAs, then predict the `B` of LoRAs it has never seen from their `A` alone. This explains 53% of the variance of the held-out `B` (cosine 0.73), and the fit was still improving at 152 LoRAs. Predicting `B` from another LoRA’s `A` gives nothing.

### A LoRA that was never trained works

A LoRA was built from `G` and a brand-new random `A` that no training run ever produced.

| Variant | LoRA 1, first 500 questions (%) |
| --- | --- |
| Base model | 52.6 |
| Trained LoRA | 80.2 |
| Trained `B`, with `A` reset to its start | 79.2 |
| Never trained: `G` through a fresh random `A` | 80.6 |

The rows with a LoRA cannot be told apart at this sample size (about 2 points of noise).

### Where A did move

`A` moves by 5% of its size, and 18% of that movement lies along one direction: the top input direction of the shared update. Chance would be 0.1%. The exception is `down_proj`, whose input is the 4,864-wide MLP hidden layer. A random 16-dimensional window covers only 0.3% of it, so there the movement of `A` carries about 79% of the shared update.

### How Chapters 3 and 4 fit together

```
  seed k ----------> random A_k  (barely changes in 50 steps)
                          |
  6,400 examples --> training wants one update G, the same for every seed
                          |
                          v
                     dW_k = G seen through the random window of A_k
                          |
        +-----------------+-------------------+
        v                 v                   v
  a random window    G writes to a few    two seeds' windows
  has no preferred   output directions    barely overlap
  token                   |                   |
        |                 v                   v
        v            output sides 0.56    raw weights only
  fires on every     alike, classifier    2% alike
  token (Chapter 3)  100%
```

The next question was practical: how many LoRAs does it take to pin down `G`, and is the classifier a faster way to get it than simply averaging?

## Chapter 5. How many LoRAs does it take to recover G?

The classifier is not a shortcut: it finds exactly what the plain average finds, at every sample size. And as a working update, the average of only 8 LoRAs is already enough, provided it is applied at the right scale.

### The question

Is training the quadratic classifier and reading its matrix a more data-efficient way to find `G` than averaging the LoRAs? This was tested directly.

### How it was tested

The 190 LoRAs were split once: 128 to estimate from, 16 to tune settings, 46 to test on. For n = 1, 2, 4, ... 128 LoRAs, `G` was estimated in several ways.

| Estimator | What it is |
| --- | --- |
| Mean | The average of the n weight changes |
| Window fit | Regression of `B = G * A^T` across the n LoRAs |
| Second moment | The sum of `dW * dW^T`, with no training at all |
| Classifier | The quadratic classifier from Chapter 4, against n or 512 noise samples |

### Result 1: the classifier finds exactly what the mean finds

The score is the share of an unseen LoRA’s energy that falls inside the estimated top-4 output directions. The best possible is 0.551.

```
  LoRAs used (n)        1      2      4      8     16     32     64    128
  mean                0.405  0.458  0.500  0.523  0.535  0.541  0.544  0.545
  second moment       0.405  0.458  0.501  0.524  0.536  0.542  0.545  0.547
  classifier (512)    0.405  0.458  0.501  0.524  0.536  0.542  0.545  0.547
```

The three agree to within 0.002 everywhere. The classifier also has no input side at all, so by itself it cannot give `G`. One LoRA alone already shows 0.405 of the possible 0.551, so the main output directions are visible from a single LoRA.

### Result 2: G as a full matrix needs the windows to cover the input space

Each LoRA shows 16 of the 896 input directions, so n LoRAs can show at most 16n/896 of `G`. Predicting an unseen LoRA’s `B` from its `A` follows that ceiling up to n = 32. Beyond that the window fit pulls ahead of the mean (0.51 against 0.43 at n = 128) and is still rising.

### Result 3: as a working update, 8 LoRAs are enough

An untrained LoRA was built from the estimate and a fresh random `A`, then scored on all 2,000 validation questions (base 54.9%, trained LoRAs 81.8%).

```
  LoRAs averaged (n)       1     2     4     8    16    32    64   128
  accuracy (%)           62.4  73.0  78.4  80.6  81.6  82.0  82.3  82.3

  n = 8:   ################  80.6    already close to a trained LoRA
  n = 16:  ################  81.6    matches a trained LoRA (81.8)
```

Three lessons came with this.

- **Scale matters more than the estimator.** The methods that predict `B` best also shrink the update, and that costs accuracy (79.2% for the window fit against 82.3% for the mean at n = 128).
- **Weight-space accuracy is a poor guide to function.** At n = 8 the estimate is far from `G` as a matrix, yet it works.
- **The input side of G is still needed.** In a control, `B` was built from one random `A` and read through a different one. The size and output directions stay the same, but accuracy falls to 54.5% at n = 128, which is no gain at all.

A likely reading, not tested, is that the useful part of `G` lies along the few directions that real activations occupy. Estimation error is spread over all 896 input directions and mostly misses them.

## Chapter 6. Halving the training steps: 50, 25, 12, 6, 3

The shared update `G` was measured at five training lengths. Its accuracy rises from 59.6% at 3 steps to 83.2% at 50 steps, and most of that rise happens between 3 and 6 steps.

### Why shorter training

If `G` is the thing that matters, then watching how `G` changes as training gets longer should show the skill being built. Training is cheap here, so the plan was to halve the step count again and again and get a clean `G` at each length.

### How clean is an average of n LoRAs?

Each LoRA is the shared part plus its own part, and averaging n of them shrinks the own part by n. That gives a simple formula for how close the average is to the true `G`.

```
  one LoRA:     |#|##############################################|   1 part shared, rho parts own
  mean of n:    |#|## own part divided by n ##|

  cosine(mean of n LoRAs, true G)  =  1 / sqrt(1 + rho / n)

  LoRAs needed for cosine 0.9      =  4.26 * rho
```

`rho` can be measured from the LoRAs alone, with no reference `G`. The formula was checked by averaging two separate groups of LoRAs and comparing the two averages. Formula and measurement agree to three decimals.

### A trial at 25 steps

32 LoRAs were trained for 25 steps, with everything else unchanged. LoRA k at 25 steps uses the same seed as LoRA k at 50 steps, so it starts from the same `A` and sees the first half of the same batches.

- About 195 LoRAs are needed for cosine 0.9 at 25 steps, against 194 at 50 steps. Halving the steps did not change the curve.
- The last stretch is expensive: cosine 0.8 takes 81 LoRAs, 0.9 takes 195, 0.95 takes 424.
- `G` at 25 steps points almost the same way as at 50 steps (cosine 0.958) and is 21% smaller.
- 8 LoRAs are enough to estimate `rho` and so to predict the 195.

### The full programme

For 12, 6 and 3 steps, a pilot of 16 LoRAs measured `rho`, and then enough LoRAs were trained to reach cosine 0.9. The pilots predicted the final counts within 2%. In total 1,052 new LoRAs were trained in 33 minutes on one RTX 5090, for about $0.95. Together with the earlier ones this gives 1,274 LoRAs across the five step counts.

```
  steps  examples   LoRAs trained               accuracy of G on 2,000 questions (base 54.9%)
         seen       (cosine with true G)
     3      384     ##################  350  (0.902)      #                59.6%
     6      768     ###############     294  (0.901)      ########         74.2%
    12    1,536     ############        231  (0.901)      #########        77.8%
    25    3,200     ##########          199  (0.901)      ###########      81.3%
    50    6,400     ##########          200  (0.903)      ###########      83.2%
                                                          (bar = gain over the base model)
```

Shorter training needs more LoRAs because a 3-step LoRA is noisier relative to its shared part (`rho` 80 at 3 steps, 45 at 50).

### How G is applied from here on

From this chapter on, `G` at s steps means the plain average of `2 * B * A` over all LoRAs trained for s steps. It is added to the base weights as one dense matrix per module. No random `A` is involved. The earlier habit of reading `G` through a fresh random `A` (Chapters 4 and 5) was dropped at the project owner’s request, since it was only a research device. The names G3, G6, G12, G25 and G50 are used below.

### Results

| Steps | One LoRA, mean of 8 seeds (%) | G (%) | Size of G relative to G50 | Cosine with G50 |
| --- | --- | --- | --- | --- |
| 3 | 58.3 | 59.6 | 0.25 | 0.66 |
| 6 | 72.1 | 74.2 | 0.35 | 0.77 |
| 12 | 75.6 | 77.8 | 0.54 | 0.87 |
| 25 | 79.4 | 81.3 | 0.79 | 0.96 |
| 50 | 81.8 | 83.2 | 1 | 1 |

- **G beats a single LoRA** by 1.3 to 2.2 points at every step count. Removing a LoRA’s own noise helps a little.
- **Half the LoRAs give the same accuracy** within 0.2 points, so the noise left at cosine 0.9 does not affect these numbers.
- **The plain average is the right size.** Scaling it up or down does not help. Multiplying by 16 or more gives 0%.
- **Size is not the difference between short and long training.** G3 scaled up 4 times, to the size of G50, scores 43.7%, which is below the base model.
- **Each doubling of steps turns G by about the same angle** (cosine 0.96 between neighbours) and makes it 1.3 to 1.5 times larger.

### The surprise: subtraction arrives between 3 and 6 steps

| Model | + (%) | - (%) | x (%) | / (%) | All (%) |
| --- | --- | --- | --- | --- | --- |
| Base | 69.3 | 36.3 | 58.8 | 55.0 | 54.9 |
| G3 | 79.1 | 41.1 | 57.1 | 60.7 | 59.6 |
| G6 | 85.5 | 82.5 | 62.6 | 65.1 | 74.2 |
| G12 | 89.8 | 87.1 | 65.6 | 67.8 | 77.8 |
| G25 | 92.6 | 90.1 | 68.2 | 73.4 | 81.3 |
| G50 | 93.4 | 92.5 | 70.5 | 75.4 | 83.2 |

Subtraction doubles between 3 and 6 steps (41% to 83%). Everything else improves gradually. The next chapter asks what exactly differs between the G’s and which of those differences matter.

## Chapter 7. What differs between the G’s: the minus sign

The jump between 3 and 6 steps is the model learning to write a minus sign. Longer training makes `G` better because of where it points, not because it is bigger, and the useful difference is a few directions per module spread over every layer.

### How it was tested

Every experiment builds some mixture of the five G’s, adds it to the base model and scores it on the 2,000 validation questions. Seven methods were used, from cheap to specific: question breakdown, direction against size, paths between G’s, module swaps, singular directions, gradient attribution, and a causal check of the attribution. In all, 573 mixtures were scored in 58 minutes for about $1.35.

### Finding 1: the jump is the minus sign

Of the 291 questions gained between 3 and 6 steps, 190 are subtractions with a negative answer.

| Model | Subtraction, answer below zero (253 questions, %) | Everything else (1,747 questions, %) |
| --- | --- | --- |
| Base | 5.5 | 62.0 |
| G3 | 3.6 | 67.7 |
| G6 | 78.7 | 73.5 |
| G50 | 90.5 | 82.1 |

G3 already computes the right digits on 119 of the 253 negative questions but leaves off the sign. The base model has a habit of writing the token “ -” (space then minus), often with wrong digits. Training teaches the plain “-” token straight after the prefill. Three steps remove the old habit and have not yet built the new one.

The minus sign does not appear from nothing at step 6. A useful measure, called LD here, is the score of “-” minus the score of the best digit at the first answer position. The model writes “-” when LD is above zero.

```
  LD on questions with a negative answer

        base      G3        G6       G12      G25      G50
       -18.5     -9.7      +4.0     +6.9     +7.3     +7.7

   +8 |                                         .  -  -  -  o
      |                             o  -  -  '
    0 +---------------------- / ----------------------------   <- above this line "-" is written
      |                   /
   -9 |          o  -  '
      |      /
  -18 |  o
```

The score climbs steadily from the first step. The jump in accuracy is the moment it crosses zero. It is a threshold being passed, not a new mechanism appearing.

No model at any step count writes a negative number on any of the 1,747 questions whose answer is not negative. The sign is conditional from the moment it appears. That raised the question behind Chapter 9: how does the model know when the answer is negative?

### Finding 2: direction matters, size hardly does

```
  accuracy (%) when the direction of one G is given the size of another

                         size of G3      size of G50
  direction of G3           59.6            44.8      <- growing G3 makes it worse than base (54.9)
  direction of G50          72.2            83.2      <- G50's direction works even at a quarter size
```

### Finding 3: G3 is partly wrong, not only unfinished

```
   G3       =     the part along G50     +     the rest
  59.6%                67.0% alone             48.4% alone  (below base, never writes "-")
```

Later training removes “the rest”. Chapter 8 shows what it is.

### Finding 4: one smooth path, with overlapping legs

Accuracy rises all the way along the straight line from G3 to G50, with no dip. A quarter of the way along (76.6%) is already better than G6. Going past G50 gains nothing. Each leg (for example G6 minus G3) helps when added to the base model alone, and removing any one leg from G50 costs at most 2.4 points.

### Finding 5: no module type or layer is necessary, and several are enough

| Taken from G50, with the rest from G3 | Accuracy (%) |
| --- | --- |
| Nothing (G3) | 59.6 |
| All attention modules | 77.8 |
| All MLP modules | 81.3 |
| `up_proj` only | 77.9 |
| Layers 0 to 7 only | 76.6 |
| Everything (G50) | 83.2 |

Putting any one module type or any one layer of G3 back into G50 costs at most 1.2 points. At 6 steps the minus sign lives in the MLP modules: G3 with G6’s MLP modules scores 66.8% on the negative questions, and with G6’s attention modules 7.9%.

### Finding 6: a few directions per module carry most of it

A weight matrix can be split into rank-1 directions ordered by strength.

```
  how much of the difference (G50 - G3) must be added to G3

                                             accuracy   gain over base, one # per point
  G3                                           59.6%    #####
    + 8 whole modules (of 168)                 72.2     #################
    + 32 rank-1 pieces (of 10,752)             74.1     ###################
    + 1 direction in every module              77.2     ######################
    + 16 directions in every module            82.8     ############################
  G50                                          83.2     ############################
```

The eight top modules are all MLP modules in two groups, early layers (0 to 5) and layers 16 to 19. Gradient attribution spreads the effect over all modules (no module has more than 2.3%), with three quarters in the MLPs. The pieces are sufficient but not necessary: removing those 32 pieces from G50 costs 0.3 points.

### What it meant

The weight-space picture was now clear: a steady turn of `G` in a few directions per module, with a threshold crossing for the minus sign. Two things were still unknown. What do those directions mean? And where in the network does the model decide that an answer is negative?

## Chapter 8. Predictor and analyse: a format direction and an arithmetic direction

The shared update contains two separate things. One teaches the reply format “The answer is” and is learned within 3 steps. The other does the arithmetic, above all the minus sign, and grows through all 50 steps.

### The method

“Predictor and analyse” was applied to the 1,274 step-halving LoRAs. Each LoRA is one row of features computed from its weights. A simple predictor is trained to guess a label, its matrix is opened, and what it points at is tested by patching `G`. Two labels were used: how many steps a LoRA was trained for, and how skilled it is compared with others of the same step count.

### Predicting the step count is easy, so it proves little

With size divided out and held-out seeds, the output-side features `dW * dW^T` give the step count of a single LoRA with 99.9% accuracy. But overall size alone, or the shape of the spectrum alone, also gives 100%. So the classification score says little. The patch tests below carry the claims.

### Opening the predictor: one growing and one shrinking direction

The predictor that separates 3-step from 50-step LoRAs has, in every module, one direction that grows with training and one that shrinks.

```
            one module's update, output side  (share of its energy, mean over 168 modules)

   G3        shrinking  ########  37%          growing  #           7%
   G50       shrinking  ###       13%          growing  #########  41%
                 |                                 |
                 v                                 v
     this is the REPLY FORMAT             this is the ARITHMETIC
```

### Patch tests: what each direction does

| Model | Accuracy (%) | Loss on the words “The answer is” |
| --- | --- | --- |
| Base | 54.9 | 6.86 (the base model does not expect this phrase) |
| G3 | 59.6 | 0.01 (format fully learned after 3 steps) |
| Base + only the shrinking direction of G50 | 55.7 | 0.03 (format learned, no arithmetic gain) |
| Base + only the growing direction of G50 | 76.4 | 1.68 (arithmetic gain, format partly learned) |
| G3 moved toward G50 inside the growing direction only | 78.9 |  |
| G3 moved toward G50 inside the shrinking direction only | 59.5 |  |
| G3 moved toward G50 inside a random direction | 59.6 |  |
| G50 with its 16 growing directions removed | 57.8 | format intact, negative-answer subtraction 0.8% |

Read as vocabulary tokens in layers 20 to 23, the shrinking direction points at “ answer” tokens and the growing direction at “-” and punctuation. This matches the two ends of the shared directions found in Chapter 4.

This also explains “the rest” of G3 from Chapter 7. A 3-step LoRA is dominated by the format direction, which is large, learned at once, and useless for arithmetic. Removing it from G3 raises accuracy from 59.6% to 62.3%.

### Two LoRAs are enough

A predictor fitted on just one 3-step LoRA and one 50-step LoRA gives a growing direction worth 76.3% to 77.0% in the patch test (nine different pairs). With all LoRAs it is 78.9%. The arithmetic direction is visible in single LoRAs.

### Skill is progress

Among LoRAs with the same step count, some are better than others. At 3 steps this difference is real and repeatable (reliability 0.98). At 50 steps it is noise (0.08).

- At 3 steps the output-side predictor explains 65% of the skill differences on held-out LoRAs.
- A simpler number does better: how old the step predictor thinks a LoRA is. LoRAs that look “older than 3 steps” have lower loss (correlation -0.85).
- So a good 3-step LoRA is one that happens to be further along the same path. There is no separate ingredient of skill.

### A negative control

A predictor built on a weaker idea (how much of its own G each module contains) predicted nothing and failed its patch test. This shows the patch tests can fail, which gives weight to the ones that passed.

### What it meant

The arithmetic direction is mostly about the minus sign. The next step was to leave weight space and find, inside the running model, where the decision “this answer is negative” is made.

## Chapter 9. The sign comparator is already in the base model

No comparator circuit forms between 3 and 6 steps. The untrained base model already works out whether a is smaller than b and carries that verdict to the answer position. Training only adds a push toward the “-” token there.

### The question

Chapter 7 showed that the minus sign appears between 3 and 6 steps and is conditional from the start. The natural guess was that a comparator circuit (“the answer will be below zero, so write a minus”) forms in those steps. The task was to isolate it and to find out how many redundant copies exist.

### How it was tested

The work moved from weights to activations, on base, G3, G6 and G50. The measure is LD from Chapter 7: the score of “-” minus the best digit score at the answer position. Three kinds of test were used.

- **Probes:** can a linear read-out find “a < b” at a given position and layer?
- **Patching:** copy activations from a negative-answer prompt into a positive-answer prompt and see how much of the LD gap moves.
- **Knock-outs:** block attention between chosen positions, or switch off chosen heads, and see whether “-” is still written.

### Finding 1: the base model already knows the sign

| Model | LD, negative answers | LD, positive answers | Gap | How well LD separates the two (AUC) | “-” written on negatives |
| --- | --- | --- | --- | --- | --- |
| Base | -18.6 | -25.0 | 6.4 | 0.92 | 0% |
| G3 | -9.4 | -17.5 | 8.1 | 0.97 | 0% |
| G6 | +3.9 | -10.5 | 14.4 | 1.00 | 97% |
| G50 | +7.6 | -8.8 | 16.4 | 1.00 | 100% |

In the base model LD is far below zero for both kinds of question, so “-” is never written. But it is 6.4 higher on negative-answer questions, and that alone separates the two kinds with AUC 0.92. The knowledge is there. It is just not loud enough to win.

### Finding 2: the circuit

The same heads, the same direction and the same route appear in base, G3 and G6. Heads are written as layer.head.

```
  tokens    what is   3  4  7  1    -    6  3  0  5    ...  The answer is  [ ]
                      a1 a2 a3 a4   op   b1 b2 b3 b4                        ^ answer position

  layers 8-11    COMPARE   b's digits read a's digits and the operator
                           heads 8.7, 9.11, 10.2 (digits)   0.11, 1.9, 4.12 (length)
                                |
  layers 12-13   COLLECT   the verdict gathers on b's last digit      head 12.8
                                |
  layer 14       COPY      b's last digit --> answer position         heads 14.13, 14.5, 14.12
                                |
  layers 15-18   a "negative" feature sits at the answer position
                                |
  layers 19-23   WRITE     MLPs 19, 21, 22 turn it into score for "-"
```

### Finding 3: each stage is causally necessary (shown on G6)

| Intervention | Effect |
| --- | --- |
| Block b’s digits from reading a’s digits in layers 8 to 11 | “-” written on 83% of positive-answer prompts. The default verdict is “negative” |
| Block b’s last digit from b’s earlier digits | “-” is never written |
| Block the answer position from the operands in layer 14 only | “-” on negatives falls from 98% to 4.5% |
| The same block in any other single layer from 8 to 21 | At least 92.5% remains |
| Switch off head 14.13 | 42.5% |
| Switch off heads 14.13 and 14.5 | 7% |

### Finding 4: what 3 to 6 steps actually add

Let D be the weight difference G6 minus G3.

- D applied only at the answer position takes G3 from 0% to 83% “-” on negatives. D applied everywhere else gives 0%.
- The MLP part of D alone gives 81%. The attention part alone gives 0%.
- Most of the effect is one fixed vector added to the residual stream at the answer position. Adding that vector to G3 by hand in layers 20 to 23 raises LD by about 10 on every prompt and writes “-” on 44% to 55% of negatives and on no positives.
- The rest is a stronger response to the comparator’s verdict (the gap grows from 8.1 to 14.4).

```
  LD at the answer position

                 base                G3                  G6
  negative      -18.6               -9.4                +3.9   <- crosses zero: "-" is written
  positive      -25.0              -17.5               -10.5   <- still far below zero

  the comparator supplies the gap between the rows (already in base)
  training lifts both rows together, until the top one crosses zero
```

### Finding 5: redundancy

There is one route with one bottleneck (layer 14) and no backup circuit. No new heads take over after the top 8 are knocked out. The redundancy is of a different kind: several heads share the work inside the compare and copy stages, and the weight change is fully spread out. Any random half of D at double strength works, and no single layer is worth more than 1.2 logits.

### What it meant

The picture changed. The LoRAs do not teach the model to compare numbers. The comparison is a pretrained circuit, and 3 to 6 steps of training turn up the volume on its output. The next question was how that pretrained compare stage works inside.

## Chapter 10. Inside the compare stage: a step and a clock

For each digit place, b’s digit fetches a’s digit of the same place through two short routes. Three MLPs then compare the two digits. Only the first place where the digits differ gets a strong say.

### How it was tested

The prompts were 6,600 subtractions of two 4-digit numbers, sorted by the first place (from the left) where a and b differ. Below, `a_k` and `b_k` are the digits at place k. Broad attention knock-outs turned out to disturb other things as well, so a finer tool was used: edge value patching. A reading position keeps its own attention pattern but receives another prompt’s values from one named source. This isolates single connections.

### Finding 1: digits are matched by place

Head 9.11 looks from b’s digit at place j to the token just after a’s digit at place j (attention 0.63 to 0.95). It does this for 3-, 4- and 5-digit numbers, so it matches places and not a fixed distance.

### Finding 2: two routes, each worth about half

```
  token:       a_k          token after a_k      b_(k-1)           b_k

  layer 8      a_k --8.7--> copy of a_k                                        previous-token head
  layer 9                   copy of a_k -----------9.11----------> arrives     route A
               a_k ----------------9.11----------> arrives                     route B, one place early
  layer 10                                         a_k ---10.2---> arrives     previous-token head
  layers 9-11                                                      MLPs 9, 10, 11 compare a_k with b_k
```

Route A carries 0.33 to 0.56 of the sign signal and route B carries 0.38 to 0.52. Together they carry all of it. `b_k` never reads `a_k` directly (0.00 to 0.01).

### Finding 3: readable is not the same as used

A linear probe can already read a’s digits at b’s positions by layers 4 to 6. Yet patching b’s activations before layer 9 changes the verdict by 0.00 to 0.02. The comparator ignores that early copy. This is a caution for probe-only studies: information being present does not mean the circuit uses it.

### Finding 4: the MLPs write three things

At `b_k`, MLPs 9, 10 and 11 write three patterns that depend on both digits.

```
  1. EQUAL flag     is a_k equal to b_k?

  2. STEP           is b_k smaller or larger than a_k?        ____+____
                    a flat step, the same height for a       |
                    difference of 1 or of 9             _____|
                                                        smaller   larger

  3. CLOCK          (b_k - a_k) mod 10, placed on a circle     0
                    like the hours on a clock face          9     1
                    (plus an even/odd component)           8       2
                                                           7       3
                                                            6  5  4
```

The clock appears after layer 9 and the step after layers 10 and 11 (MLP 11 writes about half of it). Attention layers write almost none of it (0.00 to 0.02). Attention moves the digits and the MLPs compare them.

### Finding 5: the sign uses the step, not the clock

| Removed at the deciding digit | Share of the sign signal left, places 1 to 4 |
| --- | --- |
| The step direction (1 direction) | 0.82, 0.46, 0.34, 0.22 |
| The equal flag (1 direction) | 0.99 to 1.00 |
| The clock (3 directions) | 0.97 to 1.01 |
| 3 random directions | 1.00 |

Removing the single step direction at b’s last digit takes “-” on negative answers from 72% to 1%. Adding the step direction to prompts where a is larger flips most of them toward “-”. The first digit place is different: it has a second path to the collector that was not traced.

### Finding 6: the first differing place wins by gating

Once an earlier place has decided, the local verdict at later places is about 5 times weaker. The MLPs compare strongly only while everything to the left is tied. Head 12.8 then puts most of its attention on the deciding place. The final LD behaves like “sign times which place decided” (R squared 0.886) and not like a weighted sum of all four local comparisons (0.646).

### Comparison with the grokking circuit of Nanda et al. (2023)

The project owner asked how this compares with the well-known modular-addition result, where a small network trained from scratch learns to add by rotating around a circle.

|  | Grokking network | Compare stage here |
| --- | --- | --- |
| Task | Modular addition, which is periodic | Order (is a below b), which is not periodic |
| Operands | One token each | Several digit tokens each, so places must be matched and ranked |
| Clock code | It is the whole algorithm | Present, but the sign does not use it (0 to 3%) |
| What the answer uses | The clock | A separate non-periodic step (54% to 78% for places 2 to 4) |
| Origin | Formed during training | Already in the pretrained model |
| Sudden jump in accuracy | A circuit forms, then memorisation is removed | A fixed circuit’s output crosses a threshold |

The clock is the natural code for the answer digit of a subtraction, (a_k - b_k) mod 10. What a clock cannot say is whether the difference wrapped past zero. That missing bit is the borrow, and it is exactly the step. One parallel with grokking does hold: in both cases a hidden quantity changes smoothly while accuracy jumps.

### What it meant

The clock code hinted that the same region might also serve the answer digits. So the next question was how the rest of subtraction works: where the result digits and the borrows are computed, and whether they reuse the comparator.

## Chapter 11. The digit and borrow circuit

The result digits are computed by a separate circuit that sits at the answer positions. It reuses the comparator for one thing only: to know which of the two numbers is larger. All of it is in the base model.

### The questions

Once the sign is decided, how are the digits of the result computed? Does that use the same mechanism as the comparator? Where does it sit? Is it in the base model or added by training?

### How it was tested

Prompts were subtractions of two 4-digit numbers with a 4-digit result, so answer digit j lines up with digit place j. The earlier answer tokens were supplied (teacher forcing), so each digit could be measured on its own. `P_j` below is the position that writes answer digit j.

### Finding 1: the base model already subtracts

| Model | a > b: accuracy of digits 1 to 4 | a < b: accuracy of digits 1 to 4 |
| --- | --- | --- |
| Base | 0.96, 0.95, 0.91, 0.96 | 0.66, 0.86, 0.86, 0.96 |
| G6 | 0.97, 0.96, 0.98, 1.00 | 0.92, 0.94, 0.97, 0.99 |
| G50 | 0.97, 0.99, 1.00, 1.00 | 0.96, 0.96, 1.00, 1.00 |

Almost every wrong digit is off by one, which means a wrong borrow. Long borrows, where the borrow has to travel through tied places, stay weak in every model (G50: 0.84 with one tied place, 0.68 with two or more).

### Finding 2: the circuit

```
  tokens    a1 a2 a3 a4  -  b1 b2 b3 b4   ...  The answer is   [-]  c1  c2  c3  c4
                                                 each answer digit c_j is written at its own position P_j

  STEP 1   WHICH NUMBER IS LARGER      (the comparator of Chapters 9 and 10, reused)
     layers 8-11   b's digits compare themselves with a's digits
     layer 12      head 12.8 collects the verdict on b4
     layer 14      head 14.13 copies the verdict from b4 to every P_j

  STEP 2   FETCH FOUR DIGITS           (new, all at P_j, one attention hop in layer 16)
     heads 16.11, 16.7, 16.0     digit j   of the LARGER number
     head  16.8                  digit j   of the SMALLER number
     head  16.6                  digit j+1 of the LARGER number
     head  16.10                 digit j+1 of the SMALLER number

  STEP 3   COMPUTE
     MLP 16        borrow = is the next digit of the larger number
                            below the next digit of the smaller number?
     MLPs 17-22    c_j = (larger_j - smaller_j - borrow) mod 10
                   MLP 20 is the largest single step
```

The heads are tied to roles, not to a and b. When the answer is negative they swap: head 16.8 reads a’s digit and heads 16.11, 16.7 and 16.0 read b’s digit. This is how the model subtracts the smaller number from the larger one and puts a minus sign in front.

### Finding 3: the comparator’s step and clock at b’s digits are not reused

Chapter 10 found that the compare stage writes a clock code of (b_k - a_k) mod 10 at b’s digits. That is the answer digit up to sign and borrow, so the digit circuit could have read it. It does not. Transplanting those codes moves the answer digit on 1% to 3% of prompts, the same as a random direction. The borrow is a second, local comparison made at `P_j`.

### Finding 4: the comparator’s verdict is reused, at every digit

| Link in the route | Share of the effect carried (base) |
| --- | --- |
| b’s digits read a’s digits, layers 8 to 11 | 0.84 |
| `P_j` reads b’s last digit | 0.88 |
| Attention layer 14 at `P_j` (head 14.13 alone: 0.72) | 0.92 |
| `P_j` reads a’s and b’s first digits directly | 0.01 |
| `P_j` reads the written “-” | 0.09 |

The digit positions do not look at the minus sign that was just written. Each one copies the verdict from b’s last digit again. So the comparator has two customers.

```
                        the comparator's verdict on b's last digit
                                         |
                              head 14.13 copies it
                         +---------------+----------------+
                         v                                v
        first answer position:                every digit position:
        decides whether to write "-"          decides which number each
                                              layer 16 head reads
```

### Finding 5: the digit is built in a clock code

At `P_j` the model first knows whether the digit difference is odd or even (after layer 17), and then places it on two circles of period 10 and period 5 (by layer 21). So the clock-style representation that the grokking work describes does exist here. It is in the digit circuit, not in the sign circuit. Whether the MLPs combine digits with trigonometric identities was not tested.

### Finding 6: what training changes

Training adds no new part. The head maps of base, G6 and G50 correlate at 0.94 to 1.00. What changes is how cleanly the fetch lands, mostly on negative answers (attention on the right digit for a < b: 0.65 to 0.73 in base, 0.85 to 0.99 in G50).

| G50 minus base, applied at | a < b, digit 1 accuracy | “-” written |
| --- | --- | --- |
| Nowhere (base) | 0.64 | 0% |
| Prompt tokens only | 0.93 | 0% |
| Answer positions only | 0.89 | 97% |
| Everywhere (G50) | 0.96 | 100% |

The two effects of training separate cleanly. The digit gains come from weight changes acting on the prompt tokens, mostly the operand tokens in layers 0 to 7. The minus sign comes from changes acting at the answer position, as Chapter 9 found. Across all four digits, answer-position changes help the digits only at the first digit of negative answers.

### What it meant

Subtraction in this model is two pretrained circuits joined by one wire (head 14.13). Everything so far had been shown for 4-digit numbers only. The next questions were whether it holds at other lengths and whether addition works the same way.

## Chapter 12. Other lengths, addition, and transplanting the verdict

The same circuit runs at every length from 3 to 8 digits, and addition uses the same digit circuit. The base model fails on long negative results because its comparator fails, and giving it a correct verdict on a single token repairs most of the damage.

In this chapter places are counted from the right: place 0 is the units digit. The LoRAs were trained on operands of 1 to 5 digits, so 6 to 8 digits were never seen in training.

### Finding 1: the same circuit at every length

At 3 to 8 digits, with mixed lengths, and with results shorter than the operands, the same parts do the same jobs: the four groups of layer 16 heads fetch in one hop, MLP 16 computes the borrow, MLP 20 is the largest step for the digit, and head 14.13 copies “which number is larger”. The head maps of base and G50 correlate at 0.994 (median over 110 test conditions).

| Operands | Base, per-digit accuracy, positive / negative results | G50, positive / negative results |
| --- | --- | --- |
| 3 - 3 | 0.95 / 0.81 | 0.99 / 0.98 |
| 5 - 5 | 0.80 / 0.67 | 0.98 / 0.96 |
| 6 - 6 | 0.78 / 0.33 | 0.98 / 0.95 |
| 8 - 8 | 0.76 / 0.21 | 0.93 / 0.84 |

G50 generalises to lengths it never trained on. The hard cases for every model are results shorter than the operands (for example 52318 - 52107) and a short number minus a long one.

### Finding 2: why the base model fails on long negative results

The base model’s comparator becomes unreliable beyond 5 digits.

| Operands | How well the sign verdict separates negative from positive (AUC): base | G3 | G6 | G50 |
| --- | --- | --- | --- | --- |
| 2 to 5 digits | 0.93 to 0.96 | 0.97 to 1.00 | 1.00 | 1.00 |
| 6 - 6 | 0.81 | 0.95 | 1.00 | 1.00 |
| 7 - 7 | 0.77 | 0.91 | 0.98 | 1.00 |
| 8 - 8 | 0.70 | 0.90 | 0.99 | 1.00 |

With a wrong verdict, the layer 16 heads do not swap the operands. At 6 to 8 digits head 16.8 then puts only 15% to 23% of its attention on the right digit and 45% to 50% on the other operand. The digits come out as if the subtraction were done the other way round. Training repairs the comparator even at lengths it never saw.

### Finding 3: the direct test

The link between verdict and digits had been argued from indirect evidence, so the project owner asked for a direct test. The verdict sits on b’s units digit before head 14.13 copies it. The test changes only that one token, at the input of layer 14, and leaves the rest of the base model alone.

```
             a's digits   -   b's digits ... b0         The answer is  -  c6 c5 ... c0
                                             |                            ^
  base model runs normally,                  |   layer 14 (head 14.13)    |
  except at this one token:   ---------->  [b0]  ----------------------> layer 16 heads choose
  its verdict is replaced                                                 which operand is "larger"
```

| What is done to the base model | 7-digit negative results, digit accuracy |
| --- | --- |
| Nothing | 0.285 |
| G50’s activation at b’s units digit (one token) | 0.807 |
| Control: G50’s activation at b’s first digit | 0.283 |
| The base model’s own verdict direction pushed to “negative”, nothing from G50 | 0.667 |
| Control: the same push along a random direction | 0.293 |
| Verdict direction pushed to “positive” (the wrong verdict) | 0.097 |
| G50 itself | 0.900 |

- **Sufficient:** one token with a correct verdict takes the base model 85% of the way to G50.
- **Necessary:** a wrong verdict collapses the digits to about 0.09 at every length, in base and in G50 alike, even at 4 digits where the base model is otherwise fine.
- **What is left over:** the gap from 0.81 to 0.90 is not the verdict. The reverse test (base’s token into G50) was not clean, because it also hurt positive results, so it is not used as evidence.

### Finding 4: addition is the same digit circuit

Addition uses the same four groups of heads in layer 16, the same single hop, and the same clock code (odd or even first, then the full digit). The carry is computed in MLPs 16 and 17 and the digit in MLPs 17 to 22, with MLP 20 the largest step. All of it is in the base model.

| Operands | Base, exact answers | G6 | G50 |
| --- | --- | --- | --- |
| 4 + 4 | 0.70 | 0.87 | 0.92 |
| 6 + 6 | 0.21 | 0.73 | 0.84 |
| 8 + 8 | 0.05 | 0.21 | 0.52 |

Carry chains are the weak spot, as long borrows are for subtraction. For G50 on 4 + 4, accuracy is 1.00 with no chain, 0.80 when the carry passes through one place whose digits sum to 9, and 0.76 through two or more. The heads keep their “larger number” and “smaller number” roles even though addition does not need them.

### Finding 5: the extra leading digit is an ordinary carry

Whether a sum gets an extra digit (9000 + 2000 = 11000) is the nearest thing addition has to the minus sign. It does not use the comparator. The first answer position reads the two leading digits directly in layer 16 (0.67 to 0.87) and MLP 20 writes the “1”. Head 14.13 contributes only 0.04 to 0.15.

### Finding 6: how the answer positions know whether to add or subtract

The answer positions never read the operator token directly (0.00 to 0.02). The operator travels on the comparator’s route.

```
  what is  a3 a2 a1 a0  [+ or -]  b3 b2 b1 b0    ...  The answer is   [-]  c3  c2  c1  c0
                           |       |
                           +------>+   layers 8-11: b's digits read a's digits and the operator
                                   |
                                   v
                            b0, the units digit of b, holds two facts:
                            "which number is larger"  and  "add or subtract"
                                   |
                                   |   layer 14 (head 14.13 the largest): copied to every answer position
                                   v
                            layer 16 heads fetch the digits, MLPs 16-22 compute
```

So head 14.13 and b’s units digit act as a shared bus. The comparator’s verdict and the operator both ride on it.

### Finding 7: what training adds for addition

As for subtraction, the digit gains come from weight changes acting on the prompt tokens. G50 minus base applied to the prompt tokens alone takes 4 + 4 from 0.675 to 0.910 (G50: 0.922) and 7 + 7 from 0.085 to 0.726. Applied to the answer positions alone it gives 0.796 and 0.187.

### The whole picture so far

```
  PRETRAINED (in the base model)                      ADDED BY 50 STEPS OF LoRA TRAINING

  compare stage, layers 8-11                          cleaner operand information on the prompt
     |                                                tokens, layers 0-7: the comparator now works
  verdict + operator on b's units digit               beyond 5 digits and the fetch lands on the
     |                                                right digit
  head 14.13 copies both to the answer positions
     |                                                a push toward "-" at the first answer
  layer 16 heads fetch, MLPs 16-22 compute digits     position, from MLPs 16-23: the minus sign
     |                                                is finally written
  MLPs 19-23 write "-" if the verdict is loud
  enough (in the base model it is not)                the reply format "The answer is"
```

## Chapter 13. Model size benchmark

Bigger Qwen models are better at arithmetic, but negative answers fail at every Qwen size, and the cause is the prompt, not the arithmetic. Claude Haiku and Sonnet are at or near 100% on the same questions.

### Why it was run

The circuit chapters showed that the 0.5B model already contains the arithmetic and that training mostly unlocks it. That raised a simple question: how do untrained models of other sizes do on the same test?

### How it was run

- **Qwen2.5 0.5B, 1.5B, 3B and 7B (Instruct, no fine-tuning):** the same questions, prefill and scoring as everywhere else. All four sizes ran in 3.8 minutes on one RunPod L40S for about $0.10. The 0.5B model reproduced its earlier score exactly (1,097 of 2,000).
- **Claude Haiku and Sonnet:** run as subagents at the project owner’s suggestion, since no API key was available. Each subagent read 100 questions and wrote 100 answers. This is not the Qwen protocol, as the caveats below explain.

### Results on the 2,000 validation questions (accuracy %)

|  | 0.5B | 1.5B | 3B | 7B | Haiku | Sonnet |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 54.9 | 63.2 | 65.8 | 76.0 | 99.7 | 100 |
| Overall without negative answers | 62.0 | 72.4 | 74.9 | 86.8 | 99.8 | 100 |
| Addition | 69.3 | 77.7 | 82.4 | 91.0 | 99.8 | 100 |
| Subtraction, answer zero or above | 67.3 | 72.9 | 72.9 | 94.4 | 100 | 100 |
| Subtraction, answer below zero | 5.5 | 0.0 | 2.4 | 2.0 | 99.2 | 100 |
| Multiplication | 58.8 | 69.4 | 69.0 | 79.7 | 99.8 | 100 |
| Division | 55.0 | 69.6 | 73.8 | 85.3 | 99.6 | 100 |

```
  overall accuracy on the validation set (%)

  Qwen 0.5B           ###########             54.9
  Qwen 1.5B           #############           63.2
  Qwen 3B             #############           65.8
  Qwen 7B             ###############         76.0
  Qwen 0.5B + G50     #################       83.2   <- the small model with the shared update
  Claude Haiku        ####################    99.7
  Claude Sonnet       ####################   100
                      one # per 5 points
```

The 0.5B model with the 50-step shared update G50 scores 83.2%. That is above the untrained 7B model (76.0%), mainly because G50 fixes the negative answers.

### On the 400 harder questions

|  | 0.5B | 1.5B | 3B | 7B | Haiku | Sonnet |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 9.2 | 29.8 | 32.5 | 42.0 | 87.5 | 100 |
| 4-digit times 3-digit | 0 | 1 | 4 | 7 | 50 | 100 (with revisions) |

Haiku’s 50 wrong products are near misses, with a middle digit off.

### Negative answers fail at every Qwen size, and it is the prompt

Subtraction with a negative answer stays between 0% and 6% from 0.5B to 7B. The bigger models mostly do not even try. After the prefill they write the question again (“816 - 43586”), and the scorer takes the first whole number it sees.

|  | 0.5B | 1.5B | 3B | 7B |
| --- | --- | --- | --- | --- |
| Negative-answer replies that restate the question (%) | 5 | 56 | 35 | 75 |
| Same on all other questions (%) | 0.2 | 1.1 | 7.0 | 1.0 |

The prefill “The answer is “ ends in a space. Qwen’s usual way to write a negative number is the single token “ -” (space and minus together), and that token cannot follow a space that is already there. So the base models are being asked for a sequence they almost never produce. This ties the benchmark back to Chapters 7 and 9: the push toward “-” that training adds at the answer position fixes exactly this. The row “overall without negative answers” is therefore the fairer size curve.

### Caveats

- Claude was not run under the Qwen protocol. It answered 100 questions per context, under a coding assistant’s system prompt, and may reason privately before writing. The harness showed exactly one read and one write per validation batch, so no calculator or code was used.
- Each batch was run once. The exact Claude model versions behind the names were not checked.
- Sonnet’s batch of 4-digit times 3-digit products needed a rerun and wrote its answers in four passes with revisions. Its 100% there is an upper bound.
- A prefill without the trailing space was not tested.

## Which accuracy number comes from which setup

The base model scores 48.2%, 52.6% or 54.9% depending on how it is scored. Numbers should only be compared within one setup.

| Setup | Used in | Questions | Decoding | Base (%) | One 50-step LoRA (%) |
| --- | --- | --- | --- | --- | --- |
| Training-time | Chapters 1 and 2 | First 500 of validation | Library default generation, which for Qwen includes a repetition penalty | 48.2 | 76.8 |
| Standard | Chapters 3, 5, 6, 7, 8 and 13 | All 2,000 of validation | Plain greedy, 32-bit, on a GPU | 54.9 | 81.8 (mean of seeds 0 to 7) |
| Window test | Chapter 4 | First 500 of validation (first 200 for LoRA 0) | Plain greedy, 32-bit, on a CPU | 52.6 | 80.2 (LoRA 1) |
| Circuit sets | Chapters 9 to 12 | Purpose-built prompts, such as 4-digit minus 4-digit | Teacher-forced: the correct earlier answer tokens are supplied and each digit is scored alone | Not comparable | Not comparable |
| Claude subagents | Chapter 13, Haiku and Sonnet only | All 2,000 of validation, plus the harder 400 | 100 questions per context, with possible private reasoning |  |  |

Other differences to keep in mind:

- **Two ways of applying G.** In Chapters 4 and 5, `G` is read through a fresh random `A`, and the best such result is 82.3%. From Chapter 6 on, `G` is the plain average of the weight changes added at full rank, and G50 scores 83.2%.
- **Two meanings of the letter G.** In the window picture of Chapter 4, `G` is the matrix in `B = G * A^T`. The plain average of the weight changes is that matrix shrunk by a factor of about 168 for most modules. From Chapter 6 on, “G” means the plain average.
- **Two values of LD.** Chapter 7 measures LD on the 253 negative validation questions (-18.5 for base). Chapter 9 measures it on a purpose-built prompt set (-18.6). They agree closely but are not the same prompts.
- **Per-digit against exact.** Circuit chapters mostly report accuracy per answer digit. Exact-match figures are lower, since every digit must be right and the model must stop at the right place.
- **Rounding.** The base score in the standard setup is 1,097 of 2,000, which is 54.85%. It appears as 54.9% here and as 54.8% in one earlier table.

## Corrections made along the way

Several starting guesses turned out to be wrong, and a few early statements were corrected later. They are listed here because the path to the current picture ran through them.

### Hypotheses that the data rejected

| The guess | What was found | Chapter |
| --- | --- | --- |
| `A` points at the attention sink or the chat-format tokens | It points at neither. `A` is still random, and its small learned change points at “a number comes next” | 3 |
| A LoRA switches on for arithmetic | It fires at about 1% on every token of every kind of text | 3 |
| The quadratic classifier is a more data-efficient way to find `G` than averaging | It finds exactly what the average finds, at every sample size | 5 |
| The estimate of `G` that matches the weights best will also work best | No. Scale matters more than the estimator, and weight-space fit is a poor guide to function | 5 |
| A short-trained `G` is a smaller version of a long-trained one | No. G3 scaled to the size of G50 scores below the base model. Direction is what changes | 6, 7 |
| G3 is simply an unfinished G50 | It also contains a large reply-format part that does nothing for arithmetic | 7, 8 |
| A comparator circuit forms between 3 and 6 steps | The comparator is pretrained. Training lifts its output over a threshold | 9 |
| The model has backup circuits for the sign | One route with one bottleneck. The redundancy is inside stages and in the weights | 9 |
| The sign is computed with a clock code, as in the grokking network | A clock code exists but the sign uses a separate step | 10 |
| The digit circuit reads the comparator’s clock code at b’s digits | It does not. It fetches the raw digits itself and reuses only the verdict | 11 |
| Bigger base models will handle negative answers | They fail at every Qwen size, because of the prefill | 13 |

### Statements that were corrected

- **The 52.6% base score.** The first always-on report put the gap between 54.9% and 52.6% down to mixed precision. Both runs were in fact 32-bit. The gap is the question sample: 2,000 questions against the first 500. This was checked against the scripts but not confirmed by re-scoring.
- **How G is evaluated.** Reading `G` through a fresh random `A` was dropped after Chapter 5. The project owner called it a research device, and all later numbers add the plain average at full rank.
- **The “undo the shrinkage” scale.** The window picture suggests multiplying the average by about 168 to recover the true `G`. Applied at full rank that scale destroys the model (0%). The plain average is the right object to add.
- **Step-count classification.** The 99.9% classifier in Chapter 8 looked like strong evidence, until size alone was shown to give 100%. Claims were moved onto patch tests.
- **A fast accuracy label.** A one-pass accuracy label used in Chapter 8 under-counted correct answers by up to 21 of 2,000 at 3 steps, because of other spellings of the minus sign. Loss was used as the label, and every patch test uses real decoding.
- **Indirect evidence replaced by a direct test.** In Chapter 12 the claim that the base model’s digit errors come from its failed comparator first rested on three indirect measurements. The one-token transplant was then run to test it directly.
- **The harder set.** The base model scored 11.0% on the 400 harder questions in the original baseline and 9.2% under the standard setup.
- **A technical trap.** For this model the library’s last hidden state is taken after the final normalisation, not before it. Results that depended on it were dropped or redone.

## Open questions

None of these has been tested. They are grouped by the part of the story they belong to.

### Training and the shared update

- **Loss on the answer only.** The LoRAs were trained with the loss on the whole reply, including “The answer is”. Twin runs with the loss on the answer only, the prefill only, or the digits only were planned and never run. The prediction from Chapter 8 is that the format direction disappears and a 3-step G scores above 59.6%.
- **Checkpoints inside one run.** Each G comes from separate runs with the learning-rate schedule squeezed to fit. Checkpoints at steps 3, 6, 12 and 25 of 50-step runs would separate “more steps” from “a different schedule”.
- **Seed effects.** A seed fixes both the starting `A` and the data order, so it is unknown which of the two puts some 3-step LoRAs ahead of others.
- **Longer training.** All findings are for 50 steps or fewer. In longer runs `A` may move further and the window picture may weaken.
- **Where G comes from.** The obvious guess is that `G` is what full fine-tuning would do in the same steps.
- **Extra noise at 3 steps.** A 3-step LoRA is noisier than the random-window picture predicts, and `down_proj` needs 1,019 LoRAs at 3 steps against 105 at 50.
- **One more noise-ladder step.** Building each fake LoRA by taking every module from a different real LoRA was proposed and not run.

### Linking the weights to the circuits

- Is the fixed vector that pushes toward “-” (Chapter 9) the same thing as the growing direction (Chapter 8)?
- What do the top weight directions read from and write to in activation space?
- Would a single trained bias vector at the answer position be enough to switch on the minus sign?
- Would LoRAs trained on only the 8 top-ranked modules reach the same accuracy?
- Do multiplication and division, which improve slowly, sit in the same directions?

### Inside the circuits

- Why does the base model’s comparator fail beyond 5 digits?
- What exactly does the early-layer change on the prompt tokens improve: the digit’s identity, its place, or the verdict?
- Is the step computed from the clock code, or beside it?
- How does a digit learn that all earlier places are tied (the gate)?
- What is the first digit’s second path to the collector?
- What happens inside MLPs 9 to 11 and 16 to 22? In particular, do MLPs 16 to 22 use trigonometric identities as the grokking network does?
- How does a layer 16 head find the right place, and how is the first place found when the result is shorter than the operands?
- Long borrows and carry chains stay weak in every model, including G50.
- Multiplication and division have not been looked at as circuits.

### The benchmark

- A prefill without the trailing space, which should let the base Qwen models write negative answers.
- Claude models under the same one-question, no-reasoning protocol as Qwen.

## Where everything lives

All code is on the `main` branch of [mild-rgb/many-finetunes](https://github.com/mild-rgb/many-finetunes/tree/main/arith_sft) under `arith_sft/`. Adapters and large result files are in the private Hugging Face repo `mild-rgb/qwen2.5-0.5b-arith-lora`. Most GPU work ran on rented RunPod GPUs, and Chapters 6 to 13 cost about $10 in total.

| Chapter | Date | Code | Results folder | Earlier report |
| --- | --- | --- | --- | --- |
| 1, 2 | Before 14 Dec | `train_many.py`, `make_dataset.py`, `analyze_many.py`, `classify_noise.py` | `runs/many190/` | [Results of two experiments](https://claude.ai/artifact/LuGqszqHGoTcm3wBSodyZE), also `RESULTS.md` |
| 3 | 14 Dec | `always_on/` | `always_on/out_*.txt` | [Are the arithmetic LoRAs always on?](https://claude.ai/artifact/XSBKUwmXrSMse2aAz4fFWp) |
| 4 | 14 Dec | `classify_quadratic.py`, `window_eval.py`, `a_movement.py` | `runs/quad_clf/` | [One shared update through a random window](https://claude.ai/artifact/4GjVFYDdufMtBnt2dPtJoH) |
| 5 | 15 Dec | `recover_g.py`, `recover_g_controls.py` | `runs/recover_g/` |  |
| 6 | 15 Dec | `g_curve.py`, `run_halving.py`, `eval_g.py` | `runs/steps25/`, `runs/halving/` |  |
| 7 | 15 Dec | `g_diff.py` | `runs/gdiff/` | [What changes in G between 3 and 50 steps](https://claude.ai/artifact/KsTTjcrnok19V25e8NQ4Nr) |
| 8 | 15 to 16 Dec | `predictor.py`, `predictor_fit.py`, `predictor_patch.py` | `runs/predictor/` | [Predictor and analyse report](https://claude.ai/artifact/6kHDfCvMiqqdWgR8g5ELiB) |
| 9, 10 | 16 Dec | `sign_circuit.py`, `analyze_cmp.py` | `runs/sign_circuit/` | [Circuit report](https://claude.ai/artifact/HcN5wHPddzQCuv5GnNjkrh) and [interactive explainer](https://claude.ai/artifact/KHsDWZAT6e4gaSTf3j6My8) |
| 11 | 16 Dec | `sub_circuit.py`, `analyze_sub.py` | `runs/sub_circuit/` | Same circuit report |
| 12 | 16 Dec | `gen_circuit.py`, `analyze_gen.py` | `runs/gen_circuit/` | Same circuit report |
| 13 | 16 Dec | `size_eval/`, `claude_subagents/` | In the same two folders |  |

Every results folder has a `README.md` with the full tables behind the numbers quoted here. All dates are in December 2026.
