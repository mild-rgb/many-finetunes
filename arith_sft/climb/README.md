# Climbing the arithmetic hill

Follow-up to `RESEARCH_STORY.md`. Four questions, asked in this order:

1. How does the arithmetic score of a LoRA depend on how it is trained?
2. How few LoRAs does it take to get a mean update ("core") with cosine 0.9 to the ideal one?
3. What gradient do these LoRAs climb?
4. Can we climb it by hand, with edits on named neurons and heads, and what does that teach?

Model: Qwen2.5-0.5B-Instruct, prompt with the prefill `The answer is `, greedy decoding, 2,000 validation questions unless
stated. Base model 54.9%, `G50` (mean of about 200 LoRAs from the earlier work) 83.2%. Heads are written `h layer.head`, neurons
`n layer.index`. A "gain" of 2 on a neuron means its column of `down_proj` is doubled, so every edit here is a weight edit.

## Short answer

```
 base 54.9 ─┬─ one neuron flipped ............................ 58.0   by hand
            ├─ 16 gains, found by walking up the gradient .... 65.8   by hand, one knob at a time
            ├─ 100 gains, trained ............................ 75.4   no LoRA involved
            ├─ 300 gains, trained ............................ 79.0
            ├─ one LoRA ...................................... 81
            ├─ the update rule below, no LoRA ................ 82.1
            ├─ core of 7 LoRAs (default recipe) .............. 82.6
            ├─ G50, mean of ~200 LoRAs ....................... 83.2
            └─ core of 7 LoRAs, 200 steps .................... 85.1
```

1. **Cores are cheap now.** If the frozen random windows of a set of LoRAs do not overlap, 7 LoRAs of rank 128 give a core with cosine
   0.90 to the ideal. With independently drawn windows of rank 16 the same took about 195 LoRAs. (Rank is part of the saving: see section 1.)
2. **The gradient has a simple form.** What the LoRAs share is, to a good approximation, gradient descent in which *every output
   neuron takes a step of the same length along its own gradient*. Running that rule without any LoRA gives 82.1% and
   cosine 0.74 to the ideal core. The plain gradient of the base model has cosine 0.24.
3. **The first and steepest part of the hill is a formatting accident.** The prefill ends in a space. In the base model a lone space switches
   on a few neurons in layers 22 and 23 that push down bare symbols, and "-" is one of them. That is why the base model almost
   never writes a negative answer. Flip neuron 22.762 and correct negative answers go from 6% to 31%; remove the space and they go
   to 29% with no edit at all.
4. **The rest is a tune-up of parts that are already there**: neurons that mark digits, operators and the place of a digit, the head that
   copies the verdict "which is larger", and the heads that fetch digits. Gains on 300 of 117,408 knobs recover 85% of G50's improvement on
   this validation set, but less on harder questions, so gains are not the whole story.
5. **Skill is easier to read off the neurons than off the weights.** A linear predictor on the update matrices explains
   39% of the variance in per-skill loss between training settings (53% if it sees only their direction). A predictor on what the neurons say at the first answer
   position explains 77%. But the neurons it picks are mostly thermometers: turning them by hand changes nothing.

## 1. A core from 7 LoRAs

A LoRA's `A` hardly moves from its random start, so each LoRA sees the ideal update through a random window of its input space.
Independent windows overlap and leave gaps. Here the windows of one set are slices of one random rotation, so that together they
cover every input direction exactly once.

```
   random windows (before)                 one rotation, cut into slices (here)
   input directions                        input directions
   ├───────────────────────────┤           ├───────────────────────────┤
     ▓▓▓     ▓▓▓                           ▓▓▓▓
        ▓▓▓▓    ▓▓▓      gaps and              ▓▓▓▓
     ▓▓▓          ▓▓▓    overlaps                  ▓▓▓▓      no gap, no overlap:
   cosine after n:  1/sqrt(1 + d/(n r))                ▓▓▓▓  cosine after n: sqrt(n r / d)
```

Cosine with the ideal core (d = 896 inputs; `down_proj` has 4,864 inputs and gets a proportionally larger rank):

| LoRAs in the mean | 1 | 2 | 4 | 7 or 8 | 16 | 28 | 56 |
|---|---|---|---|---|---|---|---|
| rank 16, independent windows | .15 | .21 | .29 | .39 | .52 | .62 | .75 |
| rank 16, one rotation | .15 | .21 | .29 | .41 | .55 | .70 | .89 |
| rank 128, one rotation | .44 | .57 | .75 | **.89** | | | |

The rank 16 and rank 128 rows are measured against the mean of the earlier 200 LoRAs and corrected for its own cosine of 0.903 with
the ideal. A cleaner check uses two independent sets of 7: their means have cosine 0.818 with each other, so each has
0.904 with the ideal of its own recipe, and the mean of the 14 has 0.949. That mean is called "the ideal" below.
The two savings are separate. A set of 7 at rank 128 has as many rows as 56 LoRAs of rank 16, and 56 at rank 16 with one rotation reach
0.885 where independent windows reach 0.75. A set of 7 takes about a minute on an RTX 4090.

The same check for ten other settings of section 2 (two sets of 7 each, own ideal for each setting):

| Setting | between the two sets | one set vs its ideal | both sets vs their ideal | accuracy of the mean of 14 |
|---|---|---|---|---|
| default | .818 | .904 | .949 | .828 |
| 200 steps | .839 | .916 | .955 | **.850** |
| 12 steps | .780 | .883 | .936 | .769 |
| learning rate 5e-5 | .869 | .932 | .964 | .792 |
| learning rate 8e-4 | .697 | .835 | .906 | .554 |
| loss on the answer only | .720 | .849 | .915 | .833 |
| additions only | .743 | .862 | .923 | .681 |
| subtractions only | .860 | .927 | .962 | .778 |
| attention only | .935 | .967 | .983 | .807 |
| MLP only | .868 | .932 | .964 | .825 |
| `A` kept frozen | .703 | .838 | .909 | .822 |

One set of 7 reaches 0.9 for six of the eleven settings, and 14 LoRAs reach it for all of them.

## 2. Fifty ways to train

Every setting was trained as a set of 7, so that each has its own core. Default: learning rate 2e-4, 50 steps, batch 128, loss
on the whole reply, all questions, all layers.

| Setting | one LoRA (mean of 2) | core | what it shows |
|---|---|---|---|
| default | .814 | .826 | |
| learning rate 2.5e-5, 5e-5, 1e-4 | .744 .788 .806 | .747 .794 .812 | |
| learning rate 4e-4, 8e-4, 1.6e-3 | .815 .778 .680 | .826 **.510** .711 | at 8e-4 the single LoRAs work and their mean does not (.510, and .699 in a repeat) |
| steps 6, 12, 25 | .715 .748 .781 | .739 .765 .806 | |
| steps 100, 200 | .833 .849 | .839 **.851** | the best core of the sweep |
| batch 16, 32 | .754 .786 | .797 .811 | averaging removes the noise of small batches |
| loss on the answer only | .816 | .832 | the reply format does not have to be learned (its loss stays at 2.7) |
| loss on digits only | .702 | .718 | negative answers 3%, everything else as in the default |
| loss on the sign only | .015 | .013 | |
| loss on the format only | .169 | .211 | worse than no training |
| shuffled answers | .001 | .001 | |
| only additions / only subtractions | .672 / .777 | .681 / .780 | subtraction alone teaches addition (.92) and much of × and ÷ |
| only × / only ÷ | .656 / .640 | .657 / .653 | the minus sign is not learned |
| only questions with short / long numbers | .704 / .740 | .713 / .745 | |
| attention only / MLP only | .803 / .806 | .807 / .820 | either half is enough |
| layers 0-7 / 8-15 / 16-23 | .805 / .764 / .655 | .804 / .763 / .654 | early layers alone are nearly enough |
| SGD / frozen `A` / no clipping | .795 / .809 / .809 | .820 / .822 / .821 | the optimiser hardly matters for the score |

The remaining 12 settings are random combinations, used for the predictor. Everything is in `../runs/climb/cells.jsonl`.

## 3. The gradient

### The rule

With `A` fixed at random and `B` starting at zero, Adam divides every entry of `B`'s gradient by its own typical size. Averaged over the random
`A`, the direction information in one row of `B` survives and only the length of the row is lost. So the mean over LoRAs should follow

```
   for every output i of every matrix:      step_i  =  -  (fixed length)  x   gradient_i / |gradient_i|

   plain gradient descent     a few outputs with a large gradient take nearly the whole step
   this rule                  every output neuron walks at the same speed, each in its own best direction
```

Test: run the rule directly on the weights, on the same batches, with no LoRA. Cosine with the ideal core:

| Update | cosine | accuracy |
|---|---|---|
| gradient of the base model, raw | .24 | .000 |
| gradient of the base model, rows normalised | .48 | .257 |
| 50 steps, raw gradient (small: 3% of the core's size) | .30 | .570 |
| 50 steps, Adam on the full matrices | .56 | .816 |
| 50 steps, row rule, one data order | .68 | .811 to .815 |
| **50 steps, row rule, mean of 4 data orders** | **.74** | **.821** |
| G50 | .84 | .832 |

By matrix the cosine is .75 to .81, except for `down_proj` at .44. There the assumption of a fixed `A` is probably worst; this was not
tested further. One gradient step is not enough either: the direction keeps turning as the loss falls.

### Which part of the model carries the improvement

Integrating the gradient along the straight line from the base model to G50 splits the fall in loss over the matrices (the integral agrees with the real
fall to within 24%, from 6 points).

| share of the fall in loss, % | add | sub, answer ≥ 0 | sub, answer < 0 | mul | div |
|---|---|---|---|---|---|
| attention | 38 | 40 | 25 | 37 | 35 |
| MLP, reading side (`gate`, `up`) | 53 | 50 | 52 | 53 | 54 |
| MLP, writing side (`down`) | 10 | 10 | 23 | 10 | 11 |
| layers 0-7 | 63 | 75 | 39 | 43 | 62 |
| layers 8-15 | 29 | 19 | 19 | 31 | 25 |
| layers 16-23 | 9 | 6 | 42 | 26 | 13 |

The skills pull in almost independent directions: the path gradients of two skills have cosine 0.01 to 0.28, highest for addition with
subtraction.

## 4. Climbing by hand

The same gradient was taken with respect to 117,408 gains that a person can name: one per neuron, and for every head its output and its
sharpness (the size of its queries). Everything was chosen on training questions.

### The first step: a lone space silences the minus sign

At the base model, the gradient for negative answers points at a handful of neurons in the last layers. They have nothing to do with subtraction:

```
   "The answer is" + " "  ──►  n22.762, n23.3111, n23.3639 switch on
                                     │  "a bare space was just written, so what comes
                                     │   next is not a bare symbol such as - ( ["
                                     ▼
                               logit of "-" pushed down on every question
                                     ▲
                 n19.1808 pushes "-" up, only when the answer is negative
                 (the verdict of the comparator arrives here, and is outvoted)
```

- On 15 ordinary texts n22.762 has mean activation -6.8 after a lone space and -0.4 after a word. n23.3111 and n23.3639 do the same.
- The tokenizer has a separate token " -", which these neurons leave alone. Without the space in the prefill the base model writes " -"
  and gets 28.5% of the negative answers right (57.7% overall). With the space and n22.762 multiplied by -3 it gets 31.2% (58.0%). The two
  repairs are worth the same.
- LoRAs do this too. In G50 all three neurons are close to 0 at the first answer position and n19.1808 is stronger (15 to 25).

So part of what "learning arithmetic" means in this setup is unlearning a tokenization habit. Leaving out the space is a free
baseline for later work.

### Walking on, one knob at a time

`desk.py climb` takes the knobs with the largest gradient, tries each along its slope, keeps the best one, and repeats. After 16 moves it stops gaining:

`n22.762=-3 h4.13=3 h0.0=1.5 h4.12=1.5 h4.6=0 h0.1=1.25 s14.13=2 n1.1711=3 n5.4383=3 h0.3=0.75 h1.12=1.5 n0.4320=1.5 n14.332=2 h15.1=1.25 s16.10=1.25 h2.5=1.5`

| | all | add | sub ≥ 0 | sub < 0 | mul | div |
|---|---|---|---|---|---|---|
| base | .549 | .693 | .673 | .055 | .588 | .550 |
| n22.762 = -3 | .580 | .691 | .673 | .312 | .588 | .547 |
| 16 gains | .658 | .715 | .805 | .581 | .592 | .628 |
| 300 gains, trained | .790 | .900 | .912 | .826 | .671 | .709 |
| G50 | .832 | .934 | .944 | .905 | .705 | .754 |

Two of the parts that the search found by itself are known from the earlier circuit work: `s14.13`, the head that copies "which number is larger"
to the answer, and `s16.10`, which fetches a digit of the smaller number.

### What the parts mean

| Unit | What it does | In G50 | Trained gain |
|---|---|---|---|
| n1.1711 | "this token is a digit" | x2.0 | x2.0 |
| n6.2095, n7.2591 | count the place: the activation grows along the number | x2.5, x1.6 | n7.2591 x1.4 |
| n5.359, n6.1415, n7.1241 | "this token is + or -" | n5.359 x2.5 | up |
| n0.4320 | "a digit, but not the first one" | | x1.2 |
| h14.13 (sharpness) | copies the comparator's verdict to the answer | | x1.5 |
| h16.6 | fetches the next digit, needed for the borrow | | x1.2 |
| n22.762, n23.3111, n23.3639, n20.293 | hold back the minus sign | near 0 | down |
| n19.1808 | writes the minus sign when the verdict is "negative" | up | x2.3 |

Choosing edits only by this story, not by the search, also works. On 2,000 unseen training questions with equal numbers per skill:

```
  base                                                 44.6
  + minus-sign neurons                                 50.9   ████████████
  + "this is a digit" x2                               51.6   ██████████████
  + operator neurons                                   53.4   █████████████████
  + place counter                                      55.1   █████████████████████
  + sharper verdict copy and digit fetch (4 heads)     56.4   ███████████████████████
```

### How far gains can go

All gains were trained together with a price on moving any of them, then the best were kept and refitted.

| knobs | 5 | 30 | 100 | 300 | about 1,050 | 300 random | all 672 head knobs, no neurons |
|---|---|---|---|---|---|---|---|
| accuracy | .603 | .679 | .754 | **.790** | .787 | .456 and .643 | .770 |

- Removing groups from the 300: early neurons (33 in layers 0 to 7) cost the most, .790 to .648. Then heads of layers 0 to 3 (.718)
  and the minus-sign neurons (.754). No group works alone (.597 at best).
- The gains were trained without seeing a LoRA, yet they agree with G50 on neurons: of the 52 neurons moved by more than 0.25, 77% are moved to
  the same side, rank correlation .60. On heads there is no agreement (.12), so there G50 does something that a gain cannot express.
- Gains generalise less well than G50:

| | validation | test | longer numbers | hard set |
|---|---|---|---|---|
| base | .549 | .509 | .093 | .107 |
| 300 gains | .790 | .701 | .348 | .260 |
| G50 | .832 | .750 | .433 | .397 |

- They also disturb other text more: KL from the base model 0.49 nats per token on prose, against 0.05 for G50. The single neuron: 0.0015.

## 5. Predictors, and what is inside them

Data: the 50 cores, and the loss of each on five skills. Task: predict the losses of a setting that was left out. "Working" leaves out the four settings
that never learned to answer (sign only, format only, shuffled answers, one random mix).

| Predictor sees | R², all 50 | R², 46 working |
|---|---|---|
| size of the core, cosine with G50 | .14 | |
| the core matrices (linear) | .09 | .39 |
| the core matrices, length removed | .28 | .53 |
| how much each neuron and head is turned up or down (linear) | .63 | .58 |
| activation of each neuron at the first answer position (linear) | **.67** | **.77** |

A linear predictor on the matrices is itself a direction in weight space ("more of this, less loss"), so it can be tested as an
edit. It fails: added to the base model it lowers accuracy to .278, and added to G50 it lowers it to .795 at 0.3 times the size of G50, while the same amount of a
shuffled predictor leaves .827. It has learned what distinguishes the settings, not which way is up.

The neuron predictor does carry a way up, but only a short one. Its slopes were turned into gains on all neurons and heads, at a quarter of
the size of the gains of the default core (loss per question, validation):

| | add | sub ≥ 0 | sub < 0 | mul | div |
|---|---|---|---|---|---|
| base | 1.43 | 1.51 | 22.82 | 2.92 | 2.30 |
| base + slopes of the predictor | 1.68 | 1.48 | **4.50** | 3.07 | 2.36 |
| base + the default core's own gains | 0.85 | 0.97 | 16.09 | 2.40 | 1.91 |
| base + slopes of a predictor fitted to shuffled losses | 14.28 | 13.11 | 37.82 | 15.87 | 11.18 |

So it has found the minus sign, which is the largest difference between the settings, and nothing for the other skills. On top of G50 it does not help at any size.

The single units it ranks highest follow the loss closely (rank correlation up to .86, where chance gives .65 at most in 95% of shuffles) and
are still not levers. Seventeen of them were doubled or switched off, as their sign suggested. For 12 the mean loss moves by less than 0.02 in both the base model and G50.
None helps by more than 0.03, and the two largest effects are harmful: switching off n14.1391 raises the loss on division (2.30 to 2.79), and switching off
n10.1452 raises it for addition and negative answers. The gradient of section 4 found levers and the
predictor found thermometers:

```
   predictor:   which units differ between good and bad cores?     →  hundreds, and most of those tried do nothing when turned
   gradient:    which units change the loss when turned?           →  a short list, and turning them works (54.9% to 65.8% with 16)
```

The loss can already be predicted from layers 0 to 3 alone (R² .58), rising to .79 for layers 20 to 23, whose activations nearly are the answer.

## 6. What this does not show

- Every accuracy is on arithmetic with this one prompt. The space result depends on the prefill ending in a space.
- "Ideal" means the limit of averaging more LoRAs of the same recipe, estimated from two halves. It is not known to be unique across recipes: the core
  of the "answer only" setting has cosine .60 with G50 and scores the same.
- Putting a single gain of the 300 back to 1 mostly measures how the gains depend on each other. The largest effect is n0.225 (x0.60): the loss
  rises from 1.1 to 1.8 without it. But this neuron fires only on `<|im_start|>` and `<|im_end|>`, and on the base model alone the same gain does nothing (.444 against .446).
- The refit of the best 10 gains diverged (.177) and is left out of the table.
- Accuracy on 2,000 questions has a standard error of about 0.9 points, so differences between cores around 82% to 83% are not resolved.
- One seed set per setting, except where a repeat is listed.

## Files

| File | |
|---|---|
| `lib.py` | model with hooks, LoRA trainer with sliced windows, evaluation |
| `ladder.py`, `cells.py`, `cross.py` | sections 1 and 2 |
| `law.py` | the update rule |
| `knobs.py`, `neurons.py`, `early.py`, `space.py` | gradients on named knobs, what the neurons do, the lone space |
| `desk.py` | apply, score and search hand edits: `python desk.py val "n22.762=-3 s14.13=2"` |
| `sparse.py`, `groups.py`, `loo.py`, `agree.py` | trained gains and their dissection |
| `predict.py`, `predict2.py`, `predict3.py` | predictors on weights, on neurons, and their test as edits |
| `../runs/climb/` | tables and logs |

Core matrices are in the Hugging Face repo `mild-rgb/qwen2.5-0.5b-arith-lora` under `climb/`.
