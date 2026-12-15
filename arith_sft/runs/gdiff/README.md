# What changes in G between 3 and 50 steps, and which changes matter

Run on 2026-12-15. This is a Markdown copy of the doc https://claude.ai/artifact/KsTTjcrnok19V25e8NQ4Nr . Every table here and more: `summary.txt` in this folder (rebuild with `python summarize_gdiff.py DIR`, where DIR also holds `spectrum.json` and `ig.json` from `gdiff/` on the Hugging Face repo; they are 5 MB each and not copied here).

The shared updates at different step counts differ mainly in direction, and the direction is what carries arithmetic accuracy. Inside each layer the useful difference sits in a handful of rank-1 directions. Across the network it is spread over every layer, with a lot of overlap.

## Summary

Four findings account for the gap between the 3-step G (59.6%) and the 50-step G (83.2%).

1. **Direction, not size.** The 50-step direction shrunk to the 3-step size scores 72.2%. The 3-step direction grown to the 50-step size scores 44.8%, below the base model.
2. **The minus sign.** Of the 291 questions gained between 3 and 6 steps, 190 are subtractions with a negative answer. The score of the "-" token climbs steadily from the first step and passes the digits between 3 and 6 steps.
3. **The 3-step G is partly wrong, not only unfinished.** The part of it that points along the 50-step G scores 67.0% alone. The rest scores 48.4% alone, below the base model, and later training removes it.
4. **A few directions, in every layer.** One rank-1 direction per layer of the difference closes three quarters of the gap. Thirty-two rank-1 pieces are enough to switch the minus sign on. No single layer, layer type or piece is necessary.

```
how much of the difference (G50 - G3) has to be added to the 3-step G

                                              accuracy    gain over the base model (54.9 %), one # per point
3-step G                                        59.6 %    #####
  + 8 whole modules (of 168)                    72.2      #################
  + 32 rank-1 pieces (of 10,752)                74.1      ###################
  + 1 direction in every layer                  77.2      ######################
  + 16 directions in every layer                82.8      ############################
50-step G                                       83.2      ############################
```

## What was compared

Five shared updates G, one per step count. G at s steps is the plain mean of B·A over every LoRA trained for s steps. It is added to the base weights as one dense matrix per layer, at scale 1. No random A is involved anywhere.

```
steps              3       6      12      25      50
LoRAs averaged    350     294     231     199     200     each mean is at cosine 0.90 with the true G
accuracy of G    59.6    74.2    77.8    81.3    83.2 %   base model: 54.9 %
size of G        0.25    0.35    0.54    0.79    1        relative to the 50-step G
```

Every experiment below builds some mixture of these five matrices, adds it to the base model, and scores it. The scoring is the same as in the step-halving run: all 2,000 validation questions, fp32, greedy decoding, prefill "The answer is ". The five accuracies above were reproduced exactly before anything else ran.

One standard error on a single accuracy is about 1 point. Comparisons between two mixtures use the same questions, so they are tighter than that. Each evaluation also records the loss of the right answer, which moves more smoothly than accuracy.

## Methods

Seven methods were chosen, ordered from cheapest to most specific. Each one answers a different question about the difference between two G's.

| # | Method | What is done | What it can show |
| --- | --- | --- | --- |
| 1 | Question breakdown | Split the right/wrong results by operation and by the sign of the answer; read the raw outputs; measure the score of the minus token | Which behaviour each step count adds |
| 2 | Direction versus size | Give each layer of one G the size of the same layer in another G | Whether a longer-trained G is better because it is bigger or because it points elsewhere |
| 3 | Paths and legs | Score points on the straight line between two G's and beyond it; add or remove one leg (G at 2s steps minus G at s steps) | Where along training the accuracy arrives, and whether each leg is useful on its own |
| 4 | Module swaps | Take one layer type, or one layer, from the longer-trained G and everything else from the shorter one, and the reverse | Which layers and layer types carry the difference |
| 5 | Singular directions | Split every layer of G (and of a difference between two G's) into rank-1 directions; keep or drop the top k | How few directions the useful part needs |
| 6 | Gradient attribution | Integrate the gradient of the answer loss along the line from one G to the other | A share of the loss change for every layer and every direction, in one pass |
| 7 | Causal check | Add only the pieces that method 6 ranks highest; compare with random and lowest-ranked pieces | Whether the attribution found the pieces that matter |

Two guards run through all of them. The LoRAs of each step count are split into even and odd seeds, so a quantity can be measured across the two halves with the averaging noise removed. The gradient attribution uses 2,000 training questions that are not in the validation set, so the causal check is not scored on the questions that chose the pieces.

## Result 1: the jump between 3 and 6 steps is the minus sign

Between 3 and 6 steps the model learns to write a minus sign, and that one behaviour is 190 of the 291 questions gained. Every other question type improves gradually across all step counts.

```
accuracy (%)          add    sub, answer >= 0   sub, answer < 0    mul     div      all
questions             512         251                253           468     516     2,000
base model           69.3        67.3                5.5          58.8    55.0     54.9
G at  3 steps        79.1        78.9                3.6          57.1    60.7     59.6
G at  6 steps        85.5        86.5               78.7          62.6    65.1     74.2
G at 12 steps        89.8        90.0               84.2          65.6    67.8     77.8
G at 25 steps        92.6        92.8               87.4          68.2    73.4     81.3
G at 50 steps        93.4        94.4               90.5          70.5    75.4     83.2
```

What the model writes on the 253 subtraction questions whose answer is negative (for example "what is 66-73532"):

```
                 right    right digits,     wrong digits,    minus sign,
                          no minus sign     no minus sign    wrong digits
base model         14          42               168              29
G at  3 steps       9         119               122               3
G at  6 steps     199           1                 6              47
G at 12 steps     213           0                 0              40
G at 25 steps     221           0                 1              31
G at 50 steps     229           0                 0              24
```

The 3-step G already computes the digits on 119 of these questions, three times as often as the base model, but it writes a minus sign on only 12 of them.

The sign that training teaches is a different token from the one the base model uses. The base model starts 83 of the 253 answers with the token " -" (a space and a minus), often followed by wrong digits. Training teaches the token "-" straight after the prefill. Three steps remove the base model's habit (13 answers still start with " -") and have not yet built the new one. At 6 steps 240 answers start with "-", and from 12 steps on at least 252 of the 253 do.

```
first answer token: score of "-" minus score of the best digit (average)

                                    base    3 steps   6 steps   12 steps   25 steps   50 steps
questions with a negative answer   -18.5     -9.7      +4.0      +6.9       +7.3       +7.7
   "-" beats every digit on          0 %      0 %      96 %     100 %      100 %      100 %
subtraction, answer >= 0           -25.0    -17.8     -10.8      -6.1       -7.1       -8.9
```

So the minus sign does not appear from nothing at step 6. Its score climbs from the first step, and the jump in accuracy is the moment it passes the digits. The 3-step G has already covered 39% of the distance from the base model to the 6-step G. Training also raises the score of "-" where it would be wrong, but there it stays far below the digits, and the gap between the two kinds of question widens from 6.5 to 16.6.

No model, at any step count, writes a negative number on any of the 1,747 questions whose answer is not negative. The sign is conditional from the moment it appears.

## Result 2: direction matters, size hardly does

A longer-trained G is better because of where it points, not because it is bigger. Each cell below takes the direction of one G and gives every layer the size it has in another G.

```
accuracy (%), all questions                       base model: 54.9

                       size taken from G at ... steps
direction of G at       3       6      12      25      50
      3 steps         59.6    59.2    56.5    50.8    44.8
      6 steps         70.0    74.2    73.9    71.0    66.3
     12 steps         72.9    76.2    77.8    78.2    74.5
     25 steps         73.6    77.0    79.6    81.3    81.5
     50 steps         72.2    76.2    80.2    82.5    83.2
```

Reading down a column, size is fixed and only direction changes. At the size of the 3-step G, the 50-step direction scores 72.2% against 59.6%. That is 12.6 of the 23.6 points between the two G's, from direction alone, at a quarter of the final size. Reading along the top row, the 3-step direction only gets worse as it grows, and at full size it is 10 points below the base model.

The same test for the minus sign: the 3-step direction never writes it at any size (0.8% to 5.9%). The 6-step direction writes it even when shrunk to the 3-step size (54.2%).

### The 3-step G contains a part that later training removes

Split each layer of the 3-step G into the part that lies along the 50-step G and the rest. The two parts do opposite things.

```
   G at 3 steps          =     part along G50      +      the rest
      59.6 %                       67.0 %                  48.4 %
                              (base model: 54.9 %)     6.5 points BELOW base,
                                                       minus sign: 0 of 253
```

The part along the final direction is already worth 12 points. The rest costs 6.5 points on its own and holds the minus sign back: the score of "-" against the best digit is -6.7 with the first part alone and -9.7 for the whole 3-step G. The same split at 6, 12 and 25 steps gives a rest worth 53.1%, 57.5% and 57.6%, so the harmful part fades as training goes on. Adding the 3-step rest on top of the 50-step G costs 2.4 points (80.8%).

## Result 3: the G's lie on one smooth path, and its legs overlap

Accuracy rises all the way along the straight line from the 3-step G to the 50-step G, with no dip. A quarter of the way along is already better than the 6-step G.

```
mixture  (1 - t) x G3  +  t x G50          accuracy    minus-sign questions
  t = 0      the 3-step G                    59.6 %          3.6 %
  t = 1/8                                    70.0           41.9
  t = 1/4                                    76.6           81.8      (6-step G: 74.2 and 78.7)
  t = 3/8                                    78.6           84.6
  t = 1/2                                    80.6           87.0
  t = 3/4                                    82.5           87.4
  t = 1      the 50-step G                   83.2           90.5
  t = 1.25   past the 50-step G              82.8           91.3
  t = 1.5                                    82.3           92.1
```

Going past the 50-step G along the same line gains nothing overall. Stretching one leg helps a little and then fails: the 6-step G plus twice the 6-to-12 leg scores 79.7% (the 12-step G scores 77.8%), and three times the leg falls back to 78.0%. The 3-step G plus three times the 3-to-6 leg scores 71.9%. A short-trained G cannot be extrapolated into a long-trained one.

### Each leg helps on its own, and none is needed

A leg is the difference between the G's of two neighbouring step counts. Each one was added to the base model alone, and each one was removed from the 50-step G.

```
leg               size        leg alone on the base model      50-step G without the leg
               (G50 = 1)      accuracy    minus-sign qs         (the full G50 scores 83.2 %)
G3  (0 to 3)     0.25          59.6 %         3.6 %                  80.8 %
G6  - G3         0.13          64.2          36.8                    82.0
G12 - G6         0.22          71.8          64.8                    82.8
G25 - G12        0.30          72.7          68.8                    81.6
G50 - G25        0.34          63.5           9.9                    81.3
                               (base model: 54.9 % and 5.5 %)
```

Every leg alone beats the base model, and taking any one leg out of the 50-step G costs at most 2.4 points. The useful content is spread over the legs with a lot of overlap. The minus sign sits mainly in the middle three legs.

The legs turn steadily. Neighbouring legs have cosine 0.72 to 0.93 with each other. The first and the last have cosine 0.19, so the last doubling of training moves the weights almost at right angles to the first three steps.

One caution on wording: each G comes from its own training runs, with the learning-rate schedule squeezed into that many steps. A leg is the difference between two such means. It is not literally what steps 4 to 6 of one run did.

## Result 4: no layer type or layer is necessary, and several are enough

Taking a single layer type from the 50-step G and everything else from the 3-step G recovers up to 18.3 of the 23.6 points. Doing the reverse, putting one 3-step layer type into the 50-step G, costs at most 1.2 points.

```
"in":  the 3-step G with one layer type taken from the 50-step G
"out": the 50-step G with one layer type taken from the 3-step G

                             in: accuracy   minus sign     out: accuracy   minus sign
nothing swapped                 59.6           3.6            83.2           90.5
q_proj                          62.6           5.1            82.9           88.9
k_proj                          61.5           4.7            83.2           90.1
v_proj                          65.5          10.3            83.1           89.7
o_proj                          70.8          47.4            83.0           88.9
gate_proj                       75.3          76.7            83.1           88.1
up_proj                         77.9          83.0            82.0           87.4
down_proj                       73.3          75.1            83.5           89.3
all attention (q, k, v, o)      77.8          79.1            81.3           87.0
all MLP (gate, up, down)        81.3          87.0            77.8           79.1
```

The 50-step attention layers alone reach 77.8% and the 50-step MLP layers alone reach 81.3%. Each half carries most of the gain without the other, which is the same overlap as in the legs of Result 3. The three MLP types are the strongest single types. down\_proj, the type that grows latest, is not special here.

Layers behave the same way. Any one layer from the 50-step G adds at most 5.9 points (layer 0), and reverting any one layer of the 50-step G costs at most 0.8 points. Blocks of layers add up smoothly, with the early layers worth somewhat more:

```
layers taken from the 50-step G (the rest from the 3-step G)

layers 0-3      69.0 %          layers 4-23      80.0 %
layers 0-7      76.6            layers 8-23      76.4
layers 0-11     79.9            layers 12-23     73.6
layers 0-15     82.3            layers 16-23     70.2
layers 0-19     82.7            layers 20-23     65.6
```

### Where the minus sign is easiest to switch on

At 6 steps the minus sign is in the MLP layers. The 3-step G with the 6-step MLP layers scores 66.8% on the minus-sign questions. With the 6-step attention layers instead it scores 7.9%. No single MLP type is enough (up\_proj alone: 10.7%, gate and up together: 40.3%).

By 50 steps the sign can be switched on from a small block. The table swaps one layer type in one third of the network into the 3-step G.

```
minus-sign questions (%), one block taken from the 50-step G        (3-step G: 3.6)

                 q      k      v      o     gate     up     down
layers  0-7     5.1    4.3   10.7   10.7   10.3    14.6     8.3
layers  8-15    4.0    4.3    4.7    5.5    8.7     9.1     5.9
layers 16-23    4.3    3.6    2.8    2.8   13.8    37.9    43.5
```

The up\_proj and down\_proj layers of the last third stand out. This agrees with the eight modules that the gradient attribution ranks first (Result 6), which are MLP layers around layers 16 to 19 plus three early up\_proj layers.

From 6 to 50 steps there is no such focus. Every layer type adds between 0.8 and 4.6 points when swapped in alone, out of 9.0 in total.

## Result 5: one direction per layer carries most of it

Each layer's G is a matrix, and a matrix can be split into rank-1 directions ordered by strength. A layer has up to 896 of them. Keeping only the strongest one per layer of the 50-step G gives 77.8%, which is 81% of its gain over the base model.

```
accuracy (%) with only the k strongest directions of G kept in every layer

directions kept, k          1       2       4       8      16      all
G at 50 steps             77.8    79.8    81.0    82.1    83.0    83.2
G at  6 steps             64.2    68.5    70.6    72.2    73.2    74.2
G at  3 steps             57.6    58.4    58.8    59.5    59.5    59.6

G at 50 steps with its
k strongest REMOVED       74.2    72.1    69.7    63.8    58.7    54.9  (= base)
```

Sixteen directions per layer come within 0.2 points of the full 50-step G, and eight within 1.1 points. The top one is sufficient for most of the gain but not necessary: without it the rest still scores 74.2%. The useful content is low-rank and repeated across the first handful of directions.

The difference between two G's is low-rank in the same way. One direction per layer of (G50 minus G3), added to the 3-step G, closes three quarters of the gap and turns the minus sign on.

```
k strongest directions of the difference, added to the 3-step G (59.6 %, minus sign 3.6 %)

                                       k = 1      2       4       8      16      all
G3 + (G50 - G3):  accuracy              77.2    78.8    80.5    81.5    82.8    83.2
                  minus-sign questions  84.2    84.6    85.4    88.1    89.7    90.5
G3 + (G6 - G3):   accuracy              68.8    70.8    71.9    73.0    73.6    74.2
                  minus-sign questions  56.9    68.4    70.4    73.1    77.1    78.7
```

### What the spectra look like

The shape of the spectrum is the same at every step count. The strongest direction holds 46% to 50% of a layer's squared size, and the first eight hold about 89%. Training longer does not spread G over more directions.

The direction that ends up strongest is the slowest to start. The table shows how strong each direction of the 50-step G already is inside the shorter-trained G's.

```
strength inside the G at s steps, as a fraction of its strength in the 50-step G (median layer)

steps     direction 1     directions 2 to 4     direction 8     direction 16
   3         0.13            0.22 - 0.25           0.22            0.17
   6         0.24            0.33 - 0.37           0.34            0.28
  12         0.44            0.53 - 0.55           0.52            0.43
  25         0.74            0.79 - 0.80           0.77            0.69
```

Swapping strengths between G's confirms Result 2 at the level of single directions. The 50-step directions with the 3-step strengths score 72.0%. The 3-step directions with the 50-step strengths score 45.8%.

Noise check: a direction found in the even-seed half of the LoRAs was measured in the odd-seed half. Directions 1 to 8 reappear at 0.44 to 0.80 of their strength, lowest for the small difference G6 minus G3. By direction 64 this is about 0.1, so the tail is mostly averaging noise and nothing is read from it here.

## Result 6: spread over every layer, concentrated in a few directions

Gradient attribution gives every layer a share of the loss change between two G's. From the 3-step to the 50-step G the loss of the right answer falls by 2.40, and the shares add up to 2.40, so nothing is left unexplained by the method.

The change is not located in a few layers. 167 of the 168 modules help, no module has more than 2.3% of the total, and the best 16 together have 28%. Per layer of the network the share is between 1% and 7%, lowest in layers 10 to 13 and in the last two.

```
share by layer type (%)                  q      k      v      o     gate     up    down
size of the 50-step G (squared)         5.8    0.9    1.1    7.7    33.4    38.3    12.8
loss change, base to 50-step G          3.3    1.7    7.9   14.7    21.1    31.1    20.2
loss change, 3-step to 50-step G        3.3    1.4    6.5   14.0    21.8    30.9    22.1
```

Three quarters of the effect is in the MLP layers, which is also where most of G is. Relative to their size, the layers that write into the residual stream (v, o and down\_proj) do more than their share, and gate\_proj and up\_proj do less.

Within a layer the picture is the opposite of spread out. The strongest direction of each layer's difference accounts for 66% of the loss change, and the first eight for 91%.

### Causal check: adding only the top-ranked pieces

The attribution was computed on training questions. The pieces it ranks highest were then added to the 3-step G and scored on the validation questions.

```
whole modules of (G50 - G3) added to the 3-step G

                              accuracy     minus-sign      share of the difference
                                           questions       (squared size)
none: the 3-step G             59.6 %         3.6 %               0 %
 8 ranked highest              72.2          64.8                13
 8 largest                     68.3          50.6                18
 8 random (two draws)       62.2, 62.7     5.1, 5.5             3 to 4
 8 ranked lowest               60.1           3.6                 1
16 ranked highest              75.8          79.8                26
16 largest                     73.4          74.3                33
32 ranked highest              78.0          82.2                45
32 largest                     77.2          81.4                55
32 random (two draws)       74.2, 75.1    73.5, 76.7           19 to 25
64 ranked highest              81.8          86.2                72
64 ranked lowest               64.8           7.1                 8
all 168: the 50-step G         83.2          90.5               100
```

Eight modules out of 168 recover 12.6 of the 23.6 points. They are L19.down, L16.down, L16.up, L16.gate, L17.up, L0.up, L3.up and L5.up: all MLP, in two groups of layers (0 to 7 and 14 to 21). Random or low-ranked sets of the same count do almost nothing. The eight modules with the largest difference do less (68.3%) with more weight change, so the ranking finds more than size.

The same test with single rank-1 directions as the pieces (10,752 candidates: 64 directions in each of 168 modules):

```
pieces added to the 3-step G     ranked by attribution     ranked by strength      random
                                 accuracy (minus sign)     accuracy (minus sign)
    32                              74.1  (78.7)              72.5  (76.7)        59.7  (3.6)
   128                              76.8  (83.0)              76.5  (83.4)        60.2  (4.0)
   512                              80.8  (86.2)              79.6  (84.6)        61.6  (5.9)
 2,048                              82.7  (89.3)              82.7  (89.3)        74.5 (73.5)
```

Thirty-two rank-1 pieces take the 3-step G from 59.6% to 74.1% and switch the minus sign on. Each is the strongest direction of one module (28 MLP modules and 4 attention output layers), in layers 0 to 7 and 14 to 21. They are 0.3% of the candidate pieces and 27% of the squared size of the difference.

Ranking by attribution beats ranking by plain strength by 0 to 1.6 points. So a simple rule works nearly as well as the gradient method: the strongest directions of the difference are the ones that matter.

The pieces are sufficient but not individually necessary. Removing those 32 pieces from the 50-step G costs 0.3 points. Removing the top 128 costs 8.7 points, and the top 512 cost 15.2 points and take the minus sign down to 10.7%.

### The minus sign switches on at a threshold

The minus sign does not sit in one place. It appears once enough of the difference has been added, from almost anywhere: 32 random modules of (G50 minus G3) give 74% to 77% on the minus-sign questions, and 8 well-chosen ones give 65%. Along the straight line from the 3-step to the 6-step G it goes 3.6%, 7.9%, 34.0%, 67.2%, 78.7% in four equal steps.

This also explains why the small 3-to-6 difference is harder to cut down. Its 32 top-ranked modules reach 26% on the minus-sign questions and its 64 top-ranked reach 66%, where the full difference reaches 79%.

## Limits

- **Different runs, not checkpoints.** Each G comes from LoRAs trained from scratch for that many steps, with the learning-rate schedule squeezed to fit. The differences here mix "more steps" with "a different schedule". Checkpoints at steps 3, 6, 12 and 25 of the 50-step runs would separate the two.
- **The ranking leans towards the minus sign.** The gradient attribution follows the loss, and the loss change on minus-sign questions is about ten times larger than on any other type. The causal check was not repeated for multiplication or division alone, which improve slowly and may sit elsewhere.
- **Weights only.** A direction here is a rank-1 piece of a weight matrix. Nothing in this run says what a direction reads from the activations or what it writes to them.
- **One validation set.** Differences under about 1 point between two mixtures are within noise (standard error 0.4 to 0.9 points for a paired difference).
- **Averaging noise.** Each G is a mean at cosine 0.90 with the true shared update. The even-seed and odd-seed halves give the same accuracy, and the noise sits in the weak directions that these results do not rely on.

## Next steps

1. Look at what the top directions read and write: compare the output side of the late MLP directions (layers 16 to 19) with the "-" token's unembedding, and find which token positions drive their input side.
2. Save checkpoints inside single 50-step runs and repeat Results 1 to 3 on them.
3. Repeat the causal check with the attribution computed on multiplication and division only.
4. Train LoRAs on only the 8 top-ranked modules and see whether they reach the same accuracy.

## Where things are

- **Code** on `main` of [mild-rgb/many-finetunes](https://github.com/mild-rgb/many-finetunes), in `arith_sft/`: `g_diff.py` (all experiments, in stages), `run_gdiff.sh` (RunPod driver), `summarize_gdiff.py` (every table in this doc and more).
- **Full tables**: `arith_sft/runs/gdiff/summary.txt`, with a README beside it.
- **Raw results** on the Hugging Face repo `mild-rgb/qwen2.5-0.5b-arith-lora` under `gdiff/`: `results.jsonl` (573 evaluated mixtures, each with right/wrong per question), `preds.json` and `raw.json` (model outputs), `gg.json` (noise-corrected inner products per layer), `spectrum.json`, `ig.json` (attribution per module and per direction), `extra.json` (minus-token margins).
- **Cost**: 58 minutes on one RTX 5090, about $1.35. One evaluation of 2,000 questions takes 2.5 seconds.
