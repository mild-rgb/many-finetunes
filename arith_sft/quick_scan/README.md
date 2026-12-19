# Quick scan: is there a sign comparator in this model, and where?

`RESEARCH_STORY.md` took weeks of patching to find how Qwen2.5-0.5B decides the sign of `a - b`:
a compare stage (blocks 8 to 11), a collect head (12.8) that gathers the verdict on b's last digit,
a bus head (14.13) that copies it to the answer, and late MLPs that write the minus sign.
This folder is the fast version of that search, made to run on any chat model, and its results on 12 models.

The replication of the original, slow process on the same models is in `../cross_model/`.
`results/versus.md` lines the two up.

## The process

```
 1. behaviour     can the model tell the sign at all? (AUC of minus-vs-digit logit)        seconds
 2. calibrate V   ~1,000 minimal pairs (X - Y against Y - X, same digits, sign flipped):   0.1 to 0.6 min
                  difference of means = one "verdict direction" per block and position
 3. locate        swap the residual stream between the two prompts of a pair, one block    1 to 12 min
                  and one token group at a time: where does the verdict live?
 4. V x weights   score every head from its weights: does it write the verdict direction   seconds
                  of the next stage when fed the verdict direction of the previous one?
                  times one attention pattern from the calibration run
 5. confirm       per-head patching (the slow ground truth), one-token verdict transplant  2 to 27 min
```

Steps 1 to 4 are the quick scan (a few minutes on one A40). Step 5 is only there to check that step 4 is right.

`V x weights` is the "calibrated matrix" idea: V is fitted once per model from forward passes,
then `v_out . W_O W_V v_in` ranks the heads with no patching.

## What came out

Ten of the twelve models can tell the sign (AUC 0.85 to 1.00 at 6 digits). All ten use the same layout as Qwen2.5-0.5B:

```
C = X's digits reach Y (compare)     === verdict sits on Y's last digit (collect)
~~~ verdict in transit, parked on the tokens in between     A = verdict at the answer position

                first block                                  last block
Qwen2.5-0.5B   |...................C.....====A....................|  24 blocks
Qwen2.5-1.5B   |.....................C.=============A.............|  28 blocks
Qwen2.5-3B     |.......C....................=====~~~~~~~A.........|  36 blocks
Qwen2.5-7B     |.........C.................=====~~~~A.............|  28 blocks
Qwen3-0.6B     |.....C.................======~~~~~~~A.............|  28 blocks
Qwen3-1.7B     |.....C.................====~~~A...................|  28 blocks
SmolLM2-1.7B   |.................C.........====~~A................|  24 blocks
gemma-2-2b     |............C....========~~~~~~~~~~A..............|  26 blocks
Llama-3.2-1B   |.........C.........=========A.....................|  16 blocks
Llama-3.2-3B   |.........C......=====~~A..........................|  28 blocks
```

1. **Same three stages everywhere.** In every model the verdict is gathered on the last token of the second
   operand, in the middle of the network (0.32 to 0.56 of the depth), and then moved to the answer position.
   A single direction carries 43% to 91% of the sign signal there.
2. **The verdict is causal.** Adding the wrong verdict direction on that one token drops digit accuracy on
   negative answers (7 digits) from 0.29 to 0.09 (Qwen2.5-0.5B), 0.85 to 0.23 (1.5B), 0.90 to 0.13 (3B),
   0.78 to 0.15 (7B), 0.41 to 0.06 (Qwen3-0.6B), 0.70 to 0.25 (Qwen3-1.7B), 0.74 to 0.09 (Gemma),
   0.34 to 0.06 (Llama 1B, 6 digits). A random direction of the same size changes nothing.
   It is weak in SmolLM2-1.7B (0.58 to 0.15 at 4 digits, 0.17 to 0.12 at 7) and in Llama 3B (0.82 to 0.69 at 8 digits).
3. **Bigger and newer models take more hops.** Qwen2.5-0.5B, 1.5B and Llama 1B move the verdict from Y's last digit
   straight to the answer in one block. Qwen2.5-3B and 7B, both Qwen3 models and Gemma first park it on the template
   tokens between the question and the answer for 2 to 5 blocks (36% to 50% of the signal sits there).
   SmolLM2-1.7B and Llama 3B are in between (22% to 31%, one block).
4. **The compare stage is earlier than in Qwen2.5-0.5B.** X's digits are usable at Y's tokens by block 3 to 6
   in seven of the ten models, well before the collect stage.
5. **Negative control.** SmolLM2-135M and 360M cannot tell the sign (AUC 0.60 to 0.73). The scan finds no
   stable collect stage, no steering effect and gating R2 of 0.01 to 0.06 there, as it should.

## Does the matrix idea work?

Yes, when V is calibrated on the model itself. No, when V is carried over from another model.

| question | answer |
|---|---|
| Does `V x weights` (times attention) name the collect head that patching finds? | Rank 1 in 9 of 10 models, rank 4 in Llama 3B. With weights alone: rank 1 or 2 in 10 of 10. |
| Does it name the head that takes the verdict off Y's last digit (the bus)? | Its top pick has patch rank 1 to 3 at the answer position in 9 of 10. In SmolLM2-1.7B the top pick is wrong and the second pick is the right head. |
| Does it name the late heads that deliver the verdict in multi-hop models (Qwen2.5-3B 34.7, Gemma 21.6)? | No. The score is calibrated for the hop off Y's last digit only. |
| Does it rank the MLP neurons? | No. MLP weight scores did not track patching (rank correlation 0 to 0.2 on Qwen2.5-0.5B). |
| Can V be carried from Qwen2.5-0.5B to another Qwen through a map fitted on token embeddings, so that no forward pass is needed? | No. The carried direction has cosine 0.03 to 0.17 with the model's own, steers 0% to 2% of the signal (own direction: 52% to 86%), and ranks the true collect head 186th to 440th. It reads the sign with AUC 0.78 to 1.00 at the collect stage, but a shuffled map also gives AUCs far from 0.5, so that reading is weak evidence. |

So the practical recipe is: calibrate per model (under a minute), locate by residual swaps (minutes), rank heads by `V x weights`.

Heads found (0-based `block.head`), with the share of the sign signal each moves when patched alone:

| model | place-matching head (attention, and patching at Y) | collect head | bus head (first hop) | late answer heads |
|---|---|---|---|---|
| Qwen2.5-0.5B | 9.11 | 12.8 (0.54) | 14.13 (0.30), 14.5 | 16.8 |
| Qwen2.5-1.5B | 12.11 | 13.11 (0.07), 16.8, 15.9 | 20.10 (0.18), 20.4 | 23.9 |
| Qwen2.5-3B | 19.0 | 20.12 (0.42) | 24.5 (0.05), 24.7 | 34.7 (0.22), 35.12 |
| Qwen2.5-7B | not clear | 9.14 (0.05), spread over many heads | 18.15 (0.07) | 19.2, 25.15 |
| Qwen3-0.6B | not clear | 13.11 (0.23), 14.12 | 17.0 (0.37) | 24.2, 20.13 |
| Qwen3-1.7B | 12.1 | 13.11 (0.36) | 17.0 (0.14), 17.11 | 27.5, 24.9 |
| SmolLM2-1.7B | 10.1, 8.6 | 13.1 (0.29) | 15.12 (0.28) | 16.12, 21.29 |
| gemma-2-2b | not clear | 9.4 (0.24), 7.7 | 13.2 (0.12) | 21.6, 23.0 |
| Llama-3.2-1B | 5.22 | 6.15 (0.30) | 9.23 (0.71) | 15.24 |
| Llama-3.2-3B | 5.17 | 9.20 (0.33) | 13.18 (0.21), 13.1 | 14.10 |

## Against the replication of the original process

`results/versus.md` (made by `versus.py`) compares with `../cross_model/results/` on the nine models both threads ran.
Seven of them can tell the sign (Qwen2.5 0.5B, 1.5B, 3B, Qwen3 0.6B, 1.7B, SmolLM2-1.7B, Gemma 2B). On those seven:

| what | agreement |
|---|---|
| Hand-over to the answer: the replication's block where the answer position overtakes Y's last digit lies between the quick scan's "leaves Y's last digit" and "half of it at the answer" blocks | 7 of 7 |
| Compare: the replication's compare block (where cutting the Y-reads-X attention hurts most) holds one of the quick scan's top 3 place-matching heads | 7 of 7 (top pick in 4) |
| Bus head: the quick scan's top pick is in the replication's head lists (14.13, 20.10, 24.5, 17.0, 17.0, 13.2) | 6 of 7, miss on SmolLM2-1.7B (second pick 15.12 is right) |
| Collect head: the quick scan's top pick is in the replication's top 8 heads (12.8, 20.12, 13.11, 13.11, 13.1) | 5 of 7. In Gemma the second pick (7.7) is. In Qwen2.5-1.5B the replication has no collect head. |
| Collect block: the block whose last-digit-reads-Y knock-out hurts most lies in the quick scan's collect blocks | 4 of 7 |

The three collect-block misses (Qwen2.5-1.5B, Qwen3-0.6B, Gemma) are models where the replication's single-block
knock-out finds no collect block at all (89% to 94% of the signal is left whichever block is cut). The quick scan
still finds the verdict on Y's last digit there by residual swaps (56% to 89% of the signal), and pushing the wrong
verdict on that token breaks the answers, so the stage exists but is spread over several blocks.

"Compare" means two things. The replication's compare block is the place-matching head (9, 12, 19, 12, 12, 10, 6).
The block where X's digits first become usable at Y's tokens is much earlier in the bigger models
(5 in Qwen2.5-3B, 3 in both Qwen3 models), so the first-reach number in the tables is not the compare block of the original story.

## Files

- `quick_scan.py MODEL_ID OUT [stage ...]` with stages `beh cal locate comp weights sig transplant transfer`.
  Environment variables are listed at the top of the file. `transfer` needs `REF=` the output folder of the reference model.
- `table.py DIR [tag ...]` makes one record per model (`table.json`), `report.py` turns it into `tables.md`,
  `versus.py` compares with the replication, `summarize.py` prints a long per-model summary.
- `results/<tag>/` holds the raw JSON of every stage and the log. Tags: `qwen05 qwen15 qwen3 (Qwen2.5-3B) qwen7 qwen3_06 qwen3_17
  smol135 smol360 smol17 gemma2 llama1 llama3`.
- `results/tables.md` has all the numbers behind this page.

## Limits

- One task format (`What is X - Y?` in the model's chat template, answer prefilled up to the sign), operands of equal length.
- Llama splits numbers into 3-digit chunks, so its "last digit" is the last chunk and the step-versus-clock test was skipped.
- The step-versus-clock ablation here is done at one block only and is weaker than the replication's; use `../cross_model/` for that.
- Per-head patching used 25 pairs per stratum; small shares (under 0.05) are noisy.
