# The comparator search, repeated on eight other small models

19 December 2026. The search that found the sign comparator in Qwen2.5-0.5B (Chapters 9 and 10 of `../RESEARCH_STORY.md`, code `../sign_circuit.py`) was run again, unchanged in method, on nine untuned chat models from four families. This folder holds the script, the raw results and the comparison.

## The short version

- **The comparator is not special to Qwen2.5-0.5B.** Seven of the nine models already separate negative-answer from positive-answer subtractions at the answer position before any training (AUC 0.92 to 0.99). None of them writes the minus sign under this prompt.
- **It needs a minimum size.** SmolLM2-135M and SmolLM2-360M have no comparator (AUC 0.58 and 0.59). Qwen3-0.6B has half of one: it knows which operand is longer, but cannot compare digits of same-length numbers (AUC 0.69, and at chance once the first digit ties).
- **Where it exists it has the same shape.** b's digits read a's digits, the verdict gathers on b's last digit, one or two heads copy it to the answer position at 58% to 75% of the depth, and late MLPs turn it toward "-".
- **It uses a step, not a clock, in every family.** Removing the single step direction at the deciding digit removes about half of the sign signal for digits 2 and 3 and all of it for digit 4. Removing the three clock directions removes nothing (0.93 to 1.18 left). The clock pattern is still there in every model, as large as the step.
- **Bigger models spread the work.** In Qwen2.5-3B no single block and no single direction is a bottleneck any more, although the same route is visible.

```
  tokens      what is   a1 a2 a3 a4   -   b1 b2 b3 b4   ...  The answer is  [ ]
                                                                             ^ answer position
  COMPARE   b's digits read a's digits                 23% to 53% of depth
     |
  COLLECT   the verdict gathers on b4 (b's last digit)
     |
  COPY      b4 --> answer position, by 1 to 3 heads     58% to 75% of depth
     |
  WRITE     MLPs in the last quarter raise "-"

  same route in Qwen2.5 (0.5B, 1.5B, 3B), Qwen3-1.7B, SmolLM2-1.7B, gemma-2-2b
```

## Results by model

Blocks and heads are 0-based, head = block.head. `h_L` is the residual stream after block L-1. Numbers in square brackets are block divided by number of blocks.

| Model | Blocks | AUC all / same length | Comparator | Compare block | Verdict on b4 from | Copy block | Verdict at answer from | Compare and collect heads | Copy heads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B (reference) | 24 | 0.92 / 0.88 | yes | 9 [0.38] | h11 | 14 [0.58] | h15 | 8.7, 9.11, 10.2, 12.8 | 14.13, 14.5 |
| Qwen2.5-1.5B | 28 | 0.94 / 0.92 | yes | 12 [0.43] | h13 | 20 [0.71] | h21 | 12.11 | 20.10, 16.10 |
| Qwen2.5-3B | 36 | 0.97 / 0.96 | yes, spread out | 19 [0.53] | h17 | 27 [0.75] | h26 to h35 | 19.0, 20.12, 24.5 | 27.6 |
| Qwen3-0.6B | 28 | 0.93 / 0.69 | length only | 12 [0.43] | h7 | 17 [0.61] | h18 | 12.1, 13.11 | 17.0 |
| Qwen3-1.7B | 28 | 0.98 / 0.97 | yes | 12 [0.43] | h10 | 17 [0.61] | h18 | 12.1, 13.11 | 17.11, 17.0 |
| SmolLM2-135M | 30 | 0.58 / 0.54 | no | | | | | | |
| SmolLM2-360M | 32 | 0.59 / 0.62 | no | | | | | | |
| SmolLM2-1.7B | 24 | 0.97 / 0.95 | yes | 10 [0.42] | h12 to h14 | 17 [0.71] | h16 | 13.1 | 15.12, 16.9 |
| gemma-2-2b-it | 26 | 0.99 / 0.97 | yes, the cleanest | 6 [0.23] | h7 | 16 [0.62] | h15 | 6.5, 7.7 | 13.2 |

How to read the columns. "AUC" is how well LD (score of "-" minus the best digit score) separates negative from positive answers, over all operand lengths and over same-length operands only. "Compare block" is the block where cutting b's attention to a hurts most. "Verdict on b4 from" and "Verdict at answer from" come from patching the residual stream between paired prompts. "Copy block" is the block whose attention from the template to the operands matters most.

### Step against clock at the deciding digit

Share of the sign gap left after removing a pattern from the residual stream of b's deciding digit. 1.00 means nothing changed. Digit 1 always has a second path (as in the original), so digits 2 to 4 are the test.

| Model | At | Step, digits 1 to 4 | Clock (3 directions), digits 1 to 4 | 3 random directions |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B, original run on G6 | h12 | 0.82, 0.46, 0.34, 0.22 | 0.97 to 1.01 | 1.00 |
| Qwen2.5-0.5B, this run on the base model | h12 | 0.84, 0.52, 0.49, 0.28 | 1.00, 0.99, 0.99, 1.17 | 1.00 to 1.02 |
| Qwen2.5-1.5B | h13 to h17 | 0.97, 0.63, 0.71, 0.53 | 1.03, 1.00, 1.02, 1.05 | 1.00 |
| Qwen2.5-3B | h13 to h27 | 0.99, 0.94, 1.01, 0.45 | 1.00, 0.97, 0.99, 1.11 | 1.00 |
| Qwen3-1.7B | h13 to h15 | 0.97, 0.59, 0.55, -0.15 | 0.97, 0.97, 0.93, 1.12 | 1.00 |
| SmolLM2-1.7B | h12 | 0.89, 0.47, 0.64, -0.06 | 0.97, 0.96, 1.09, 1.03 | 1.00 |
| gemma-2-2b-it | h7 to h13 | 0.96, 0.74, 0.62, -0.02 | 1.00, 1.06, 1.06, 1.18 | 1.00 |

Qwen3-0.6B and the two small SmolLM2 models are left out because they have no sign gap to remove at digits 2 to 4.

## What matches the original and what does not

**Matches.**

- The reference run reproduces the original numbers: validation accuracy 54.9%, LD -18.6 against -25.0, gap 6.4, AUC 0.92, the same AUC by first differing digit, compare block 9, collect blocks 10 and 12 with head 12.8, copy block 14 with heads 14.13 and 14.5, write MLPs 19, 14, 15. The same top heads come out (8.7, 9.11, 10.2, 12.8, 14.13).
- The route a's digits, then b's digits, then b's last digit, then the answer position appears in all six full comparators. For pairs that differ only in a, cutting b's attention to a removes the whole gap (-0.14 to 0.14 left), and so does cutting the template's attention to b's digits (-0.21 to 0.11 left). So a's digits reach the answer only through b.
- The copy heads read b's last digit with attention 0.57 to 0.70 in five of the six. Qwen2.5-3B's 27.6 looks mostly at b's first digit (0.40).
- The sign feature is specific to subtraction. On addition prompts the same read-out is near chance (AUC 0.29 to 0.65).
- Step and not clock, in four families.

**Differs.**

- **Depth.** The compare stage sits at 38% to 53% of the depth in the Qwen and SmolLM2 models but at 23% in gemma-2-2b. The copy step is later in relative terms in the bigger Qwen2.5 models (58%, 71%, 75%).
- **Redundancy grows with size.** In Qwen2.5-0.5B one block (14) is a bottleneck: blocking the template's attention to the operands in that block alone leaves -0.03 of the gap. The same test leaves 0.54 in Qwen2.5-1.5B, 0.61 in gemma-2-2b, 0.58 in SmolLM2-1.7B, 0.73 in Qwen2.5-3B and 0.89 in Qwen3-1.7B. The original finding "one route, one bottleneck" holds only for the smallest model.
- **Qwen2.5-3B does not keep the comparison in one direction at one token.** Removing the step at digits 1 to 3 changes nothing (0.94 to 1.01). The step pattern is present and large, so the model either holds it at several positions or re-derives it. This was not traced.
- **Qwen3-0.6B compares lengths and not digits.** Its AUC by first differing digit for 4-digit operands is 0.93, 0.61, 0.43, 0.30. It still has the same heads as its bigger sibling (below).
- **Qwen3-1.7B is the only model that sometimes writes negative answers** (36% of negative-answer validation questions, 0% to 6% elsewhere). After the prefill its most common first token on negatives is " **", the start of a bold answer, and not a digit.

**One surprise.** Qwen3-0.6B and Qwen3-1.7B use heads with the same indices: 12.1 and 13.11 to compare, 17.0 and 17.11 to copy, 0.7, 15.9 and 24.9 in the top eight of both. Both have 28 blocks of 16 heads. The Qwen2.5 sizes share no such indices. This suggests the two Qwen3 models are related by more than architecture (for example distillation or a shared initialisation), which was not checked.

## Second round: larger and newer models (19 Dec 2026)

Same script, full precision (float32), on eleven more models. `results/comparison.txt` and `landmarks.json` now cover all twenty that produced a summary.

| Model | Released | Sign AUC (same length) | LD gap | Compare block | Copy block (depth) | Step left at digits 1-4 | Data |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 2024 | 0.99 (0.99) | 12.7 | 14 of 28 | 21 (75%) | 1.00 / 0.76 / 0.82 / 0.03 | full |
| Qwen2.5-14B | 2024 | 1.00 (0.99) | 16.1 | 16 of 48 | 27 (56%) | not run | DIGb pairs only |
| Qwen3-4B | 2025 | 0.99 (0.99) | 20.3 | 12 of 36 | 22 (61%) | 0.98 / 0.78 / 0.56 / 0.25 | full |
| Qwen3-14B | 2025 | 1.00 (0.99) | 13.9 | 13 of 40 | 24 (60%) | not run | DIGb pairs only |
| gemma-2-9b-it | 2024 | 1.00 (1.00) | 13.5 | 12 of 42 | 28 (67%) | 0.99 / 0.82 / 0.78 / 0.18 | full |
| deepseek-llm-7b-chat | 2023 | 0.94 (0.85) | 6.3 | 6 of 30 | 15 (50%) | not run | no step / clock stage |
| gemma-4-E2B-it | Mar 2026 | 1.00 (0.98) | 19.2 | 5 of 35 | 24 (69%) | 1.00 / 1.00 / 1.00 / 0.71 | full |
| gemma-3-1b-it | Mar 2025 | 0.71 (0.58) | 4.1 | not meaningful | not meaningful | no gap | full |
| Qwen3.5-0.8B | Feb 2026 | 0.49 (0.67) | -0.1 | see below | see below | 0.93 / 0.56 / 0.42 / no gap | full |
| Qwen3.5-2B | Feb 2026 | 0.54 (0.70) | 0.3 | see below | see below | 0.95 / 0.35 / no gap / 0.33 | full |
| gemma-3-4b-it | Mar 2025 | 0.16 (0.26) | -8.6 | behaviour only | behaviour only | not run | probe stage failed |

What this adds:

- **Larger models keep the comparator and the route.** All six larger models separate the sign almost perfectly, the verdict sits on b's last digit and is copied to the answer position at 50-75% of depth, and cutting every template-reads-operands edge removes the whole signal (0.00 left) in each of them.
- **Redundancy grows with size.** Knocking out the best single compare block leaves 0.62 of the gap in Qwen2.5-7B, 0.90 in Qwen2.5-14B, 0.89 in Qwen3-14B and 0.99 in gemma-2-9b. Even cutting b-reads-a in every block leaves 0.5-0.8 on the DIGb pairs in the 14B models and gemma-2-9b, so the comparison is no longer done only on b's digits.
- **Step, not clock, where it could be tested.** Removing the step pattern at the last digit leaves 0.03 (Qwen2.5-7B), 0.25 (Qwen3-4B) and 0.18 (gemma-2-9b); removing clock modes leaves about 1.0 everywhere.
- **Gemma 4 E2B has a strong comparator on the same route** (b4, then the answer position from h15, copy block 24 with heads 24.5 and 19.1), but the step ablation does nothing at digits 1-3 and no more than a random direction at digit 4. Like Qwen2.5-3B, it resists the single-direction test.
- **Qwen3.5 0.8B and 2B do not put the sign into the "-" logit** in general (AUC about 0.5), although Qwen2.5-1.5B and Qwen3-1.7B do. On 4-digit against 4-digit pairs a weak signal exists (gap 2.0-2.5 logits, AUC 0.81-0.85) and it follows the usual path (b4 up to h13, the answer position from h14), with a step code at digits 2-3. In the 2B model no attention knock-out touches it (0.9-1.0 left), which means the transport runs through the gated-delta-rule blocks.
- **Gemma 3 is the odd family.** The 1B model mostly compares lengths. The 4B model has the sign *inverted* in this measure (AUC 0.16: the "-" logit is higher when the answer is positive) and never writes "-" on negative answers, although it gets 84% of positive subtractions right.

Caveats of this round:

- Qwen2.5-14B and Qwen3-14B were stopped for budget after the first pair set (DIGb) of the patching stage and have no step / clock stage. DeepSeek ran out of memory in the step / clock stage on an A40.
- Qwen3.5: 18 of 24 blocks mix tokens with a gated delta rule instead of attention. Those blocks are patched like the others (whole output and per value head), but they have no attention pattern and cannot be masked, so the edge knock-outs only act on the 6 attention blocks. "Heads" there are the 16 value heads of the delta rule.
- gemma-3-4b-it fails in the probe stage (singular within-class covariance); only its behaviour numbers are in `results/gemma3_4b/`.
- Not run: Qwen3-8B, Qwen3.5 4B and 9B, gemma-3-12b-it, gemma-4-E4B-it. Qwen3-8B, Qwen3.5-4B and gemma-2-9b do not fit an A40 (48 GB) in float32; they need an 80-96 GB card.
- Other 2026 releases checked and left out because their tokenizers chunk digits: Granite 4.2, LFM3, Aion 1.0, MiniCPM5, K2-Horizon.

## Against the accelerated scan

The other thread's quick scan (`../quick_scan/`) was run on the same models. Its `versus.py` lines its output up against the `landmarks.json` here and writes `../quick_scan/results/versus.md`. On the seven models that can tell the sign it agrees on the hand-over to the answer and on the compare block (place-matching head) in all seven, names the copy head in six and the collect head in five, and agrees on the collect block in the four models where a single-block knock-out singles one out. In the other three (Qwen2.5-1.5B, Qwen3-0.6B, gemma-2-2b) the collect stage is spread over several blocks, so the single-block test here has no clear minimum.

## Method and caveats

- Prompt: ChatML with no system prompt, reply started with "The answer is " (trailing space). Qwen3 has its empty think block before the reply. Gemma uses its own turn markers. LD uses the "-" token only, as `sign_circuit.py` does.
- Everything is on the untuned base model. The LoRA parts of the original (G3, G6, the weight difference D) were not repeated.
- Patching used 100 pairs per set, where the original used 300. Single heads were patched only in blocks whose whole attention output moves at least 2% of the gap. The compare-stage ablations ran on 600 prompts per digit, with directions fitted on 1,500. TF32 matmul was on (logits move by a few hundredths).
- Layer-0 heads (0.7 and 0.3 in Qwen3, 0.3 and 0.5 in Qwen2.5-1.5B) rank high when a head is patched at all positions. They carry the digits themselves into the stream, so they are not counted as comparator heads.
- Each stage layer here is found by one kind of test. A layer named "compare block" is where cutting b's attention to a hurts most, which is the place-matching head, and not necessarily the first layer where a's digits reach b.
- Models whose tokenizer groups digits (Llama 3, Phi-4-mini, OLMo 2) were not run, because the script assumes one token per digit.
- Each model was run once.

## Files

| File | What it is |
| --- | --- |
| `comparator_scan.py` | The search. `python comparator_scan.py OUT MODEL_KEY [beh probe patch cmp sum]`. Needs a GPU; 7 to 46 minutes per model on an A40 |
| `compare.py` | Reads `results/*/summary.json`, prints `results/comparison.txt`, writes `results/landmarks.json` |
| `results/<key>/` | `beh.json`, `probe.json`, `patch.json`, `cmp.json`, `summary.json`, `log.txt` for each model |
| `results/comparison.txt` | All tables: behaviour, stage blocks, knock-outs, residual route, heads, step and clock |
| `results/landmarks.json` | One record per model: compare, collect and copy blocks, top heads, step and clock shares |

The same result files are in the Hugging Face repo `mild-rgb/qwen2.5-0.5b-arith-lora` under `cross_model/results/`. The runs used five RunPod A40 pods for about an hour each, about $3 in total.
