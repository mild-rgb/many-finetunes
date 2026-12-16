# Haiku and Sonnet on the Qwen arithmetic eval (2026-12-16)

Same questions and scoring as the Qwen2.5-0.5B eval, answered by Claude Haiku and Claude Sonnet
run as Claude Code subagents (Agent tool, model "haiku" / "sonnet"; the exact versions behind
those aliases were not checked).

## Results

val.jsonl, the 2,000 questions of the Qwen eval:

                               n   Qwen base  Qwen + G50      Haiku     Sonnet
    overall                  2000     54.8%      83.2%       99.7%     100.0%
    addition                  512     69.3%      93.4%       99.8%     100.0%
    subtraction, answer >= 0  251     67.3%      94.4%      100.0%     100.0%
    subtraction, answer < 0   253      5.5%      90.5%       99.2%     100.0%
    multiplication            468     58.8%      70.5%       99.8%     100.0%
    division                  516     55.0%      75.4%       99.6%     100.0%

Haiku missed 6 of 2,000 (wrong_haiku.json), each off in one or two digits. Sonnet missed none.
Qwen numbers: runs/sign_circuit/summary.txt (base, and G50 = the mean 50-step update applied full rank).

test_ood.jsonl, the 400 harder questions (added because val is at the ceiling for both):

                               n   Qwen base      Haiku     Sonnet
    overall                   400      9.2%       87.5%     100.0%
    6 digit + 6 digit         100     23.0%      100.0%     100.0%
    6 digit - 6 digit         100     13.0%      100.0%     100.0%
    4 digit * 3 digit         100      0.0%       50.0%     100.0%  (see caveat 3)
    5 digit quotient / 2 dig  100      1.0%      100.0%     100.0%

Qwen base on this set is from ../size_eval/ (same protocol as val), which also has Qwen2.5 1.5B, 3B and 7B.
Haiku's 50 wrong products are close misses (median relative error 0.02%): right size, a middle digit off.

## How it was run

    val.jsonl --make_batches.py--> batches/batch_00..19.txt   (100 questions each, no answers)
                                        |
                 one subagent per batch per model: Read the batch, Write the answers
                                        |
                               answers/<model>/batch_NN.txt   ("A<n>: The answer is <int>.")
                                        |
                                    score.py   (first integer after "The answer is", commas removed)

The prompt each subagent got is in prompt.txt (only the two paths change). The harness reported
exactly 2 tool calls (one Read, one Write) for every val batch, so no code or calculator was used.

## Caveats: this is not the Qwen protocol exactly

1. Qwen answers each question in its own context, in one forward pass, after the prefill
   "The answer is ". The subagents answer 100 questions per context, under Claude Code's system
   prompt, and may reason privately before writing. That cannot be switched off or inspected here.
   Val batches took about 12 s for 100 answers, which leaves little room for working.
2. Each batch was run once; there is no repeat to measure run to run spread.
3. Sonnet, 4 digit * 3 digit batch: the first subagent wrote 20 lines (18 well formed, all 18 right)
   and stopped (failed_attempts/). The rerun made 4 Writes, three partial then one full, and took
   45 s, so its 100/100 came with revisions, unlike every other batch. Treat it as an upper bound.

## Rerun

    python make_batches.py val && python make_batches.py ood
    (launch the subagents with prompt.txt)
    python score.py val haiku sonnet; python score.py ood haiku sonnet
