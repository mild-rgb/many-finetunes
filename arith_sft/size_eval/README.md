# Base accuracy against model size: Qwen2.5 0.5B, 1.5B, 3B, 7B, then Haiku and Sonnet (2026-12-16)

Same questions, prompt and scoring as the 0.5B eval (no system prompt, prefill "The answer is ",
fp32, plain greedy, 10 new tokens, first integer = answer). All Instruct models, no fine-tuning.
0.5B reproduces the earlier number exactly (1097/2000 = 54.9%). Haiku and Sonnet come from
../claude_subagents/ and were NOT run under this protocol (see the caveats there).

## val.jsonl, 2,000 questions (accuracy %)

                                 n    0.5B    1.5B      3B      7B    Haiku   Sonnet
    overall                   2000    54.9    63.2    65.8    76.0     99.7    100.0
    overall without answer<0  1747    62.0    72.4    74.9    86.8     99.8    100.0
    addition                   512    69.3    77.7    82.4    91.0     99.8    100.0
    subtraction, answer >= 0   251    67.3    72.9    72.9    94.4    100.0    100.0
    subtraction, answer < 0    253     5.5     0.0     2.4     2.0     99.2    100.0
    multiplication             468    58.8    69.4    69.0    79.7     99.8    100.0
    division                   516    55.0    69.6    73.8    85.3     99.6    100.0

    overall accuracy on val
    100 |                                        H    S
     90 |
     80 |                              *
     70 |                    *
     60 |          *    
     50 |     *
        +-----+----+---------+---------+---------+----+---
            0.5B  1.5B      3B        7B       Haiku Sonnet   (Claude sizes unknown)

## test_ood.jsonl, 400 harder questions (accuracy %)

                                 n    0.5B    1.5B      3B      7B    Haiku   Sonnet
    overall                    400     9.2    29.8    32.5    42.0     87.5    100.0
    6 digit + 6 digit          100    23.0    76.0    79.0    89.0    100.0    100.0
    6 digit - 6 digit, >= 0     48    27.1    54.2    64.6    87.5    100.0    100.0
    6 digit - 6 digit, < 0      52     0.0     5.8     3.8     0.0    100.0    100.0
    4 digit * 3 digit          100     0.0     1.0     4.0     7.0     50.0    100.0 (with revisions)
    5 digit quotient / 2 digit 100     1.0    13.0    14.0    30.0    100.0    100.0

(0.5B on this set was 11.0% in the old baseline noted in config.yaml; 9.2% is this protocol.)

## Negative answers fail at every Qwen size, and it is the prompt, not the arithmetic

Subtraction with a negative answer stays at 0 to 6% from 0.5B to 7B. On val, the bigger models mostly
do not even try: after the prefill they write the question again ("816 - 43586"), and the scorer
takes the first integer.

    share of negative-answer replies that restate the question:  0.5B 5%   1.5B 56%   3B 35%   7B 75%
    same share on all other questions:                           0.2%      1.1%       7.0%     1.0%

The prefill ends in a space token, after which the usual " -" token cannot come (the note in
config.yaml under target_tokenization). So base Qwen is being asked for a token sequence it almost
never produces. The 3 to 6 step LoRA result (a push toward "-" at the answer position) fixes exactly this.
"overall without answer<0" is therefore the fairer size curve: 62.0, 72.4, 74.9, 86.8.

## Files

size_eval.py (run on a RunPod L40S, 3.8 minutes for all four sizes), results_<size>.json (every raw
reply), summarize.py, summary.txt.
