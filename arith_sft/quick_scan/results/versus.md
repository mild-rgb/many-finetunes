### Stages: replication of the original process (R) against the quick scan (Q)

| model | blocks | R: sign AUC | compare R: block whose Y-reads-X knock-out hurts most (gap left) | Q: block where X's digits first reach Y | Q: place-matching heads by attention (top 3) | R's compare block = Q's (top place head's block, or first-reach block within 1) | collect R: block whose last-digit-reads-Y knock-out hurts most (gap left) | collect Q: blocks with the verdict on Y's last digit | agree (within 1) | copy R: block whose answer-reads-operands knock-out hurts most (gap left), and attention block | Q: verdict leaves Y's last digit at block | R: verdict at the answer from block | Q: verdict at the answer by block | agree (within 1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 24 | 0.92 | 9 (0.18) | 9 | 9.11, 9.13, 16.2 | yes | 12 (0.39) | 12 to 13 | yes | 14 (-0.03), attn 14 | 14 | 14 | 14 | yes |
| Qwen2.5-3B | 36 | 0.97 | 19 (0.56) | 5 | 19.0, 20.2, 15.14 | yes | 20 (0.90) | 20 to 23 | yes | 27 (0.73), attn 34 | 24 | 25 | 29 | no |
| Qwen3-1.7B | 28 | 0.98 | 12 (0.65) | 3 | 12.1, 16.10, 6.11 | yes | 13 (0.85) | 13 to 14 | yes | 12 (0.89), attn 17 | 15 | 17 | 17 | yes |
| SmolLM2-135M | 30 | 0.58 | 6 (0.82) |  | 17.5, 20.8, 8.1 | no | 11 (0.89) | 5 to 7 | no | 21 (0.30), attn 21 | 8 | 14 | 14 | yes |
| SmolLM2-360M | 32 | 0.59 | 7 (0.83) |  | 18.11, 14.8, 24.2 | no | 13 (0.92) | 16 to 18 | no | 21 (0.28), attn 20 | 19 | 13 | 21 | no |
| SmolLM2-1.7B | 24 | 0.97 | 10 (0.85) | 8 | 14.9, 10.1, 8.6 | top 3 | 13 (0.81) | 13 to 14 | yes | 17 (0.58), attn 17 | 15 | 15 | 16 | yes |

### Heads: R's top heads by patching against the heads Q names from weights x attention, with no patching (bold = also in R's lists)

| model | R: top heads, all positions | R: top heads at the answer | Q: collect head | its rank in R (all positions) | Q: bus head | its rank in R | R's top 4 named by Q's quick score | R's top 4 named by Q at all |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 8.7, 9.11, 14.13, 12.8, 10.2, 19.10, 19.11, 16.11 | 14.13, 19.10, 19.11, 16.11 | **12.8** | 4 | **14.13** | 1 | 3/4 | 3/4 |
| Qwen2.5-3B | 19.0, 24.5, 20.12, 34.7, 35.12, 27.6, 35.15, 28.11 | 34.7, 35.12, 27.6, 35.15 | **20.12** | 3 | **24.5** | 2 | 3/4 | 4/4 |
| Qwen3-1.7B | 0.7, 13.11, 12.1, 27.5, 17.11, 0.3, 15.9, 24.9 | 27.5, 24.9, 17.11, 17.0 | **13.11** | 2 | **17.0** | 4 | 2/4 | 3/4 |
| SmolLM2-135M | 21.2, 23.0, 17.7, 11.6, 13.4, 29.1, 23.7, 11.4 | 21.2, 23.0, 17.7, 29.1 | 11.8 |  | 21.8 |  | 0/4 | 2/4 |
| SmolLM2-360M | 24.0, 5.7, 17.8, 21.10, 6.6, 8.4, 7.1, 20.3 | 24.0, 17.8, 21.10, 25.12 | 13.13 |  | **20.3** | 8 | 0/4 | 0/4 |
| SmolLM2-1.7B | 13.1, 15.12, 16.9, 21.29, 19.11, 8.6, 17.15, 22.7 | 15.12, 21.29, 17.15, 16.9 | **13.1** | 1 | 14.7 |  | 2/4 | 3/4 |

Stages that agree within one block, over 6 models: compare 3, collect 4, arrival at the answer 4.
Q's top collect head is in R's top-8 list in 4 of 6 models; Q's top bus head is in R's lists in 4 of 6.
