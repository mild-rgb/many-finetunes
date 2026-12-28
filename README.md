# How a small language model subtracts (and what a LoRA changes)

Interpretability work on Qwen2.5-0.5B-Instruct and about 1,300 short arithmetic LoRAs trained on it. This is research code, not a package.

Model weights, saved activations and raw results are on Hugging Face: [mild-rgb/qwen2.5-0.5b-arith-lora](https://huggingface.co/mild-rgb/qwen2.5-0.5b-arith-lora).

## The base-10 clock

When the model reads `what is 5273-5218`, it compares the two numbers digit by digit at b's digits. After layer 9 (counting from 0) the difference between the two digits is stored partly as a **base-10 clock**.

```
 1. save the model's state at one of b's digits, after layer 9
 2. average it for each of the 100 digit pairs, subtract the average for each b digit, reduce with PCA
 3. fit ONE linear map that takes the state at b - a = n to the state at b - a = n + 1
 4. split the map into its parts (eigendecomposition)
        one part turns about 36-38 degrees per step   ->  a base-10 clock (360 / 36 = 10)
        one part flips at every step                  ->  odd / even
        one part is strongest at a difference of 0    ->  the digits are equal (less cleanly separated)
```

The base was measured, not assumed, for Qwen2.5-0.5B (base model and 6-step update, b's 2nd to 4th digits).

- The clock at b's digits is **not** what decides the minus sign: removing it changes that signal by 0 to 3%. Removing the weaker "smaller or larger" signal cuts it by 54 to 78% (digits 2 to 4).
- A clock **is** needed later, where the answer's digits are written (MLPs 16-22).
- 15 other models (Qwen, Gemma and SmolLM2 families) also show the clock, equal and odd/even patterns. There base 10 was tested for directly, not derived.

### Reproduce it (no GPU needed)

```
pip install numpy huggingface_hub
hf download mild-rgb/qwen2.5-0.5b-arith-lora sign_circuit/cmp.json --local-dir .
python arith_sft/runs/sign_circuit/clock_map_cells.py sign_circuit/cmp.json   # the map on all 100 digit pairs
python arith_sft/runs/sign_circuit/clock_map_rank.py  sign_circuit/cmp.json   # how it depends on the number of PCA directions
```

`cmp.json` holds the averages already reduced to 10 directions per layer. Collecting the states again needs a GPU: stage `cmp` of `arith_sft/sign_circuit.py`.

## Where things are

| What | Where |
| --- | --- |
| Clock, comparison stage, controls | [`arith_sft/runs/sign_circuit/compare_stage.md`](arith_sft/runs/sign_circuit/compare_stage.md) |
| Where the minus sign is decided | [`arith_sft/runs/sign_circuit/`](arith_sft/runs/sign_circuit/), code [`sign_circuit.py`](arith_sft/sign_circuit.py) |
| The equality signal | [`arith_sft/runs/equal_flag/`](arith_sft/runs/equal_flag/), code [`equal_flag.py`](arith_sft/equal_flag.py) |
| Inside the MLPs (products of waves) | [`arith_sft/runs/mlp_trig/`](arith_sft/runs/mlp_trig/), code [`mlp_trig.py`](arith_sft/mlp_trig.py) |
| Digits, borrows, other lengths, addition | [`arith_sft/runs/sub_circuit/`](arith_sft/runs/sub_circuit/), [`arith_sft/runs/gen_circuit/`](arith_sft/runs/gen_circuit/) |
| Other models | [`arith_sft/cross_model/`](arith_sft/cross_model/), [`arith_sft/quick_scan/`](arith_sft/quick_scan/) |
| The LoRA half: one shared update, 3 to 50 steps | [`arith_sft/RESEARCH_STORY.md`](arith_sft/RESEARCH_STORY.md) (written 16 December 2026, before some of the work above) |

"G6" is the average update of 294 LoRAs trained for 6 steps, added to the base model. G3, G12, G25 and G50 are the same for other step counts.

## Related work

Nanda et al. 2023, *Progress measures for grokking via mechanistic interpretability*; Kantamneni & Tegmark 2025, *Language Models Use Trigonometry to Do Addition*.

Much of the code and many of the notes were written with Claude. Some notes link to claude.ai pages that may not be public.

## Licence

MIT, see [LICENSE](LICENSE). The base models have their own licences.
