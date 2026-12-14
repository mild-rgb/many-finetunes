# Arithmetic SFT dataset for Qwen2.5-0.5B-Instruct

The goal is to make the model answer arithmetic questions directly, with no working shown.

## Files

| File | Rows | What it is |
|---|---|---|
| `train.jsonl` | 100,000 | Mixed difficulty and mixed phrasing |
| `val.jsonl` | 2,000 | Same distribution as train, for checking progress during training |
| `test.jsonl` | 1,600 | The exact 1,600 questions from the baseline "hard" eval (16 levels × 100) |
| `test_ood.jsonl` | 400 | Harder than anything in train: 6d+6d, 6d−6d, 4d×3d, 5-digit quotient ÷ 2d |
| `make_dataset.py` | | Rebuilds every split deterministically (seed 42, stdlib only) |
| `config.yaml` | | Suggested hyperparameters |
| `baseline_*_results.json` | | Untuned model scores, for before/after comparison |

Each line looks like this:

```json
{"messages": [{"role": "user", "content": "what is 27+82"},
              {"role": "assistant", "content": "The answer is 109."}],
 "a": 27, "op": "+", "b": 82, "ans": 109, "level": "2d+2d"}
```

## Design choices

- **Same answer format as the baseline eval.** The answer is always `The answer is N.`, so the baseline prefill eval works unchanged.
- **Before/after comparison is exact.** The test split is the baseline question set itself. The untuned model scored 50.1% (801/1600) on it in the chat format without a system prompt, which is the format used for training. With Qwen's default system prompt it scored 45%. Results are in `baseline_nosys_results.json`.
- **No system prompt.** Prompts are built by hand as `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n…`, because `apply_chat_template` inserts Qwen's default system prompt. This makes examples about 29 tokens long instead of 50, and training about 30% faster.
- **No overlap between splits.** No `(a, op, b)` question appears in more than one split.
- **Even difficulty.** For each operation, the digit lengths of the two numbers are picked uniformly, so long problems get as much data as short ones. The ranges are:
  - `+` and `−`: 1–5 digits each
  - `×`: 1–3 digits each
  - `÷`: quotient of 1–4 digits, divisor of 1–2 digits, always dividing evenly
- **About half of subtractions have negative answers.** Negative answers were the untuned model's biggest weak spot.
- **Varied phrasing in train and val.** 60% of questions use the baseline wording `what is a+b`, and 40% use variants such as `What is a + b?`, `Compute a * b`, `a/b=?`. The test splits use only the baseline wording.
- **Operation mix in train:** + 30%, − 30%, × 21%, ÷ 20%. Multiplication and division have fewer unique short problems, so removing duplicates leaves them with a smaller share.
- **Length:** examples are about 29 tokens long (37 at most) without the system prompt. Train is about 2.9M tokens in total.

## Hyperparameters (see `config.yaml`)

These settings are tuned for speed on a single T4. Each option was timed with `bench_speed.py`.

- **Method:** LoRA with r=16, alpha=32, dropout 0, on all linear layers. The frozen base model is fp16.
- **Optimizer:** AdamW, learning rate 2e-4, cosine schedule, 3% warmup, weight decay 0.01, gradient clipping at 1.0.
- **Batch:** batch size 128, 1 epoch, about 780 steps.
- **Speed tricks:**
  - tokenize once and keep the data on the GPU
  - pad every example to a fixed 40 tokens, so `torch.compile` compiles only once
  - score the vocabulary only at the answer positions
- **Speed:** about 10 minutes per epoch, measured.

A full fine-tune with fused AdamW at batch 64 takes about 15 minutes per epoch. `config.yaml` lists the timing for every option tested.
