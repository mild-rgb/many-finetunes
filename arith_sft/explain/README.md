# One sum, followed end to end

`trace.py` follows 2615+4738 through the base model Qwen2.5-0.5B-Instruct, from the tokens to the written digits. It needs only the public model
and a GPU (about 7 minutes on an A40). Output: `../runs/explain/trace.log`. The plain-language walkthrough with toy examples:
https://claude.ai/artifact/338RpGjN5p1fKRR28Pc9JL

New here (the rest repeats `../wires`, `../runs/mlp_trig` and chapters 9 to 12 of `../RESEARCH_STORY.md` on one example):

- **Layer 16 does all the fetching in addition.** One digit of the first number is swapped, only in what one attention layer brings to the position
  that writes the hundreds digit (4+4 digits, about 1,000 sums the model gets right). The written digit follows in .97 (own column) and .94 (next column,
  carry flips) for layer 16, .00 for every other single layer from 8 to 23, and .00 for all layers except 16 together.
- **How the answer position finds its column** (layer 16 attention, larger number first):
  - not by distance: a longer prefill changes nothing;
  - partly by counting: with random digits in place of the ones already written, the right column stays the favourite in most cells, but blurs into
    the column before it (head 16.8, second answer digit: .76 to .48);
  - not by counting alone: after a carried leading 1 the second answer digit still looks at column 1 (.78); in 4-digit answers it looks at column 2.
    What carries this is open.
- **A clean example of the carry fault.** 2661+4738 = 7399 is written as 7400: the tens add to 9 and p(4) for the hundreds is .78. With 2651 it is .15, with 2671 1.00,
  with 2665 (a real carry from the units) .96. So the units digit has some effect at a tie, but not enough.
- **Minus sign.** 2615-4738 is written as 2123. Without the space at the end of the prefill it is -2123. With n22.762 times -3 it is -1123.

The hour (the digit as it forms) is read by a predictor: class means and a shared covariance, fitted on 6,000 other sums per answer digit and layer.
Attention weights and hours in the HOUR and SIGN parts are from single questions. In sums, heads 16.0 and 16.7 read the larger number and 16.8 the smaller.
