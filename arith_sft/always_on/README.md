# Are the arithmetic LoRAs "always on"?

Scripts and text outputs for the question: do the 190 LoRAs in `many190/` fire on every token, and do their A matrices
point at the attention sink or at chat-format tokens? Paths inside the scripts are the ones used in the cloud session
(`/home/user/data/...`, `/root/...` on the GPU pod); change them before re-running.

Order:
1. `prep.py`        restack the adapters per module and regenerate every A's init from its seed (cos(A, A0) = 0.998).
2. `capture.py`     run the base model over the probe text in `texts.py`; save every adapted layer's input and a class per token.
3. `sink.py`        check position 0 is an attention sink.
4. `analyze.py`     per token: gain of A, A0 and dA; LoRA output relative to the layer output; the shared update M.
   `report1.py`, `report2.py`, `bias.py` print the tables in `out_*.txt`.
5. `kl.py`, `kl_mask.py`, `report3.py`   change in next-token predictions, by text type and by where the LoRA is on.
6. `gpu_causal.py`, `gpu_bias_tail.py`   accuracy with the LoRA on at chosen positions only (GPU). Results: `out_gpu_position_masking.txt`.
