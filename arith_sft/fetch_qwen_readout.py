"""Save what classify_quadratic.py --emb needs to read residual-stream directions as tokens.

Writes an npz with: emb (vocab x 896, the tied embedding / unembedding matrix, fp16), normw (weight of the final norm)
and toks (the token strings). Needs huggingface_hub, safetensors, transformers and torch (the weights are bf16).

Usage: python fetch_qwen_readout.py OUT.npz
"""
import sys
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

MID = "Qwen/Qwen2.5-0.5B-Instruct"
w = load_file(hf_hub_download(MID, "model.safetensors"))
emb, normw = w["model.embed_tokens.weight"].float().numpy(), w["model.norm.weight"].float().numpy()
tok = AutoTokenizer.from_pretrained(MID)
toks = np.array([tok.decode([i]) for i in range(emb.shape[0])])
np.savez(sys.argv[1], emb=emb.astype(np.float16), normw=normw.astype(np.float32), toks=toks)
print("saved", sys.argv[1], emb.shape, normw.shape, len(toks))
