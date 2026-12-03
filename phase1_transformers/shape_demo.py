"""
Viva helper: prints every tensor shape through one attention layer and shows the masks.
Runs on CPU in a second.   python phase1_transformers/shape_demo.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from layers import MultiHeadAttention, make_causal_mask, make_padding_mask, scaled_dot_product_attention  # noqa: E402

torch.manual_seed(0)
B, T, D, H, PAD = 2, 5, 16, 4, 0
ids = torch.tensor([[5, 8, 3, 9, 2],
                    [7, 4, 6, PAD, PAD]])             # 2nd sequence has 2 padding tokens
x = torch.randn(B, T, D)
print(f"ids {tuple(ids.shape)}  x {tuple(x.shape)}  (B={B}, T={T}, D={D}, H={H}, Dh={D // H})")

pad = make_padding_mask(ids, PAD)
causal = make_causal_mask(T)
print("\npadding mask", tuple(pad.shape), "\n", pad[1, 0, 0].int().tolist())
print("causal mask", tuple(causal.shape), "\n", causal[0, 0].int())
combo = causal & pad
print("causal & padding for sequence 2", tuple(combo.shape), "\n", combo[1, 0].int())

mha = MultiHeadAttention(D, H, dropout=0.0)
q = mha._split(mha.w_q(x)); k = mha._split(mha.w_k(x)); v = mha._split(mha.w_v(x))
print(f"\nQ/K/V after split: {tuple(q.shape)}  = (B, H, T, Dh)")
scores = q @ k.transpose(-2, -1)
print(f"scores Q·K^T: {tuple(scores.shape)} = (B, H, Tq, Tk)")
out, w = scaled_dot_product_attention(q, k, v, combo)
print(f"attention weights {tuple(w.shape)}, output {tuple(out.shape)}")
print("\nweights, seq 2, head 0 (rows sum to 1, zeros above diagonal and on padding columns):")
print(w[1, 0].round(decimals=2))
print("final MHA output:", tuple(mha(x, x, x, combo).shape), "= (B, T, D)")
