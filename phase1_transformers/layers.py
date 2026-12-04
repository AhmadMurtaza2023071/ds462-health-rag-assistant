"""
Core Transformer building blocks, written from scratch (no nn.Transformer / nn.MultiheadAttention).

References (cited as allowed by the handout):
  - Vaswani et al., "Attention Is All You Need", 2017.
  - Harvard NLP, "The Annotated Transformer".
  - A. Karpathy, minGPT.

Shape legend used in comments:
  B = batch size, T = sequence length (Tq = query length, Tk = key length),
  D = d_model, H = number of heads, Dh = D // H (per-head dim), V = vocab size.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------------------
def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """True where a key position is a REAL token, False where it is padding.

    ids: (B, Tk)  ->  mask: (B, 1, 1, Tk)
    The two singleton dims broadcast over heads (H) and query positions (Tq).
    """
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(T: int, device=None) -> torch.Tensor:
    """Lower-triangular look-ahead mask: position i may attend to positions <= i only.

    returns: (1, 1, T, T) boolean, True = allowed.
    Example T=4:
        [[1,0,0,0],
         [1,1,0,0],
         [1,1,1,0],
         [1,1,1,1]]
    """
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device)).view(1, 1, T, T)


# --------------------------------------------------------------------------------------
# Embeddings + positional encoding
# --------------------------------------------------------------------------------------
class TokenEmbedding(nn.Module):
    """Lookup table: token id -> D-dim vector, scaled by sqrt(D) (as in the original paper).

    Initialisation matters: PyTorch's default N(0, 1) makes emb * sqrt(D) ~14x larger than the positional
    encoding (which lies in [-1, 1]), drowning word-order information. With weight tying it also makes the
    initial logits huge (first-step loss ~180 instead of ln(V) ~ 9.4). So we use N(0, 1/D):
    emb * sqrt(D) then has unit variance, the same scale as the positional encoding, and tied logits start small.
    """

    def __init__(self, vocab_size: int, d_model: int, pad_id: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()        # [PAD] stays a zero vector
        self.scale = math.sqrt(d_model)

    def forward(self, ids):            # ids: (B, T)
        return self.emb(ids) * self.scale  # (B, T, D)


class SinusoidalPositionalEncoding(nn.Module):
    """PE(pos, 2i)   = sin(pos / 10000^(2i/D))
       PE(pos, 2i+1) = cos(pos / 10000^(2i/D))
    Fixed (not learned); added to token embeddings so the model knows word order.
    """

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)                                   # (L, D)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)          # (L, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # (D/2,)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))                          # (1, L, D), saved but not trained

    def forward(self, x):              # x: (B, T, D)
        return self.dropout(x + self.pe[:, : x.size(1)])


# --------------------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Module = None):
    """Attention(Q,K,V) = softmax(Q K^T / sqrt(Dh)) V

    q: (B, H, Tq, Dh)   k, v: (B, H, Tk, Dh)
    mask: broadcastable to (B, H, Tq, Tk), True = keep, False = block.
    returns out: (B, H, Tq, Dh), weights: (B, H, Tq, Tk)
    """
    dh = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dh)        # (B, H, Tq, Tk)
    if mask is not None:
        # Blocked positions get -inf so softmax gives them probability 0.
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    # A fully padded query row would be all -inf -> NaN; replace with 0.
    weights = torch.nan_to_num(weights, nan=0.0)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights                              # (B, H, Tq, Dh)


class MultiHeadAttention(nn.Module):
    """Projects inputs to Q, K, V, splits into H heads, attends in parallel, then merges.

    Used three ways:
      - encoder self-attention   (query = key = value = x, padding mask)
      - decoder masked self-attn (query = key = value = y, causal & padding mask)
      - cross-attention          (query = decoder y, key = value = encoder memory)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h = n_heads
        self.dh = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.last_weights = None  # kept for visualising attention maps

    def _split(self, x):
        # (B, T, D) -> (B, T, H, Dh) -> (B, H, T, Dh)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dh).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self._split(self.w_q(query))   # (B, H, Tq, Dh)
        k = self._split(self.w_k(key))     # (B, H, Tk, Dh)
        v = self._split(self.w_v(value))   # (B, H, Tk, Dh)
        out, w = scaled_dot_product_attention(q, k, v, mask, self.attn_drop)
        self.last_weights = w.detach()
        B, _, Tq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.h * self.dh)  # (B, Tq, D)
        return self.w_o(out)


# --------------------------------------------------------------------------------------
# Feed-forward + residual blocks
# --------------------------------------------------------------------------------------
class FeedForward(nn.Module):
    """Position-wise FFN: Linear(D -> 4D) -> GELU -> Linear(4D -> D), applied to each token independently."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x):              # (B, T, D) -> (B, T, D)
        return self.net(x)


class EncoderLayer(nn.Module):
    """x -> x + SelfAttn(LN(x)) -> x + FFN(LN(x))     (pre-LayerNorm residual design, as in GPT-2)"""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, h, mask))   # residual connection 1
        x = x + self.drop(self.ffn(self.ln2(x)))      # residual connection 2
        return x


class DecoderOnlyLayer(EncoderLayer):
    """Identical wiring to EncoderLayer; the difference is the CAUSAL mask passed in by the model."""


class DecoderLayer(nn.Module):
    """Encoder-decoder decoder layer:
         y -> y + MaskedSelfAttn(LN(y))            (causal: cannot see future target tokens)
           -> y + CrossAttn(LN(y), memory)         (queries from decoder, keys/values from encoder)
           -> y + FFN(LN(y))
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, h, tgt_mask))
        y = y + self.drop(self.cross_attn(self.ln2(y), memory, memory, src_mask))
        y = y + self.drop(self.ffn(self.ln3(y)))
        return y
