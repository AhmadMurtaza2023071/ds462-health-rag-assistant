"""
The three minimal Transformer variants required by Phase 1, assembled from layers.py.

  1. EncoderClassifier  (BERT-style)    -> medical abstract topic / triage classification
  2. DecoderLM          (GPT-style)     -> next-token language model on clinical snippets
  3. Seq2SeqTransformer (T5/BART-style) -> guideline paragraph -> bullet-point summary

Compute limits from the handout: d_model 128-256, layers 2-4, heads 2-4, max_seq_len 128-256.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import (
    DecoderLayer,
    DecoderOnlyLayer,
    EncoderLayer,
    SinusoidalPositionalEncoding,
    TokenEmbedding,
    make_causal_mask,
    make_padding_mask,
)


def _check_limits(d_model, n_layers, n_heads, max_len):
    assert 128 <= d_model <= 256, "handout: d_model must be 128-256"
    assert 2 <= n_layers <= 4, "handout: layers must be 2-4"
    assert 2 <= n_heads <= 4, "handout: heads must be 2-4"
    assert 128 <= max_len <= 256, "handout: max_seq_len must be 128-256"


# ======================================================================================
# 1. Encoder-only (BERT-style) classifier
# ======================================================================================
class EncoderClassifier(nn.Module):
    """[CLS] w1 w2 ... -> encoder stack -> hidden state of [CLS] -> linear -> class logits."""

    def __init__(self, vocab_size, n_classes, pad_id, d_model=128, n_layers=2, n_heads=4,
                 d_ff=512, max_len=256, dropout=0.1):
        super().__init__()
        _check_limits(d_model, n_layers, n_heads, max_len)
        self.pad_id = pad_id
        self.tok = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids):                         # ids: (B, T), ids[:, 0] is [CLS]
        mask = make_padding_mask(ids, self.pad_id)  # (B, 1, 1, T): no attention TO padding
        x = self.pos(self.tok(ids))                 # (B, T, D)
        for layer in self.layers:
            x = layer(x, mask)
        cls = self.ln_f(x[:, 0])                    # (B, D) representation of the whole sequence
        return self.head(cls)                       # (B, n_classes)


# ======================================================================================
# 2. Decoder-only (GPT-style) causal language model
# ======================================================================================
class DecoderLM(nn.Module):
    """Predicts token t+1 from tokens <= t. The causal mask stops each position seeing the future."""

    def __init__(self, vocab_size, pad_id, d_model=192, n_layers=3, n_heads=4,
                 d_ff=768, max_len=128, dropout=0.1):
        super().__init__()
        _check_limits(d_model, n_layers, n_heads, max_len)
        self.pad_id, self.max_len = pad_id, max_len
        self.tok = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([DecoderOnlyLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok.emb.weight   # weight tying (embedding matrix = output projection)

    def forward(self, ids):                         # ids: (B, T)
        T = ids.size(1)
        # causal (1,1,T,T) AND padding (B,1,1,T)  ->  (B, 1, T, T)
        mask = make_causal_mask(T, ids.device) & make_padding_mask(ids, self.pad_id)
        x = self.pos(self.tok(ids))
        for layer in self.layers:
            x = layer(x, mask)
        return self.lm_head(self.ln_f(x))           # (B, T, V): logits for the NEXT token at each position

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=40, temperature=0.8, top_k=20, eos_id=None):
        """Autoregressive sampling: append one sampled token at a time."""
        self.eval()
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.max_len:]                  # crop to context window
            logits = self(ctx)[:, -1, :] / temperature    # (B, V) logits at last position
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)  # (B, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return ids


# ======================================================================================
# 3. Encoder-Decoder (T5/BART-style) seq2seq
# ======================================================================================
class Seq2SeqTransformer(nn.Module):
    """Encoder reads the guideline paragraph; decoder writes the bullet summary token by token,
    attending to the encoder output (memory) via cross-attention."""

    def __init__(self, vocab_size, pad_id, d_model=192, n_layers=3, n_heads=4,
                 d_ff=768, max_len=256, dropout=0.1):
        super().__init__()
        _check_limits(d_model, n_layers, n_heads, max_len)
        self.pad_id, self.max_len = pad_id, max_len
        self.tok = TokenEmbedding(vocab_size, d_model, pad_id)   # shared source/target vocabulary
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_enc = nn.LayerNorm(d_model)
        self.ln_dec = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok.emb.weight

    def encode(self, src):                                   # src: (B, S)
        src_mask = make_padding_mask(src, self.pad_id)       # (B, 1, 1, S)
        x = self.pos(self.tok(src))
        for layer in self.enc_layers:
            x = layer(x, src_mask)
        return self.ln_enc(x), src_mask                      # memory: (B, S, D)

    def decode(self, tgt_in, memory, src_mask):              # tgt_in: (B, T)
        T = tgt_in.size(1)
        tgt_mask = make_causal_mask(T, tgt_in.device) & make_padding_mask(tgt_in, self.pad_id)  # (B,1,T,T)
        y = self.pos(self.tok(tgt_in))
        for layer in self.dec_layers:
            y = layer(y, memory, tgt_mask, src_mask)
        return self.lm_head(self.ln_dec(y))                  # (B, T, V)

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_new_tokens=80, no_repeat_ngram=0, repetition_penalty=1.0,
                      keep_ids=()):
        """Greedy decoding, optionally with two standard anti-repetition constraints (decoding only, no retraining):
        - no_repeat_ngram=n : never produce an n-gram that already appears in the output ("acute acute acute")
        - repetition_penalty=p > 1 : shrink the logits of tokens already generated (CTRL, Keskar et al. 2019)
        keep_ids: tokens exempt from the penalty (e.g. the bullet symbol and '.', which SHOULD repeat).
        """
        self.eval()
        memory, src_mask = self.encode(src)
        out = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_new_tokens):
            logits = self.decode(out, memory, src_mask)[:, -1, :].clone()
            for b in range(out.size(0)):
                seq = out[b].tolist()
                if repetition_penalty != 1.0:
                    prev = torch.tensor([t for t in set(seq) if t not in keep_ids], dtype=torch.long, device=src.device)
                    if len(prev):
                        v = logits[b, prev]
                        logits[b, prev] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
                n = no_repeat_ngram
                if n and len(seq) >= n:
                    prefix = tuple(seq[-(n - 1):])
                    banned = [seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix]
                    if banned:
                        logits[b, banned] = float("-inf")
            nxt = logits.argmax(-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
            if (nxt == eos_id).all():
                break
        return out
