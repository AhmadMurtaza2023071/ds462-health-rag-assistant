"""
Phase 1.3 - Encoder-Decoder (T5/BART-style) model: guideline paragraph -> bullet-point summary.

Teacher forcing:
  src     = paragraph tokens + [EOS]
  tgt_in  = [BOS] b1 b2 ... bn          (what the decoder sees)
  tgt_out =  b1   b2 ... bn [EOS]       (what it must predict)
Decoder uses a causal mask on tgt_in and cross-attends to the encoder output with a src padding mask.

Run:  python phase1_transformers/train_seq2seq.py --epochs 15
"""
import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from models import Seq2SeqTransformer            # noqa: E402
from tokenizer import WordTokenizer              # noqa: E402
from train_utils import count_params, fit, get_device, set_seed   # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "phase1", "s2s_pairs.jsonl")
OUT = os.path.join(ROOT, "outputs", "phase1", "seq2seq")


def rouge_l(pred, ref):
    """ROUGE-L F1 from scratch via longest common subsequence (word level)."""
    a, b = pred.split(), ref.split()
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[-1][-1]
    p, r = lcs / len(a), lcs / len(b)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    set_seed(42)
    dev = get_device()
    os.makedirs(OUT, exist_ok=True)

    pairs = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    random.Random(0).shuffle(pairs)
    n = len(pairs)
    train, val, test = pairs[: int(0.85 * n)], pairs[int(0.85 * n): int(0.95 * n)], pairs[int(0.95 * n):]
    tok = WordTokenizer.build([p["src"] + " " + p["tgt"] for p in train], max_vocab=12000, min_freq=2)
    tok.save(os.path.join(OUT, "tokenizer.json"))
    print(f"vocab={len(tok)} train={len(train)} val={len(val)} test={len(test)} device={dev}")

    def collate(rows):
        src = tok.pad([tok.encode(r["src"], max_len=args.max_len, add_eos=True) for r in rows])
        tgt = tok.pad([tok.encode(r["tgt"], max_len=96, add_bos=True, add_eos=True) for r in rows])
        tgt = torch.tensor(tgt, device=dev)
        return torch.tensor(src, device=dev), tgt[:, :-1], tgt[:, 1:]

    def loss_fn(model, batch):
        src, tgt_in, tgt_out = batch
        logits = model(src, tgt_in)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                               ignore_index=tok.pad_id, label_smoothing=0.1)

    model = Seq2SeqTransformer(len(tok), tok.pad_id, d_model=args.d_model, n_layers=args.layers,
                               n_heads=args.heads, d_ff=4 * args.d_model, max_len=args.max_len).to(dev)
    print("trainable params:", count_params(model))
    fit(model, train, val, collate, loss_fn, OUT, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    def summarize(text):
        src = torch.tensor([tok.encode(text, max_len=args.max_len, add_eos=True)], device=dev)
        out = model.greedy_decode(src, tok.bos_id, tok.eos_id, max_new_tokens=90)[0].tolist()
        return tok.decode(out)

    # ---- test ROUGE-L + sanity checks ----
    scores = [rouge_l(summarize(p["src"]), tok.decode(tok.encode(p["tgt"]))) for p in test]
    rl = sum(scores) / max(1, len(scores))
    json.dump({"test_rougeL_f1": rl, "n_test": len(test)}, open(os.path.join(OUT, "test_metrics.json"), "w"), indent=1)
    print(f"TEST ROUGE-L F1 = {rl:.3f}")

    lines = []
    for p in test[:5]:
        lines.append(f"INPUT : {p['src'][:400]}\nTARGET: {p['tgt']}\nOUTPUT: {summarize(p['src']).replace(' •', chr(10) + '        •')}\n")
    open(os.path.join(OUT, "sanity_checks.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
