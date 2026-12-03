"""
Phase 1.2 - Decoder-only (GPT-style) causal language model on clinical snippets, trained from scratch.

Training objective: given tokens x_0..x_{t}, predict x_{t+1}.
  input  = [BOS] w1 w2 ... wn
  target =  w1   w2 ... wn [EOS]          (input shifted left by one)
Padding positions in the target are ignored in the loss (ignore_index = pad_id).

Run:  python phase1_transformers/train_decoder.py --epochs 6
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from models import DecoderLM                    # noqa: E402
from tokenizer import WordTokenizer             # noqa: E402
from train_utils import count_params, fit, get_device, set_seed   # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "phase1")
OUT = os.path.join(ROOT, "outputs", "phase1", "decoder")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    set_seed(42)
    dev = get_device()
    os.makedirs(OUT, exist_ok=True)

    train = [l for l in open(os.path.join(DATA, "lm_train.txt"), encoding="utf-8").read().splitlines() if l.strip()]
    val = [l for l in open(os.path.join(DATA, "lm_val.txt"), encoding="utf-8").read().splitlines() if l.strip()]
    tok = WordTokenizer.build(train, max_vocab=12000, min_freq=3)
    tok.save(os.path.join(OUT, "tokenizer.json"))
    print(f"vocab={len(tok)} train={len(train)} val={len(val)} device={dev}")

    def collate(lines):
        seqs = [tok.encode(l, max_len=args.max_len + 1, add_bos=True, add_eos=True) for l in lines]
        ids = torch.tensor(tok.pad(seqs), device=dev)
        return ids[:, :-1], ids[:, 1:]          # (input, target) shifted by one position

    def loss_fn(model, batch):
        x, y = batch
        logits = model(x)                                        # (B, T, V)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=tok.pad_id)

    model = DecoderLM(len(tok), tok.pad_id, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                      d_ff=4 * args.d_model, max_len=args.max_len).to(dev)
    print("trainable params:", count_params(model))
    hist = fit(model, train, val, collate, loss_fn, OUT, epochs=args.epochs, batch_size=args.batch_size,
               lr=args.lr, extra_val_metric=None)
    best_val = min(hist["val_loss"])
    json.dump({"best_val_loss": best_val, "val_perplexity": math.exp(best_val)},
              open(os.path.join(OUT, "test_metrics.json"), "w"), indent=1)
    print(f"best val perplexity = {math.exp(best_val):.1f}")

    # ---- sanity checks: prompt completion + proof that the causal mask works ----
    prompts = ["patients with type 2 diabetes", "the risk of stroke", "treatment with antibiotics",
               "children with asthma", "blood pressure was"]
    lines = []
    for p in prompts:
        ids = torch.tensor([[tok.bos_id] + tok.encode(p)], device=dev)
        out = model.generate(ids, max_new_tokens=30, eos_id=tok.eos_id)[0].tolist()
        lines.append(f"PROMPT: {p}\nOUTPUT: {tok.decode(out)}\n")

    # Causal-mask check: changing a FUTURE token must not change logits at earlier positions.
    model.eval()
    with torch.no_grad():
        a = torch.tensor([[tok.bos_id] + tok.encode("the patient was admitted to hospital")], device=dev)
        b = a.clone(); b[0, -1] = tok.unk_id
        diff = (model(a)[0, :-1] - model(b)[0, :-1]).abs().max().item()
    lines.append(f"CAUSAL MASK CHECK: max change in earlier-position logits after editing last token = {diff:.2e} (should be ~0)")
    open(os.path.join(OUT, "sanity_checks.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
