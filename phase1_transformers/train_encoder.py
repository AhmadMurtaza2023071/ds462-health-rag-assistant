"""
Phase 1.1 - Encoder-only (BERT-style) medical topic / triage classifier, trained from scratch.

Run:  python phase1_transformers/train_encoder.py --epochs 8
Outputs: outputs/phase1/encoder/{best.pt, tokenizer.json, history.json, loss_curve.png, sanity_checks.txt}
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from models import EncoderClassifier          # noqa: E402
from tokenizer import WordTokenizer           # noqa: E402
from train_utils import count_params, fit, get_device, set_seed   # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "phase1")
OUT = os.path.join(ROOT, "outputs", "phase1", "encoder")


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    set_seed(42)
    dev = get_device()
    os.makedirs(OUT, exist_ok=True)

    train, val, test = (read_jsonl(os.path.join(DATA, f"cls_{s}.jsonl")) for s in ["train", "val", "test"])
    labels = json.load(open(os.path.join(DATA, "labels.json")))
    tok = WordTokenizer.build([r["text"] for r in train], max_vocab=15000, min_freq=2)
    tok.save(os.path.join(OUT, "tokenizer.json"))
    print(f"vocab={len(tok)} train={len(train)} val={len(val)} test={len(test)} device={dev}")

    def collate(rows):
        ids = tok.pad([tok.encode(r["text"], max_len=args.max_len, add_cls=True) for r in rows])
        return (torch.tensor(ids, device=dev), torch.tensor([r["label"] for r in rows], device=dev))

    def loss_fn(model, batch):
        ids, y = batch
        return F.cross_entropy(model(ids), y)

    @torch.no_grad()
    def accuracy(model, data=val):
        model.eval()
        correct = 0
        for i in range(0, len(data), 128):
            ids, y = collate(data[i:i + 128])
            correct += (model(ids).argmax(-1) == y).sum().item()
        return {"acc": round(correct / len(data), 4)}

    model = EncoderClassifier(len(tok), len(labels), tok.pad_id, d_model=args.d_model, n_layers=args.layers,
                              n_heads=args.heads, d_ff=4 * args.d_model, max_len=args.max_len).to(dev)
    print("trainable params:", count_params(model))
    fit(model, train, val, collate, loss_fn, OUT, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, extra_val_metric=accuracy)

    # ---- test accuracy + confusion matrix ----
    model.eval()
    conf = [[0] * len(labels) for _ in labels]
    with torch.no_grad():
        for i in range(0, len(test), 128):
            ids, y = collate(test[i:i + 128])
            for t, p in zip(y.tolist(), model(ids).argmax(-1).tolist()):
                conf[t][p] += 1
    acc = sum(conf[i][i] for i in range(len(labels))) / len(test)
    json.dump({"test_acc": acc, "confusion": conf, "labels": labels}, open(os.path.join(OUT, "test_metrics.json"), "w"), indent=1)
    print(f"TEST accuracy: {acc:.4f} (majority-class baseline ~{max(map(sum, conf)) / len(test):.4f})")

    # ---- qualitative sanity checks (handout: >= 3 per variant) ----
    probes = [
        "Patients with metastatic breast carcinoma received adjuvant chemotherapy and tumor size was reduced.",
        "Acute myocardial infarction and coronary artery stenosis were treated with percutaneous angioplasty.",
        "Seizure frequency in children with epilepsy decreased after treatment with the anticonvulsant drug.",
        "Endoscopy revealed gastric ulcers and inflammation of the colon in patients with Crohn's disease.",
        "Sepsis and systemic inflammatory response were associated with higher mortality in intensive care.",
    ]
    lines = []
    with torch.no_grad():
        for p in probes:
            ids = torch.tensor([tok.encode(p, max_len=args.max_len, add_cls=True)], device=dev)
            prob = model(ids).softmax(-1)[0]
            k = prob.argmax().item()
            lines.append(f"INPUT: {p}\nPRED : {labels[k]} (p={prob[k]:.2f})\n")
    open(os.path.join(OUT, "sanity_checks.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
