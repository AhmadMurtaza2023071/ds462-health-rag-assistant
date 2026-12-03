"""Shared training helpers: seeding, LR schedule, a generic train/val loop, loss-curve plotting."""
import json
import math
import os
import random

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")          # headless plotting (works on Colab / servers)
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def warmup_cosine(optimizer, warmup_steps, total_steps):
    """Linear warm-up then cosine decay to 10% of the base LR."""
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def batches(data, batch_size, shuffle=True):
    idx = list(range(len(data)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), batch_size):
        yield [data[j] for j in idx[i: i + batch_size]]


def fit(model, train_data, val_data, collate, loss_fn, out_dir, epochs=10, batch_size=32,
        lr=3e-4, weight_decay=0.01, clip=1.0, log_every=50, extra_val_metric=None):
    """Generic loop.

    collate(list_of_examples) -> tuple of tensors (already on device)
    loss_fn(model, batch)     -> scalar loss
    extra_val_metric(model)   -> dict (e.g. accuracy), logged each epoch
    Saves best checkpoint (lowest val loss) + history.json + loss_curve.png in out_dir.
    """
    os.makedirs(out_dir, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_data) / batch_size)
    sched = warmup_cosine(opt, warmup_steps=max(1, steps_per_epoch // 2), total_steps=epochs * steps_per_epoch)
    history = {"train_loss": [], "val_loss": [], "step_loss": [], "extra": []}
    best = float("inf")

    for ep in range(1, epochs + 1):
        model.train()
        running, n = 0.0, 0
        for step, raw in enumerate(batches(train_data, batch_size), 1):
            loss = loss_fn(model, collate(raw))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)   # prevents exploding gradients
            opt.step()
            sched.step()
            running += loss.item(); n += 1
            history["step_loss"].append(loss.item())
            if step % log_every == 0:
                print(f"  epoch {ep} step {step}/{steps_per_epoch} loss {running / n:.4f}")

        val = evaluate_loss(model, val_data, collate, loss_fn, batch_size)
        history["train_loss"].append(running / n)
        history["val_loss"].append(val)
        extra = extra_val_metric(model) if extra_val_metric else {}
        history["extra"].append(extra)
        print(f"epoch {ep}: train {running / n:.4f} | val {val:.4f} {extra}")
        if val < best:
            best = val
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))

    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    plot_curves(history, os.path.join(out_dir, "loss_curve.png"), title=os.path.basename(out_dir))
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=get_device()))
    return history


@torch.no_grad()
def evaluate_loss(model, data, collate, loss_fn, batch_size=64):
    model.eval()
    total, n = 0.0, 0
    for raw in batches(data, batch_size, shuffle=False):
        total += loss_fn(model, collate(raw)).item(); n += 1
    return total / max(1, n)


def plot_curves(history, path, title=""):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_loss"], "o-", label="train")
    plt.plot(epochs, history["val_loss"], "s-", label="validation")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy loss"); plt.title(f"{title} loss")
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()
    print("saved", path)
