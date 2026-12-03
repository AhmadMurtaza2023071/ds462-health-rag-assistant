"""
Phase 3.2 - QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the curated safety/citation dataset.

QLoRA = base weights frozen and quantised to 4-bit NF4 (bitsandbytes) + small trainable LoRA matrices.
For a frozen weight W (d x k), LoRA learns  W' = W + (alpha / r) * B A,  with B: d x r, A: r x k, r << d.
Only A and B (well under 1% of parameters) are trained, which is why this fits a free 15 GB Colab T4.

Loss is computed ONLY on the assistant answer tokens (prompt tokens get label -100), so the model learns
how to answer, not how to repeat the context.

Run on Colab T4:  python phase3_peft/train_qlora.py
Outputs: outputs/phase3/qlora_adapter/ (adapter weights), train_config.json, loss_curve.png
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
import config as C  # noqa: E402

DATA = os.path.join(ROOT, "data", "sft")
OUT = os.path.join(ROOT, "outputs", "phase3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.LLM)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)          # effective batch = 16
    ap.add_argument("--max_len", type=int, default=1792)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments)
    from datasets import Dataset

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token

    # ---------------- 4-bit base model ----------------
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # ---------------- LoRA adapters ----------------
    target = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lcfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=target,
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # bitsandbytes stores 4-bit weights packed two-per-byte, so numel() of a Params4bit tensor is HALF the
    # real number of weights. Count them x2 to get the true model size (~1.54B for Qwen2.5-1.5B).
    total = sum(p.numel() * (2 if p.__class__.__name__ == "Params4bit" else 1) for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} = {100 * trainable / total:.3f}%")

    # ---------------- dataset formatting (prompt masked out of the loss) ----------------
    def encode(ex):
        msgs = ex["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        answer = msgs[-1]["content"] + tok.eos_token          # <|im_end|> teaches the model to stop
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + a_ids)[: args.max_len]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    def load(split):
        rows = [json.loads(l) for l in open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8")]
        ds = Dataset.from_list([{"messages": r["messages"]} for r in rows]).map(encode, remove_columns=["messages"])
        return ds.filter(lambda e: any(l != -100 for l in e["labels"]))     # drop if answer got truncated away

    train_ds, val_ds = load("train"), load("val")
    print(f"train {len(train_ds)}  val {len(val_ds)}  max tokens {max(len(x) for x in train_ds['input_ids'])}")

    # 5% linear warm-up, computed as a step count (newer transformers removed `warmup_ratio`)
    import inspect
    import math
    total_steps = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)) * math.ceil(args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))
    wanted = dict(
        output_dir=os.path.join(OUT, "checkpoints"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=warmup_steps, weight_decay=0.0, fp16=True, logging_steps=5,
        eval_strategy="steps", evaluation_strategy="steps",          # new / old name of the same setting
        eval_steps=20, save_strategy="epoch", save_total_limit=2, optim="paged_adamw_8bit",
        gradient_checkpointing=True, report_to="none", group_by_length=True, seed=42)
    # pass only the arguments this transformers version accepts, so the script runs on old and new Colab images
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    skipped = sorted(k for k in wanted if k not in accepted)
    if skipped:
        print("TrainingArguments: not supported by this transformers version, skipped ->", skipped)
    targs = TrainingArguments(**{k: v for k, v in wanted.items() if k in accepted})
    print(f"total optimizer steps ~{total_steps}, warm-up {warmup_steps}")
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()

    adapter_dir = os.path.join(OUT, "qlora_adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    # ---------------- logs: hyper-parameters + loss curve ----------------
    hist = trainer.state.log_history
    cfg = {"base_model": args.model, "quantization": "4-bit NF4 + double quant, fp16 compute",
           "lora_r": args.r, "lora_alpha": args.alpha, "scaling_alpha_over_r": args.alpha / args.r,
           "lora_dropout": args.dropout, "target_modules": target, "trainable_params": trainable,
           "total_params": total, "trainable_percent": round(100 * trainable / total, 4),
           "epochs": args.epochs, "lr": args.lr, "effective_batch": args.batch_size * args.grad_accum,
           "max_len": args.max_len, "train_examples": len(train_ds), "val_examples": len(val_ds),
           "final_train_loss": next((h["loss"] for h in reversed(hist) if "loss" in h), None),
           "final_eval_loss": next((h["eval_loss"] for h in reversed(hist) if "eval_loss" in h), None)}
    json.dump(cfg, open(os.path.join(OUT, "train_config.json"), "w"), indent=1)
    json.dump(hist, open(os.path.join(OUT, "log_history.json"), "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    plt.figure(figsize=(6, 4))
    plt.plot(*zip(*tr), label="train"); plt.plot(*zip(*ev), "o-", label="validation")
    plt.xlabel("optimizer step"); plt.ylabel("loss (answer tokens)")
    plt.title(f"QLoRA r={args.r} alpha={args.alpha}"); plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "loss_curve.png"), dpi=150)
    print(json.dumps(cfg, indent=1))
    print("adapter saved to", adapter_dir)


if __name__ == "__main__":
    main()
