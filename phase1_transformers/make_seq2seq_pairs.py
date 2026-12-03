"""
Builds (paragraph -> bullet-point summary) pairs for the Phase 1 encoder-decoder task.

No public dataset of "health guideline paragraph -> bullets" exists, so we DISTILL targets from a
pretrained instruction model (Qwen2.5-1.5B-Instruct) as a teacher. The from-scratch seq2seq model then
learns to imitate it. (State this honestly in the report: targets are LLM-generated, a sample of 50 was
manually checked.)

Paragraph sources (in this order):
  1. Phase 2 corpus chunks (data/corpus/chunks.jsonl), i.e. real WHO/CDC/NIH guideline text, if built
  2. Medical abstracts from Phase 1 (data/phase1/cls_train.jsonl) to reach the target count

Run on a GPU (Colab T4: ~2000 pairs in ~15-25 min):
    python phase1_transformers/make_seq2seq_pairs.py --n 2000
Output: data/phase1/s2s_pairs.jsonl  {"src": paragraph, "tgt": "• point one • point two"}
"""
import argparse
import json
import os
import random
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "data", "phase1", "s2s_pairs.jsonl")

PROMPT = ("Summarize the following health text into 2 to 4 short bullet points. "
          "Use only facts stated in the text. Each bullet must be under 15 words. "
          "Output only the bullets, each on its own line starting with '- '.\n\nTEXT:\n{p}")


def load_paragraphs(n):
    paras = []
    chunks = os.path.join(ROOT, "data", "corpus", "chunks.jsonl")
    if os.path.exists(chunks):
        for l in open(chunks, encoding="utf-8"):
            t = json.loads(l)["text"]
            if 40 <= len(t.split()) <= 180:
                paras.append(t)
        print(f"{len(paras)} paragraphs from the guideline corpus")
    abstracts = [json.loads(l)["text"] for l in open(os.path.join(ROOT, "data", "phase1", "cls_train.jsonl"), encoding="utf-8")]
    random.shuffle(abstracts)
    for a in abstracts:
        if len(paras) >= n:
            break
        words = a.split()
        paras.append(" ".join(words[:150]))            # keep within max_seq_len
    return paras[:n]


def to_bullets(text):
    items = [re.sub(r"^[\-\*•\d\.\)\s]+", "", l).strip() for l in text.splitlines()]
    items = [i for i in items if len(i.split()) >= 3][:4]
    return " ".join("• " + i for i in items) if len(items) >= 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--batch_size", type=int, default=24)
    args = ap.parse_args()
    random.seed(0)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")

    paras = load_paragraphs(args.n)
    done = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for i in range(0, len(paras), args.batch_size):
            batch = paras[i:i + args.batch_size]
            texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(p=p)}],
                                             tokenize=False, add_generation_prompt=True) for p in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=110, do_sample=False, pad_token_id=tok.eos_token_id)
            outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for p, o in zip(batch, outs):
                b = to_bullets(o)
                if b:
                    f.write(json.dumps({"src": p, "tgt": b}) + "\n"); done += 1
            print(f"{min(i + args.batch_size, len(paras))}/{len(paras)} processed, {done} kept")
    print("saved", OUT)


if __name__ == "__main__":
    main()
