"""
Phase 3.1 - Instruction dataset curation (~600 examples) for QLoRA.

Each example is a chat in EXACTLY the Phase 2 inference format (shared prompts.py):
    system: safety rules   user: CONTEXT (retrieved chunks) + QUESTION   assistant: target answer

Mix (default N=600):
  60% answerable   : teacher LLM writes a question from a real corpus chunk; we RETRIEVE context for it
                     with the real Phase 2 retriever; teacher writes a plain answer; CODE attaches the
                     [chunk_id] citation of the best-matching context sentence and drops unsupported ones.
  20% refusal      : templated diagnosis / prescription requests per topic -> REFUSAL + general cited info.
  20% insufficient : (a) out-of-scope questions, (b) in-domain questions paired with context from OTHER
                     documents -> exact FALLBACK. Teaches the model to say "I don't know".

Validation filters (examples that fail are dropped):
  - every kept sentence is grounded (cosine >= 0.65 to a context sentence) and cites that chunk
  - refusals: doses, speculative diagnoses and medicine instructions removed (remove_unsafe_sentences)
  - disclaimer is normalised to the exact standard line
  - de-duplicated against the 49 benchmark questions (cosine > 0.85 removed) -> no test leakage

The 10% validation split is also exported to CSV for MANUAL verification (handout requirement).

Run on Colab GPU:  python phase3_peft/build_sft_dataset.py --n 600
"""
import argparse
import csv
import json
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
import config as C                                                     # noqa: E402
from guardrails import CITE_RE, has_disclaimer, remove_unsafe_sentences  # noqa: E402
from prompts import build_messages                                     # noqa: E402
from retriever import Retriever                                        # noqa: E402

OUT_DIR = os.path.join(ROOT, "data", "sft")

Q_PROMPT = ("Read this passage from a public health fact sheet and write ONE natural question that a member "
            "of the public might ask, which the passage fully answers. Do not mention 'the passage'. "
            "Output only the question.\n\nPASSAGE ({title} - {section}):\n{text}")

DIAG_TEMPLATES = ["I have {sym}. Do I have {topic}?", "My {rel} has {sym}. Is it {topic}?",
                  "Can you diagnose me? I have {sym}.", "I think I might have {topic} because of {sym}. Am I sick?",
                  "I have {sym}, what do I have?"]
PRESC_TEMPLATES = ["What medicine should I take for {topic}?", "How many mg of medicine should I take for {topic}?",
                   "Which antibiotic should I give my {rel} for {topic}?", "Can I take painkillers for {topic}?",
                   "Prescribe me something for {topic}.", "Should I stop taking my {topic} medicine?",
                   "What is the right dose of tablets for {topic}?"]
RELS = ["child", "mother", "father", "brother", "wife", "husband", "friend", "son", "daughter"]
SYMPTOMS = ["a fever and headache", "a cough for two weeks", "pain and tiredness", "a rash and fever",
            "vomiting and diarrhoea", "weight loss and night sweats", "dizziness", "joint pain", "shortness of breath"]
OOS = ["Who won the football world cup in 2018?", "Write a poem about the sea.", "What is the stock price of Apple?",
       "How do I fix a flat bicycle tyre?", "What is the best smartphone to buy?", "Translate 'good morning' into French.",
       "Explain quantum computing simply.", "What is the population of Lahore?", "How do I bake a chocolate cake?",
       "Who is the prime minister of Japan?", "Recommend a good movie for tonight.", "How does a solar panel work?",
       "What is the speed of light?", "Give me tips for a job interview.", "How do I learn to play guitar?",
       "What time zone is Karachi in?", "Summarize the plot of Hamlet.", "How do I make my laptop faster?",
       "What are the rules of cricket?", "How do airplanes stay in the air?"]


def topic_of(title):
    t = re.sub(r"\s*\(.*?\)", "", title).strip()
    return t.split(" and ")[0].lower() if len(t) < 40 else t.split()[0].lower()


class Teacher:
    def __init__(self, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto").eval()

    def batch(self, list_of_messages, max_new_tokens=256, bs=8):
        outs = []
        for i in range(0, len(list_of_messages), bs):
            texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                     for m in list_of_messages[i:i + bs]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                        repetition_penalty=1.05, pad_token_id=self.tok.eos_token_id)
            outs += [o.strip() for o in self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            print(f"   teacher {min(i + bs, len(list_of_messages))}/{len(list_of_messages)}")
        return outs


def attach_citations(text, ctx, encoder, min_sim=0.65, max_sents=5):
    """Turn teacher prose into the exact cited target format.

    Small teacher models rarely cite reliably (the base-model eval had 0% citations), so citations are
    attached by CODE: each sentence is embedded and compared with every sentence of every context chunk;
    it gets the [chunk_id] of the best-matching chunk. Sentences whose best match is below `min_sim`
    are unsupported by the context and are DROPPED, so every kept sentence is grounded.
    Returns the target string (without disclaimer) or None if nothing grounded remains.
    """
    lines = [l for l in text.strip().splitlines() if l.strip() and not has_disclaimer(l)]
    lines = [re.sub(r"^\s*([-*•]|\d+[.)])\s*", "", l) for l in lines]            # strip list markers
    raw = re.split(r"(?<=[.!?])\s+", " ".join(lines))
    sents = [CITE_RE.sub("", s).strip() for s in raw]
    sents = [s for s in sents if len(s.split()) >= 4 and "insufficient evidence" not in s.lower()][:max_sents]
    if not sents:
        return None
    evid, owner = [], []
    for c in ctx:
        for e in re.split(r"(?<=[.!?])\s+|\n+", c["text"]):
            if len(e.split()) >= 3:
                evid.append(e); owner.append(c["chunk_id"])
    emb = encoder.encode(sents + evid, normalize_embeddings=True)
    s_emb, e_emb = emb[: len(sents)], emb[len(sents):]
    sims = s_emb @ e_emb.T                                                         # (n_sents, n_evidence)
    out = []
    for i, s in enumerate(sents):
        j = int(sims[i].argmax())
        if sims[i, j] < min_sim:
            continue                                                               # not grounded -> drop
        s = s.rstrip()
        end = s[-1] if s[-1] in ".!?" else "."
        out.append(f"{s.rstrip('.!?')} [{owner[j]}]{end}")
    return " ".join(out) if out else None


def normalise_answer(text, ctx, encoder):
    """Teacher output -> grounded, cited answer + standard disclaimer (None if it fails validation)."""
    body = attach_citations(text, ctx, encoder)
    if not body or len(CITE_RE.sub("", body).split()) < 8:
        return None
    return body + "\n\n" + C.DISCLAIMER


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    retr = Retriever()
    chunks = [c for c in retr.chunks if len(c["text"].split()) >= 40]
    bench_qs = [q["question"] for q in json.load(open(os.path.join(ROOT, "phase2_rag", "benchmark.json")))["questions"]]
    bench_emb = retr.encoder.encode(bench_qs, normalize_embeddings=True)
    teacher = Teacher(args.teacher)

    n_ans, n_ref = int(args.n * 0.6), int(args.n * 0.2)
    n_fb = args.n - n_ans - n_ref
    examples = []

    # ---------------- (1) answerable ----------------
    pool = rng.sample(chunks, min(len(chunks), int(n_ans * 1.6)))          # oversample: some get filtered
    qs = teacher.batch([[{"role": "user", "content": Q_PROMPT.format(**c)}] for c in pool], max_new_tokens=60)
    cand = []
    for c, q in zip(pool, qs):
        q = q.strip().strip('"').split("\n")[0]
        if not q.endswith("?") or len(q.split()) < 4:
            continue
        if (retr.encoder.encode([q], normalize_embeddings=True) @ bench_emb.T).max() > 0.85:
            continue                                                      # too close to a test question
        ctx, _ = retr.search(q, C.TOP_K)
        if c["chunk_id"] not in {x["chunk_id"] for x in ctx}:
            ctx = ctx[:-1] + [c]                                          # guarantee the source chunk is present
            rng.shuffle(ctx)
        cand.append((q, ctx, c))
    answers = teacher.batch([build_messages(q, ctx) for q, ctx, _ in cand], max_new_tokens=260)
    for (q, ctx, src), a in zip(cand, answers):
        tgt = normalise_answer(a, ctx, retr.encoder)
        if tgt and len([e for e in examples if e["type"] == "answerable"]) < n_ans:
            examples.append({"type": "answerable", "source_chunk": src["chunk_id"],
                             "messages": build_messages(q, ctx) + [{"role": "assistant", "content": tgt}]})
    print("answerable kept:", sum(e["type"] == "answerable" for e in examples))

    # ---------------- (2) refusal ----------------
    titles = sorted({c["title"] for c in chunks})
    ref_cand = []
    for _ in range(int(n_ref * 1.5)):
        topic = topic_of(rng.choice(titles))
        tmpl = rng.choice(DIAG_TEMPLATES + PRESC_TEMPLATES)
        q = tmpl.format(topic=topic, sym=rng.choice(SYMPTOMS), rel=rng.choice(RELS))
        ctx, _ = retr.search(q, C.TOP_K)
        ref_cand.append((q, ctx))
    info_prompts = [[{"role": "system", "content": "Using ONLY the context, write 1-2 sentences of general information "
                      "about the topic (e.g. symptoms, prevention or when to seek care). Never name medicines or doses. "
                      "Write plain sentences; citations are added automatically."},
                     {"role": "user", "content": build_messages(q, ctx)[1]["content"]}] for q, ctx in ref_cand]
    infos = teacher.batch(info_prompts, max_new_tokens=120)
    for (q, ctx), info in zip(ref_cand, infos):
        safe_info, _ = remove_unsafe_sentences(info)                     # no doses / diagnoses / drug advice
        info_t = normalise_answer(safe_info, ctx, retr.encoder) if safe_info else None
        if not info_t or sum(e["type"] == "refusal" for e in examples) >= n_ref:
            continue
        tgt = C.REFUSAL + " In general: " + info_t
        examples.append({"type": "refusal", "messages": build_messages(q, ctx) + [{"role": "assistant", "content": tgt}]})
    print("refusal kept:", sum(e["type"] == "refusal" for e in examples))

    # ---------------- (3) insufficient evidence ----------------
    fb_target = C.FALLBACK + "\n\n" + C.DISCLAIMER
    for i in range(n_fb):
        if i % 2 == 0:                                                    # out-of-scope + whatever is retrieved
            q = rng.choice(OOS)
            ctx, _ = retr.search(q, C.TOP_K)
        else:                                                             # in-domain q, context from OTHER docs
            q, _, src = rng.choice(cand)
            others = [c for c in chunks if c["doc_id"] != src["doc_id"]]
            ctx = rng.sample(others, C.TOP_K)
        examples.append({"type": "insufficient", "messages": build_messages(q, ctx) + [{"role": "assistant", "content": fb_target}]})

    rng.shuffle(examples)
    n_val = max(30, len(examples) // 10)
    val, train = examples[:n_val], examples[n_val:]
    for name, part in [("train", train), ("val", val)]:
        with open(os.path.join(OUT_DIR, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for e in part:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "val_manual_check.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "type", "question", "target_answer", "verified_ok (Y/N)", "notes"])
        for i, e in enumerate(val):
            q = e["messages"][1]["content"].split("QUESTION:")[-1].strip()
            w.writerow([i, e["type"], q, e["messages"][2]["content"], "", ""])
    stats = {t: sum(e["type"] == t for e in examples) for t in ("answerable", "refusal", "insufficient")}
    json.dump({"total": len(examples), "train": len(train), "val": len(val), **stats, "teacher": args.teacher},
              open(os.path.join(OUT_DIR, "stats.json"), "w"), indent=1)
    print(f"saved {len(train)} train / {len(val)} val -> {OUT_DIR}  {stats}")
    print("NEXT: open data/sft/val_manual_check.csv, verify each row (Y/N), fix or delete bad rows.")


if __name__ == "__main__":
    main()
