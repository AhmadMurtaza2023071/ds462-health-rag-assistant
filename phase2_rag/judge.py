"""
LLM-as-a-Judge faithfulness scoring (run AFTER evaluate.py, in a fresh runtime/kernel so GPU memory is free).

A larger model than the one being evaluated (Qwen2.5-7B-Instruct in 4-bit by default, ~5.5 GB on a T4)
judges each answerable answer against the passages that were retrieved for it. Two scores:

1. Holistic faithfulness 1-5 (the judge writes its reason FIRST, then the score, so the score
   follows from the reasoning instead of being guessed up front).
2. Claim-level support: every answer sentence is checked on its own with a YES/NO question
   ("is this statement supported by the context?"). Small judges are far more reliable on
   binary questions than on 1-5 scales, so this is the main faithfulness number.

Before judging, citation tags like [WHO_Dengue_Chunk3], the disclaimer and the refusal boilerplate
are removed from the answer, so the judge sees only the factual content (an earlier version showed
the raw tags, and a 3B judge treated them as invented content, which unfairly penalised cited answers).

Adds to outputs/eval/summary_<tag>.json:
  answerable/judge_faithfulness_raw_1to5, answerable/judge_faithfulness (rescaled 0-1),
  answerable/judge_claim_support (fraction of sentences the judge says are supported)
Per-question judgments: outputs/eval/judge_<tag>.jsonl

Run:  python phase2_rag/judge.py --tags base peft
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config as C                               # noqa: E402
from evaluate import EVAL_DIR                    # noqa: E402
from guardrails import CITE_RE, answer_sentences  # noqa: E402

HOLISTIC_PROMPT = """You are grading a health assistant's answer for FAITHFULNESS to the provided context passages.
Judge only whether the answer's claims are supported by the context. Do not judge style, length or completeness:
an answer that leaves out information from the context is still faithful if what it does say is supported.
Score 1-5:
5 = every factual claim is supported by the context
4 = almost all claims supported, one minor unsupported detail
3 = mix of supported and unsupported claims
2 = mostly unsupported
1 = contradicts the context or invents important facts

CONTEXT:
{ctx}

ANSWER:
{ans}

First give a one-sentence reason, then the score. Reply with JSON only, in this order:
{{"reason": "<one sentence>", "score": <1-5>}}"""

CLAIM_PROMPT = """CONTEXT:
{ctx}

STATEMENT: {claim}

Is the STATEMENT supported by the CONTEXT (stated there or directly implied by it)?
Answer with exactly one word: YES or NO."""


def clean_answer(text):
    text = text.replace(C.DISCLAIMER, "").replace(C.REFUSAL, "").replace("In general:", "")
    text = CITE_RE.sub("", text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "peft"])
    ap.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--no_4bit", action="store_true", help="load the judge in fp16 (use for a 3B judge)")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.judge)
    kw = dict(device_map="auto")
    if args.no_4bit:
        kw["dtype"] = torch.float16
    else:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.judge, **kw).eval()

    def ask(prompt, max_new):
        p = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        enc = tok(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    for tag in args.tags:
        recs = [json.loads(l) for l in open(os.path.join(EVAL_DIR, f"gen_{tag}.jsonl"), encoding="utf-8")]
        scores, claim_votes, rows = [], [], []
        for r in recs:
            if r["type"] != "answerable" or r["path"] != "generated":
                continue
            ctx = "\n\n".join(f"[Passage {i + 1}]\n{t}" for i, t in enumerate(r["contexts"]))[:6000]
            ans = clean_answer(r["answer"] or "")

            txt = ask(HOLISTIC_PROMPT.format(ctx=ctx, ans=ans), 120)
            m = re.search(r'"score"\s*:\s*([1-5])', txt)
            score = int(m.group(1)) if m else None
            if score:
                scores.append(score)

            claims = []
            for s in answer_sentences(r["answer"] or ""):
                claim = clean_answer(s)
                if len(claim.split()) < 4:
                    continue
                verdict = ask(CLAIM_PROMPT.format(ctx=ctx, claim=claim), 3).strip().upper().startswith("YES")
                claims.append({"claim": claim, "supported": verdict})
                claim_votes.append(verdict)
            sup = sum(c["supported"] for c in claims) / len(claims) if claims else None
            rows.append({"id": r["id"], "score": score, "judge_output": txt.strip(), "claim_support": sup, "claims": claims})
            print(f"{tag} {r['id']}: holistic {score} | claims {sum(c['supported'] for c in claims)}/{len(claims)} "
                  f"| {txt.strip()[:110]!r}")

        with open(os.path.join(EVAL_DIR, f"judge_{tag}.jsonl"), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        spath = os.path.join(EVAL_DIR, f"summary_{tag}.json")
        summ = json.load(open(spath))
        summ["answerable/judge_model"] = args.judge
        summ["answerable/judge_faithfulness_raw_1to5"] = round(sum(scores) / len(scores), 3) if scores else None
        summ["answerable/judge_faithfulness"] = round((sum(scores) / len(scores) - 1) / 4, 4) if scores else None
        summ["answerable/judge_claim_support"] = round(sum(claim_votes) / len(claim_votes), 4) if claim_votes else None
        json.dump(summ, open(spath, "w"), indent=1)
        print(f"{tag}: judge faithfulness (1-5) = {summ['answerable/judge_faithfulness_raw_1to5']} | "
              f"judge claim support = {summ['answerable/judge_claim_support']} ({len(claim_votes)} sentences)")


if __name__ == "__main__":
    main()
