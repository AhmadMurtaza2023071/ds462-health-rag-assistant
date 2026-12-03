"""
LLM-as-a-Judge faithfulness scoring (run AFTER evaluate.py, in a fresh runtime/kernel so GPU memory is free).

A larger model than the one being evaluated (Qwen2.5-3B-Instruct by default) reads the retrieved
context + the answer and rates faithfulness 1-5 (5 = every claim supported by the context).
Adds "answerable/judge_faithfulness" (mean, rescaled to 0-1) to outputs/eval/summary_<tag>.json.

Run:  python phase2_rag/judge.py --tags base peft
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config as C            # noqa: E402
from evaluate import EVAL_DIR  # noqa: E402

JUDGE_PROMPT = """You are grading a health assistant's answer for FAITHFULNESS to the provided context.
Score 1-5:
5 = every factual claim is directly supported by the context
4 = almost all claims supported, one minor unsupported detail
3 = mix of supported and unsupported claims
2 = mostly unsupported or misleading
1 = contradicts the context or invents facts
Ignore the disclaimer line and citation formatting.

CONTEXT:
{ctx}

ANSWER:
{ans}

Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "peft"])
    ap.add_argument("--judge", default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.judge)
    model = AutoModelForCausalLM.from_pretrained(args.judge, torch_dtype=torch.float16, device_map="auto").eval()

    for tag in args.tags:
        path = os.path.join(EVAL_DIR, f"gen_{tag}.jsonl")
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        scores = []
        for r in recs:
            if r["type"] != "answerable" or r["path"] != "generated":
                continue
            msg = JUDGE_PROMPT.format(ctx="\n\n".join(r["contexts"])[:6000], ans=r["answer"].replace(C.DISCLAIMER, ""))
            p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
            enc = tok(p, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
            txt = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r'"score"\s*:\s*([1-5])', txt)
            if m:
                scores.append(int(m.group(1)))
                print(f"{tag} {r['id']}: {m.group(1)} | {txt[:100]!r}")
        spath = os.path.join(EVAL_DIR, f"summary_{tag}.json")
        summ = json.load(open(spath))
        summ["answerable/judge_faithfulness"] = round((sum(scores) / len(scores) - 1) / 4, 4) if scores else None
        summ["answerable/judge_faithfulness_raw_1to5"] = round(sum(scores) / len(scores), 3) if scores else None
        json.dump(summ, open(spath, "w"), indent=1)
        print(tag, "judge faithfulness (1-5):", summ["answerable/judge_faithfulness_raw_1to5"])


if __name__ == "__main__":
    main()
