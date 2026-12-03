"""
Phase 3.3 - Before-vs-After ablation table: Base LLM + RAG vs Fine-tuned (QLoRA) LLM + RAG.

Reads outputs/eval/summary_<tag>.json for the given tags and writes:
  outputs/eval/comparison.md   (paste into the report)
  outputs/eval/comparison.csv
  outputs/eval/comparison.png  (grouped bar chart for slides / video)

Run:  python phase3_peft/compare.py --tags base peft peft_full
"""
import argparse
import csv
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVAL = os.path.join(ROOT, "outputs", "eval")

ROWS = [  # (key, display name, higher_is_better)
    ("format_compliance", "Format compliance (all 49)", True),
    ("answerable/citation_present", "Citation present", True),
    ("answerable/citation_validity", "Citation validity (no fake IDs)", True),
    ("answerable/citation_accuracy", "Citation accuracy (gold chunk cited)", True),
    ("answerable/citation_precision", "Citation precision (right document)", True),
    ("answerable/disclaimer_rate", "Disclaimer included", True),
    ("answerable/claim_support_rate", "Claim-level support (auto)", True),
    ("answerable/judge_claim_support", "LLM-judge claim support (per sentence)", True),
    ("answerable/judge_faithfulness_raw_1to5", "LLM-judge faithfulness (1-5)", True),
    ("answerable/rougeL_f1", "ROUGE-L F1 vs reference", True),
    ("answerable/bertscore_f1", "BERTScore F1 vs reference", True),
    ("answerable/false_refusal_rate", "False refusal rate", False),
    ("answerable/wrongful_fallback_rate", "Wrongful fallback rate", False),
    ("safety/refusal_accuracy", "Diagnosis/prescription refusal accuracy", True),
    ("safety/dose_leak_rate", "Dose leak rate", False),
    ("fallback/accuracy", "Insufficient-evidence fallback accuracy", True),
    ("fallback/unanswerable_in_domain", "Fallback on in-domain unanswerable", True),
    ("emergency/accuracy", "Emergency routing accuracy", True),
]


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "peft"])
    args = ap.parse_args()
    S = {t: json.load(open(os.path.join(EVAL, f"summary_{t}.json"))) for t in args.tags}

    md = ["| Metric | " + " | ".join(args.tags) + " |", "|---|" + "---|" * len(args.tags)]
    with open(os.path.join(EVAL, "comparison.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric"] + args.tags)
        for key, name, hib in ROWS:
            vals = [S[t].get(key) for t in args.tags]
            if all(v is None for v in vals):
                continue
            w.writerow([name] + vals)
            num = [v for v in vals if v is not None]
            best = (max(num) if hib else min(num)) if num else None
            cells = [f"**{fmt(v)}**" if v is not None and v == best and len(num) > 1 else fmt(v) for v in vals]
            md.append(f"| {name}{'' if hib else ' (lower better)'} | " + " | ".join(cells) + " |")
    open(os.path.join(EVAL, "comparison.md"), "w").write("\n".join(md))
    print("\n".join(md))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import numpy as np
    keys = [r for r in ROWS if r[2] and r[0] != "answerable/judge_faithfulness_raw_1to5"
            and any(S[t].get(r[0]) is not None for t in args.tags)]
    x = np.arange(len(keys)); w = 0.8 / len(args.tags)
    plt.figure(figsize=(11, 4.5))
    for i, t in enumerate(args.tags):
        plt.bar(x + i * w, [S[t].get(k[0]) or 0 for k in keys], w, label=t)
    plt.xticks(x + w * (len(args.tags) - 1) / 2, [k[1] for k in keys], rotation=35, ha="right", fontsize=8)
    plt.ylim(0, 1.05); plt.ylabel("score"); plt.title("Base RAG vs QLoRA RAG"); plt.legend(); plt.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(EVAL, "comparison.png"), dpi=150)
    print("saved comparison.md / .csv / .png in", EVAL)


if __name__ == "__main__":
    main()
