"""
Downloads and prepares Phase 1 toy datasets.

Source: Medical Abstracts Text Classification Corpus (Schopf et al., 2022) - ~14k PubMed abstracts,
5 classes. Used for:
  * encoder task : abstract -> topic (triage-style routing of a query/abstract to a specialty)
  * decoder task : next-token LM on clinical sentences taken from the same abstracts

Outputs (data/phase1/):
  cls_train.jsonl, cls_val.jsonl, cls_test.jsonl   {"text": ..., "label": int}
  labels.json                                       ["Neoplasms", ...]
  lm_train.txt, lm_val.txt                          one clinical snippet per line
"""
import io
import json
import os
import random
import re

import requests

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "phase1")
LABELS = ["Neoplasms", "Digestive system diseases", "Nervous system diseases",
          "Cardiovascular diseases", "General pathological conditions"]
GITHUB_BASE = "https://raw.githubusercontent.com/sebischair/Medical-Abstracts-TC-Corpus/main/"


def load_rows():
    """Returns list of (text, label_index 0..4). Tries Hugging Face first, then the GitHub CSVs."""
    try:
        from datasets import load_dataset
        ds = load_dataset("TimSchopf/medical_abstracts")
        rows = []
        for split in ds:
            for r in ds[split]:
                rows.append((r["medical_abstract"], int(r["condition_label"]) - 1))
        print(f"loaded {len(rows)} rows from Hugging Face")
        return rows
    except Exception as e:  # noqa: BLE001
        print("HF load failed, falling back to GitHub CSV:", e)
    import csv
    rows = []
    for name in ["medical_tc_train.csv", "medical_tc_test.csv"]:
        txt = requests.get(GITHUB_BASE + name, timeout=60).text
        for r in csv.DictReader(io.StringIO(txt)):
            rows.append((r["medical_abstract"], int(r["condition_label"]) - 1))
    print(f"loaded {len(rows)} rows from GitHub")
    return rows


def clean(t):
    return re.sub(r"\s+", " ", t).strip()


def split_sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t) if len(s.split()) >= 6]


def main(seed=42, max_cls=12000):
    random.seed(seed)
    os.makedirs(OUT, exist_ok=True)
    rows = [(clean(t), y) for t, y in load_rows() if t and 0 <= y < 5]
    random.shuffle(rows)
    rows = rows[:max_cls]
    n = len(rows)
    splits = {"train": rows[: int(0.8 * n)], "val": rows[int(0.8 * n): int(0.9 * n)], "test": rows[int(0.9 * n):]}
    for name, part in splits.items():
        with open(os.path.join(OUT, f"cls_{name}.jsonl"), "w", encoding="utf-8") as f:
            for t, y in part:
                f.write(json.dumps({"text": t, "label": y}) + "\n")
    json.dump(LABELS, open(os.path.join(OUT, "labels.json"), "w"))

    # LM snippets: 2-sentence windows from train abstracts (val from val abstracts -> no leakage)
    for name in ["train", "val"]:
        snippets = []
        for t, _ in splits[name]:
            s = split_sentences(t)
            snippets += [" ".join(s[i:i + 2]) for i in range(0, len(s), 2)]
        with open(os.path.join(OUT, f"lm_{name}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(snippets))
        print(f"lm_{name}: {len(snippets)} snippets")
    print({k: len(v) for k, v in splits.items()}, "->", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
