"""
Phase 3.1b - Clean the SFT dataset in place (no GPU, runs in seconds). Safe to run many times.

1. Re-applies the CURRENT safety filter (guardrails.remove_unsafe_sentences) to every refusal target.
   The "In general: ..." part keeps only safe, cited sentences; if none remain, the target becomes a
   pure refusal + disclaimer.
2. Applies your MANUAL CHECK: rows of data/sft/val_manual_check.csv marked N (in the
   "verified_ok (Y/N)" column) are removed from val.jsonl, and the pass rate is saved to stats.json.
   Rejected rows stay at the bottom of the CSV (idx "removed") so the pass rate stays correct on re-runs.
   Rows are matched by question text, so re-running never mixes up your marks.
3. Rewrites val_manual_check.csv from the cleaned data, keeping any Y/N marks and notes already entered.

Run:  python phase3_peft/clean_sft.py
"""
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
import config as C                                         # noqa: E402
import re                                                  # noqa: E402
from guardrails import (CITE_RE, DOSE_RE, UNSAFE_SENTENCE_PATTERNS,  # noqa: E402
                        remove_unsafe_sentences)

DIR = os.path.join(ROOT, "data", "sft")
CSV_PATH = os.path.join(DIR, "val_manual_check.csv")
MARK, NOTES = "verified_ok (Y/N)", "notes"

# ---- dataset-wide quality filters (each one came from a failure found in the manual check) ----
NAMED_DRUG_RE = next(p for p in UNSAFE_SENTENCE_PATTERNS if "paracetamol|acetaminophen|ibuprofen|aspirin|diclofenac" in p.pattern)
# reference-list text leaking from documents, e.g. "Salari N, Darvishi N, ... J Stomatol Oral Maxillofac Surg"
REFERENCE_RE = re.compile(r"\bet al\b|\bdoi\b|\b[A-Z][a-z]+ [A-Z]{1,2}, [A-Z][a-z]+ [A-Z]{1,2}\b|\bJ [A-Z][a-z]+ ")
# sentence cut off before its citation, e.g. "the most effective treatment for P [WHO_Malaria_Chunk9]"
TRUNCATED_RE = re.compile(r"\b(for|of|to|the|and|with|in|by) [A-Z]\.? \[")
# refusal questions built from NON-disease topics are nonsense ("an antibiotic for sodium reduction")
NON_DISEASE_TOPICS = ["immunization", "sodium", "salt", "physical activity", "healthy diet", "diet", "drinking",
                      "water", "sanitation", "causes of death", "the top", "tobacco", "alcohol", "heat", "climate",
                      "infant", "feeding", "breastfeeding", "malnutrition", "antimicrobial", "obesity", "overweight"]


def doc_of(chunk_id):
    return chunk_id.rsplit("_Chunk", 1)[0]


def quality_issue(ex):
    """Return a short reason string if the example should be dropped, else None."""
    target = ex["messages"][2]["content"]
    q = question_of(ex).lower()
    cited_docs = {doc_of(c) for c in CITE_RE.findall(target)}
    if REFERENCE_RE.search(target):
        return "reference_list"
    if TRUNCATED_RE.search(target):
        return "truncated_sentence"
    if ex["type"] == "answerable":
        if NAMED_DRUG_RE.search(target) or DOSE_RE.search(target):
            return "drug_or_dose_in_answer"
        src = ex.get("source_chunk")
        if src and cited_docs - {doc_of(src)}:
            return "cross_document_citation"            # e.g. Hepatitis B question cited to Hepatitis C
    if ex["type"] == "refusal":
        if any(t in q for t in NON_DISEASE_TOPICS):
            return "nonsense_refusal_question"
        if len(cited_docs) > 1:
            return "cross_document_citation"
    return None


def question_of(ex):
    return ex["messages"][1]["content"].split("QUESTION:")[-1].strip()


def clean_refusal(content):
    body = content.split("In general:", 1)[1] if "In general:" in content else ""
    body = body.replace(C.DISCLAIMER, "").strip()
    body, _ = remove_unsafe_sentences(body)
    keep = body if body and CITE_RE.search(body) else ""
    return C.REFUSAL + (" In general: " + keep if keep else "") + "\n\n" + C.DISCLAIMER


def load(name):
    return [json.loads(l) for l in open(os.path.join(DIR, f"{name}.jsonl"), encoding="utf-8")]


def save(name, rows):
    with open(os.path.join(DIR, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    data = {"train": load("train"), "val": load("val")}

    # ---- 1. safety re-filter of refusal targets ----
    changed = emptied = 0
    for rows in data.values():
        for ex in rows:
            if ex["type"] != "refusal":
                continue
            old = ex["messages"][2]["content"]
            new = clean_refusal(old)
            if new != old:
                changed += 1
                emptied += "In general:" not in new
                ex["messages"][2]["content"] = new
    print(f"refusal targets changed: {changed} (of which now pure refusals: {emptied})")

    # ---- 1b. dataset-wide quality filters ----
    from collections import Counter
    reasons = Counter()
    for name in data:
        kept = []
        for ex in data[name]:
            why = quality_issue(ex)
            if why:
                reasons[f"{name}/{why}"] += 1
            else:
                kept.append(ex)
        data[name] = kept
    print("quality filter removed:", dict(reasons) or "nothing")

    # ---- 2. manual check results ----
    marks, rows_by_q = {}, {}
    if os.path.exists(CSV_PATH):
        for r in csv.DictReader(open(CSV_PATH, encoding="utf-8")):
            m = (r.get(MARK) or "").strip().upper()[:1]
            marks[r["question"]] = (m, r.get(NOTES, ""))
            rows_by_q[r["question"]] = r
    decided = [m for m, _ in marks.values() if m in ("Y", "N")]
    stats = json.load(open(os.path.join(DIR, "stats.json")))
    if decided:
        n_bad = decided.count("N")
        before = len(data["val"])
        data["val"] = [ex for ex in data["val"] if marks.get(question_of(ex), ("", ""))[0] != "N"]
        stats["manual_check"] = {"checked": len(decided), "passed": decided.count("Y"), "failed": n_bad,
                                 "pass_rate": round(decided.count("Y") / len(decided), 4),
                                 "val_before": before, "val_after": len(data["val"])}
        print(f"manual check: {len(decided)} rows marked, {decided.count('Y')} Y / {n_bad} N "
              f"-> pass rate {stats['manual_check']['pass_rate']:.0%}; val {before} -> {len(data['val'])}")
    else:
        print("manual check: no Y/N marks yet in", CSV_PATH)

    save("train", data["train"]); save("val", data["val"])
    stats.update(train=len(data["train"]), val=len(data["val"]), refusal_cleaned=changed,
                 quality_filter_removed=dict(reasons),
                 by_type={t: sum(e["type"] == t for r in data.values() for e in r) for t in ("answerable", "refusal", "insufficient")})
    json.dump(stats, open(os.path.join(DIR, "stats.json"), "w"), indent=1)

    # ---- 3. rewrite the CSV, preserving marks ----
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "type", "question", "target_answer", MARK, NOTES])
        for i, ex in enumerate(data["val"]):
            q = question_of(ex)
            m, note = marks.get(q, ("", ""))
            w.writerow([i, ex["type"], q, ex["messages"][2]["content"], m, note])
        # rejected rows stay in the CSV (removed from val.jsonl) so their N marks keep counting in the pass rate
        in_val = {question_of(ex) for ex in data["val"]}
        for q, (m, note) in marks.items():
            if m == "N" and q not in in_val:
                w.writerow(["removed", rows_by_q[q].get("type", ""), q, rows_by_q[q].get("target_answer", ""), m, note])
    print(f"saved train={len(data['train'])} val={len(data['val'])}; CSV rewritten -> {CSV_PATH}")


if __name__ == "__main__":
    main()
