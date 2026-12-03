"""
WP3 ablation: chunking strategy x retrieval mode x top-k.

For each (chunk_words, overlap) it rebuilds chunks + index in data/ablation/<name>/ and measures
Recall@k / MRR with dense-only and hybrid retrieval. Gold chunks are resolved by keywords, so the same
benchmark works for every chunking.

Run:  python phase2_rag/ablate_retrieval.py
Output: outputs/eval/retrieval_ablation.json + retrieval_ablation.png
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config as C                               # noqa: E402
from chunking import build_chunks                # noqa: E402
from evaluate import load_benchmark, retrieval_metrics, EVAL_DIR  # noqa: E402
from retriever import Retriever                  # noqa: E402

SETTINGS = [(100, 20), (180, 40), (180, 0), (300, 60)]


def main():
    docs = [json.loads(l) for l in open(C.DOCS, encoding="utf-8")]
    results = []
    for words, ov in SETTINGS:
        name = f"w{words}_o{ov}"
        d = os.path.join(C.DATA, "ablation", name)
        os.makedirs(d, exist_ok=True)
        cpath = os.path.join(d, "chunks.jsonl")
        chunks = build_chunks(docs, words, ov)
        with open(cpath, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        Retriever.build(cpath, d)
        r = Retriever(cpath, d)
        qs = load_benchmark(chunks)
        for hybrid in (False, True):
            m = retrieval_metrics(r, qs, hybrid=hybrid)
            m.update(chunking=name, n_chunks=len(chunks), mode="hybrid" if hybrid else "dense")
            results.append(m)
            print(m)
    os.makedirs(EVAL_DIR, exist_ok=True)
    json.dump(results, open(os.path.join(EVAL_DIR, "retrieval_ablation.json"), "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ks = [1, 3, 5, 10]
    plt.figure(figsize=(7, 4))
    for m in results:
        plt.plot(ks, [m[f"recall@{k}"] for k in ks], "o-" if m["mode"] == "hybrid" else "s--",
                 label=f"{m['chunking']} {m['mode']}")
    plt.xlabel("k"); plt.ylabel("chunk-level Recall@k"); plt.title("Retrieval ablation")
    plt.grid(alpha=.3); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "retrieval_ablation.png"), dpi=150)
    print("saved", os.path.join(EVAL_DIR, "retrieval_ablation.png"))


if __name__ == "__main__":
    main()
