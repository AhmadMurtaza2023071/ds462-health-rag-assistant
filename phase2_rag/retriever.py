"""
Phase 2.2 - Indexing & retrieval.

  * Dense : bge-small-en-v1.5 embeddings (L2-normalised) in a FAISS IndexFlatIP
            -> inner product of unit vectors = cosine similarity.
  * Sparse: BM25 over lower-cased word tokens (bonus: hybrid retrieval).
  * Hybrid: Reciprocal Rank Fusion  score(d) = sum_r 1 / (RRF_K + rank_r(d)).

The "Insufficient evidence" decision uses the DENSE cosine of the best chunk (an interpretable,
calibratable number), even when ranking is hybrid.

Build index:  python phase2_rag/retriever.py --build
Query:        python phase2_rag/retriever.py --query "how is dengue spread"
"""
import argparse
import json
import os
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402


def _tok(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, chunks_path=C.CHUNKS, index_dir=C.INDEX_DIR, embed_model=C.EMBED_MODEL):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.chunks = [json.loads(l) for l in open(chunks_path, encoding="utf-8")]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.encoder = SentenceTransformer(embed_model)
        self.index = faiss.read_index(os.path.join(index_dir, "dense.faiss"))
        with open(os.path.join(index_dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        assert self.index.ntotal == len(self.chunks), "index/chunks mismatch: rebuild the index"

    # ---------------- build ----------------
    @staticmethod
    def build(chunks_path=C.CHUNKS, index_dir=C.INDEX_DIR, embed_model=C.EMBED_MODEL):
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
        chunks = [json.loads(l) for l in open(chunks_path, encoding="utf-8")]
        enc = SentenceTransformer(embed_model)
        emb = enc.encode([c["embed_text"] for c in chunks], batch_size=64, normalize_embeddings=True,
                         show_progress_bar=True).astype("float32")           # (N, 384)
        index = faiss.IndexFlatIP(emb.shape[1])                               # exact search, fine for <100k chunks
        index.add(emb)
        os.makedirs(index_dir, exist_ok=True)
        faiss.write_index(index, os.path.join(index_dir, "dense.faiss"))
        with open(os.path.join(index_dir, "bm25.pkl"), "wb") as f:
            pickle.dump(BM25Okapi([_tok(c["embed_text"]) for c in chunks]), f)
        print(f"indexed {len(chunks)} chunks, dim={emb.shape[1]} -> {index_dir}")

    # ---------------- search ----------------
    def dense_search(self, query, k):
        q = self.encoder.encode([C.BGE_QUERY_PREFIX + query], normalize_embeddings=True).astype("float32")
        scores, idx = self.index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def bm25_search(self, query, k):
        scores = self.bm25.get_scores(_tok(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def search(self, query, k=C.TOP_K, hybrid=C.HYBRID, pool=20):
        """Returns (results, top_dense_similarity).
        results: list of chunk dicts + {"score", "dense_sim", "rank"} sorted best-first."""
        dense = self.dense_search(query, pool)
        dense_sim = {i: s for i, s in dense}
        if hybrid:
            fused = {}
            for rank, (i, _) in enumerate(dense, 1):
                fused[i] = fused.get(i, 0) + 1.0 / (C.RRF_K + rank)
            for rank, (i, _) in enumerate(self.bm25_search(query, pool), 1):
                fused[i] = fused.get(i, 0) + 1.0 / (C.RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        else:
            ranked = dense[:k]
        if any(i not in dense_sim for i, _ in ranked):     # BM25-only hits: compute their cosine too
            q = self.encoder.encode([C.BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
            for i, _ in ranked:
                if i not in dense_sim:
                    dense_sim[i] = float(self.index.reconstruct(i) @ q)
        results = []
        for rank, (i, s) in enumerate(ranked, 1):
            c = dict(self.chunks[i]); c.update(score=round(s, 4), dense_sim=round(dense_sim[i], 4), rank=rank)
            results.append(c)
        top_sim = max((s for _, s in dense[:1]), default=0.0)
        return results, top_sim


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query")
    ap.add_argument("--k", type=int, default=C.TOP_K)
    ap.add_argument("--dense_only", action="store_true")
    a = ap.parse_args()
    if a.build:
        Retriever.build()
    if a.query:
        res, top = Retriever().search(a.query, a.k, hybrid=not a.dense_only)
        print(f"top dense similarity = {top:.3f} (threshold {C.SIM_THRESHOLD})")
        for r in res:
            print(f"[{r['chunk_id']}] ({r['section']}) rrf={r['score']} cos={r['dense_sim']}\n   {r['text'][:200]}...")
