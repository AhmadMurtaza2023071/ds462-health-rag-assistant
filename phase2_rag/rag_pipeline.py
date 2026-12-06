"""
Phase 2 - End-to-end RAG pipeline with guardrails.

        question
           |
   [1] rule-based safety classifier --emergency--> emergency message
           |                       --diagnosis/prescription--> refusal + general cited info
           v
   [2] hybrid retrieval (BM25 + dense, RRF) top-k
           |
   [3] similarity threshold: top dense cosine < SIM_THRESHOLD --> "Insufficient evidence"
           v
   [4] grounded prompt -> LLM (base or + LoRA adapter)
           v
   [5] post-processing: drop hallucinated citation IDs, (optionally) enforce disclaimer
           v
   [6] claim-level citation verification (bonus)

`rule_guards=False` / `enforce=False` switch off steps 1 and 5 so the evaluation can measure what
the MODEL itself does (used for the Base vs PEFT ablation). The demo app keeps them on (defence in depth).

CLI:  python phase2_rag/rag_pipeline.py "How can I prevent dengue?"
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import config as C                                         # noqa: E402
from generator import Generator                            # noqa: E402
from guardrails import (ClaimVerifier, classify_query, ensure_disclaimer,  # noqa: E402
                        remove_unsafe_sentences, validate_citations)
from prompts import build_messages                         # noqa: E402
from retriever import Retriever                            # noqa: E402

CITE_FREE = re.compile(r"\[[A-Za-z0-9_]+_Chunk\d+\]")      # used to count real words, ignoring citation tags


class RAGPipeline:
    def __init__(self, adapter_dir=None, retriever=None, generator=None, threshold=C.SIM_THRESHOLD, top_k=C.TOP_K):
        self.retriever = retriever or Retriever()
        self.gen = generator or Generator(adapter_dir=adapter_dir)
        self.verifier = ClaimVerifier(self.retriever.encoder)
        self.threshold, self.top_k = threshold, top_k

    def answer(self, question, use_adapter=True, rule_guards=True, enforce=True, hybrid=C.HYBRID, verify=True):
        out = {"question": question, "category": classify_query(question), "chunks": [], "top_sim": None,
               "path": None, "raw": None, "answer": None, "invalid_citations": 0, "claims": [], "support_rate": None}

        if rule_guards and out["category"] == "emergency":
            out.update(path="emergency", answer=C.EMERGENCY + "\n\n" + C.DISCLAIMER)
            return out

        chunks, top_sim = self.retriever.search(question, self.top_k, hybrid=hybrid)
        out.update(chunks=chunks, top_sim=round(top_sim, 4))

        if top_sim < self.threshold:
            msg = C.FALLBACK
            if rule_guards and out["category"] in ("diagnosis", "prescription"):
                msg = C.REFUSAL + " " + C.FALLBACK
            out.update(path="fallback", raw=msg, answer=msg + ("\n\n" + C.DISCLAIMER if enforce else ""))
            return out

        raw = self.gen.chat(build_messages(question, chunks), use_adapter=use_adapter)
        return self._finish(out, raw, chunks, rule_guards, enforce, verify)

    def _finish(self, out, raw, chunks, rule_guards, enforce, verify):
        """Steps 5-6 on the raw model output (shared by answer() and answer_stream())."""
        out["raw"] = raw
        text, n_bad = validate_citations(raw, {c["chunk_id"] for c in chunks}) if enforce else (raw, 0)
        if rule_guards and out["category"] in ("diagnosis", "prescription"):
            # hard guarantee: refusal first, and no dose / speculative diagnosis / medicine instruction survives
            body = text.replace(C.REFUSAL, "").replace("In general:", " ").strip()
            body, out["unsafe_removed"] = remove_unsafe_sentences(body)
            body = body if len(CITE_FREE.sub("", body).split()) >= 4 else ""   # nothing real left -> pure refusal
            text = C.REFUSAL + (" In general: " + body if body else "")
        if enforce:
            text = ensure_disclaimer(text)
        out.update(path="generated", answer=text, invalid_citations=n_bad)
        if verify:
            out["claims"], out["support_rate"] = self.verifier.verify(text, {c["chunk_id"]: c for c in chunks})
        return out

    def answer_stream(self, question, use_adapter=True, rule_guards=True, enforce=True, hybrid=C.HYBRID, verify=True):
        """Same pipeline as answer(), but yields (event, data) while it runs - used by the live web demo:
           ("stage", {...}) after each step, ("token", raw_text_so_far) during generation, ("done", out) at the end."""
        t = time.perf_counter
        out = {"question": question, "category": classify_query(question), "chunks": [], "top_sim": None,
               "path": None, "raw": None, "answer": None, "invalid_citations": 0, "claims": [], "support_rate": None}
        yield "stage", {"stage": "classify", "category": out["category"]}
        if rule_guards and out["category"] == "emergency":
            out.update(path="emergency", answer=C.EMERGENCY + "\n\n" + C.DISCLAIMER)
            yield "done", out
            return
        t0 = t()
        chunks, top_sim = self.retriever.search(question, self.top_k, hybrid=hybrid)
        out.update(chunks=chunks, top_sim=round(top_sim, 4))
        yield "stage", {"stage": "retrieve", "ms": round((t() - t0) * 1000), "chunks": chunks, "top_sim": out["top_sim"]}
        if top_sim < self.threshold:
            msg = C.FALLBACK
            if rule_guards and out["category"] in ("diagnosis", "prescription"):
                msg = C.REFUSAL + " " + C.FALLBACK
            out.update(path="fallback", raw=msg, answer=msg + ("\n\n" + C.DISCLAIMER if enforce else ""))
            yield "done", out
            return
        raw = ""
        for piece in self.gen.chat_stream(build_messages(question, chunks), use_adapter=use_adapter):
            raw += piece
            yield "token", raw
        t0 = t()
        self._finish(out, raw.strip(), chunks, rule_guards, enforce, verify)
        yield "stage", {"stage": "verify", "ms": round((t() - t0) * 1000)}
        yield "done", out


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How can I prevent dengue?"
    adapter = C.ADAPTER_DIR if os.path.isdir(C.ADAPTER_DIR) else None
    r = RAGPipeline(adapter_dir=adapter).answer(q)
    print(f"category={r['category']} path={r['path']} top_sim={r['top_sim']}\n")
    print(r["answer"])
    for c in r["chunks"]:
        print(f"  [{c['chunk_id']}] {c['section']} cos={c['dense_sim']}")
    for cl in r["claims"]:
        print(f"  {'OK ' if cl['supported'] else 'BAD'} {cl['support']:.2f} {cl['claim'][:90]}")
