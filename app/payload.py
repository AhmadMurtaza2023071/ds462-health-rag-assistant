"""Shared by app.py (Gradio) and dev_server.py: run the pipeline and turn the result into plain JSON for the web UI."""
import json
import time


def answer_payload(pipe, question, model_choice, guards, model_label):
    use_adapter = str(model_choice).lower().startswith(("fine", "qlora")) and pipe.gen.has_adapter
    guards = bool(guards) and str(guards).lower() != "false"
    t0 = time.time()
    r = pipe.answer(question.strip()[:400], use_adapter=use_adapter, rule_guards=guards, enforce=guards)
    out = {
        "question": r["question"], "category": r["category"], "path": r["path"],
        "top_sim": None if r["top_sim"] is None else float(r["top_sim"]),
        "answer": r["answer"] or "", "threshold": float(pipe.threshold),
        "chunks": [{k: c.get(k) for k in ("chunk_id", "title", "section", "dense_sim", "text", "url")} for c in r["chunks"]],
        "claims": [{"claim": c["claim"], "cited": list(c["cited"]), "support": float(c["support"]),
                    "supported": bool(c["supported"])} for c in r["claims"]],
        "support_rate": None if r.get("support_rate") is None else float(r["support_rate"]),
        "use_adapter": use_adapter, "guards": guards,
        "model_label": f"{model_label} + QLoRA" if use_adapter else f"{model_label} (base)",
        "latency": round(time.time() - t0, 1),
    }
    return json.dumps(out, ensure_ascii=False, default=float)   # default=float handles numpy floats


def corpus_stats(root):
    """(number of documents, number of chunks) for the boot screen; zeros if the corpus is not built."""
    import os
    try:
        chunks = [json.loads(l) for l in open(os.path.join(root, "data", "corpus", "chunks.jsonl"), encoding="utf-8")]
        return len({c["chunk_id"].rsplit("_Chunk", 1)[0] for c in chunks}), len(chunks)
    except OSError:
        return 0, 0
