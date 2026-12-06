"""
Shared by app.py (Gradio) and dev_server.py: run the pipeline and turn it into plain JSON events for the web UI.

stream_events() yields, in order:
  {"type": "stage", "stage": "classify", "category": ...}
  {"type": "stage", "stage": "retrieve", "chunks": [...], "top_sim": ..., "ms": ...}     (skipped for emergencies)
  {"type": "token", "text": answer_so_far | null, "n": tokens, "tps": tokens/s}       (many, throttled)
  {"type": "stage", "stage": "verify", "ms": ...}
  {"type": "done", ...full result...}
Safety: for diagnosis / prescription questions (with guardrails ON) the raw draft is NOT streamed ("text": null),
because the guardrails rewrite it afterwards (refusal first, unsafe sentences removed). The user only ever sees
the final, checked text.
"""
import json
import time

CHUNK_KEYS = ("chunk_id", "title", "section", "dense_sim", "text", "url")


def _opts(pipe, model_choice, guards):
    use_adapter = str(model_choice).lower().startswith(("fine", "qlora")) and pipe.gen.has_adapter
    guards = bool(guards) and str(guards).lower() != "false"
    return use_adapter, guards


def _chunks(chunks):
    return [{k: c.get(k) for k in CHUNK_KEYS} for c in chunks]


def _count(pipe, text):
    f = getattr(pipe.gen, "count_tokens", None)
    return f(text) if f else int(len(text.split()) * 1.3)


def _final(r, pipe, use_adapter, guards, model_label, t0, timings, ntok, tps):
    abstained = r["path"] == "generated" and (r["answer"] or "").lower().startswith("insufficient evidence")
    if abstained:                     # the model itself said the passages do not answer it: nothing to verify
        r = dict(r, claims=[], support_rate=None)
    return {
        "type": "done",
        "question": r["question"], "category": r["category"], "path": r["path"],
        "top_sim": None if r["top_sim"] is None else float(r["top_sim"]),
        "answer": r["answer"] or "", "threshold": float(pipe.threshold),
        "chunks": _chunks(r["chunks"]),
        "claims": [{"claim": c["claim"], "cited": list(c["cited"]), "support": float(c["support"]),
                    "supported": bool(c["supported"])} for c in r["claims"]],
        "support_rate": None if r.get("support_rate") is None else float(r["support_rate"]),
        "use_adapter": use_adapter, "guards": guards,
        "model_label": f"{model_label} + QLoRA" if use_adapter else f"{model_label} (base)",
        "latency": round(time.time() - t0, 2), "timings": timings, "tokens": ntok, "tps": tps,
        "abstained": abstained, "device": getattr(pipe.gen, "device_name", "GPU"),
    }


def stream_events(pipe, question, model_choice, guards, model_label, min_interval=0.06):
    use_adapter, guards = _opts(pipe, model_choice, guards)
    t0 = time.time()
    timings, masked, gen_t0, last, ntok, tps = {}, False, None, 0.0, 0, None
    for ev, data in pipe.answer_stream(question.strip()[:400], use_adapter=use_adapter, rule_guards=guards, enforce=guards):
        now = time.time()
        if ev == "stage" and data["stage"] == "classify":
            masked = guards and data["category"] in ("diagnosis", "prescription")
            timings["classify"] = round((now - t0) * 1000)
            yield {"type": "stage", "stage": "classify", "category": data["category"], "masked": masked}
        elif ev == "stage" and data["stage"] == "retrieve":
            timings["retrieve"] = data["ms"]
            yield {"type": "stage", "stage": "retrieve", "ms": data["ms"], "top_sim": float(data["top_sim"]),
                   "chunks": _chunks(data["chunks"])}
        elif ev == "token":
            if gen_t0 is None:
                gen_t0 = now
                timings["first_token"] = round((now - t0) * 1000)
            if now - last < min_interval:
                continue
            last = now
            ntok = _count(pipe, data)
            tps = round(ntok / max(now - gen_t0, 1e-3), 1) if ntok > 1 else None
            yield {"type": "token", "text": None if masked else data, "n": ntok, "tps": tps}
        elif ev == "stage" and data["stage"] == "verify":
            if gen_t0 is not None:
                timings["generate"] = round((now - gen_t0) * 1000 - data["ms"])
            timings["verify"] = data["ms"]
            yield {"type": "stage", "stage": "verify", "ms": data["ms"]}
        elif ev == "done":
            if data.get("raw") and data["path"] == "generated":
                ntok = _count(pipe, data["raw"])
                gen_s = timings.get("generate", 0) / 1000
                tps = round(ntok / gen_s, 1) if gen_s > 0 else tps
            yield _final(data, pipe, use_adapter, guards, model_label, t0, timings, ntok, tps)


def to_json(ev):
    return json.dumps(ev, ensure_ascii=False, default=float)   # default=float handles numpy floats


def answer_payload(pipe, question, model_choice, guards, model_label):
    """Non-streaming: just the final result as a JSON string."""
    final = None
    for ev in stream_events(pipe, question, model_choice, guards, model_label):
        final = ev
    return to_json(final)


def corpus_stats(root):
    """(number of documents, number of chunks) for the boot screen; zeros if the corpus is not built."""
    import os
    try:
        chunks = [json.loads(l) for l in open(os.path.join(root, "data", "corpus", "chunks.jsonl"), encoding="utf-8")]
        return len({c["chunk_id"].rsplit("_Chunk", 1)[0] for c in chunks}), len(chunks)
    except OSError:
        return 0, 0
