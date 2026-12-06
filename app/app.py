"""
Bonus - AEGIS: interactive web UI for the final integrated assistant (Phase 2 RAG + Phase 3 QLoRA adapter).

How it works
  * Gradio is used only as the server + public tunnel (`--share` gives a gradio.live link on Colab).
    It exposes ONE hidden API endpoint, "/ask", which runs the RAG pipeline and returns JSON.
  * The visible interface is our own HTML/CSS/JS (app/web/): a Three.js particle "safety core" that reacts
    to the cursor, an ECG strip, a live safety-pipeline view, citation chips, orbiting evidence nodes, and
    Base/QLoRA + guardrails toggles. It is injected into the page <head> and calls "/ask" with @gradio/client.

Run on Colab:  python app/app.py --share            (real model + adapter, fp16 + merged LoRA, streamed)
Run anywhere:  python app/app.py --mock             (no GPU / torch: canned answers, for UI testing)
Local dev without Gradio:  python app/dev_server.py (same UI + mock backend, plain Python stdlib)
"""
import argparse
import inspect
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEB = os.path.join(os.path.dirname(__file__), "web")
sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
sys.path.insert(0, os.path.dirname(__file__))
import config as C                                   # noqa: E402  (config.py only imports os)
from payload import corpus_stats, stream_events, to_json   # noqa: E402

THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.149.0/build/three.min.js"


def page_head(pipe, mode="gradio"):
    """Everything the browser needs, inlined: config, CSS, Three.js, the 3D core and the UI script."""
    docs, chunks = corpus_stats(ROOT)
    cfg = {"mode": mode, "has_adapter": bool(pipe.gen.has_adapter), "threshold": float(pipe.threshold),
           "model": C.LLM.split("/")[-1], "docs": docs, "chunks": chunks,
           "device": getattr(pipe.gen, "device_name", "GPU")}
    read = lambda f: open(os.path.join(WEB, f), encoding="utf-8").read()     # noqa: E731
    return (f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<script>window.APP_CONFIG = {json.dumps(cfg)};</script>"
            f"<style>{read('style.css')}</style>"
            f'<script src="{THREE_URL}"></script>'
            f"<script>{read('core.js')}</script><script>{read('ui.js')}</script>")


def build_ui(pipe):
    import gradio as gr
    label = C.LLM.split("/")[-1]

    def ask(question, model_choice, guards):
        # a generator: Gradio streams every yielded JSON event to the browser (live pipeline + tokens)
        for ev in stream_events(pipe, question or "", model_choice, guards, label):
            yield to_json(ev)

    head = page_head(pipe)
    # Gradio 6 moved `head`/`css` from Blocks() to launch(); support both
    blocks_kw = {"head": head} if "head" in inspect.signature(gr.Blocks.__init__).parameters else {}
    with gr.Blocks(title="AEGIS · Patient-Safe Health Assistant", **blocks_kw) as demo:
        # hidden API surface used by the custom UI (the Gradio layout itself is hidden by our CSS)
        q = gr.Textbox(label="question")
        m = gr.Textbox(label="model", value="Fine-tuned (QLoRA)")
        g = gr.Checkbox(label="guards", value=True)
        out = gr.Textbox(label="json")
        gr.Button("ask").click(ask, [q, m, g], out, api_name="ask", show_progress="hidden")
    launch_kw = {} if blocks_kw else {"head": head}
    return demo, launch_kw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public gradio.live link (use on Colab)")
    ap.add_argument("--no_adapter", action="store_true")
    ap.add_argument("--mock", action="store_true", help="canned answers, no GPU/torch: for testing the UI")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--eval_4bit", action="store_true",
                    help="load the model in 4-bit exactly like the evaluation (slower). Default: fp16 + merged LoRA = fast")
    a = ap.parse_args()
    if a.mock:
        from mock_pipeline import MockPipeline
        pipe = MockPipeline()
    else:
        from generator import Generator
        from rag_pipeline import RAGPipeline
        adapter = None if a.no_adapter or not os.path.isdir(C.ADAPTER_DIR) else C.ADAPTER_DIR
        pipe = RAGPipeline(generator=Generator(adapter_dir=adapter, load_4bit=a.eval_4bit))
        print("warming up the model (first answer is then fast) ...", flush=True)
        for _ in pipe.answer_stream("How can I prevent dengue?"):
            pass
    demo, launch_kw = build_ui(pipe)
    demo.queue().launch(share=a.share, server_port=a.port, show_error=True, **launch_kw)
