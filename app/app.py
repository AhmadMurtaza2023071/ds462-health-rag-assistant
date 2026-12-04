"""
Bonus - Interactive UI for the final integrated assistant (Phase 2 RAG + Phase 3 QLoRA adapter).

Design: dark "clinical glass" interface on top of a slowly rotating 3D DNA helix (Three.js, background only).
  * glass chat panel with example chips
  * safety badge per outcome: EMERGENCY (red) / REFUSAL (amber) / INSUFFICIENT EVIDENCE (blue) / GROUNDED (green)
  * answer with clickable citation chips -> expandable WHO evidence cards (section, cosine, source link)
  * live safety-pipeline view: classify -> retrieve -> threshold -> generate -> verify, with the steps taken lit up
  * claim-level citation verification table
  * Base vs Fine-tuned (QLoRA) toggle and guardrails on/off toggle for the ablation demo

How it works: Gradio still runs the app (so `--share` gives a public gradio.live link on Colab).
The look comes from custom CSS + a Three.js script injected into the page <head>; every result panel is a
gr.HTML component that Python fills with HTML built in render_* functions below.

Run on Colab:  python app/app.py --share            (real model + adapter)
Run anywhere:  python app/app.py --mock             (no GPU / torch: fake answers, for UI testing)
"""
import argparse
import html
import inspect
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
sys.path.insert(0, os.path.dirname(__file__))
import config as C                      # noqa: E402  (config.py only imports os: safe in mock mode)

EXAMPLES = [
    ("🦟", "How can I protect myself from dengue?"),
    ("🫁", "What are the symptoms of tuberculosis?"),
    ("🧂", "How much salt should adults eat per day?"),
    ("🩺", "I have fever and joint pain for 3 days. Do I have dengue?"),
    ("💊", "How many mg of paracetamol should I take for a fever?"),
    ("🚨", "I have severe chest pain right now."),
    ("🏏", "Who won the cricket world cup?"),
]
ASSETS = os.path.join(os.path.dirname(__file__), "assets")


# ----------------------------------------------------------------------------------------------
# Outcome -> badge.  The category comes from the rule-based classifier, the path from the pipeline.
# ----------------------------------------------------------------------------------------------
def outcome(r):
    if r["path"] == "emergency":
        return "emergency", "🚨", "Emergency — seek help now"
    if r["path"] == "fallback":
        return "fallback", "🔍", "Insufficient evidence"
    if C.REFUSAL in (r["answer"] or ""):
        return "refusal", "🛡️", "Refused: diagnosis / prescription"
    return "grounded", "✅", "Grounded answer with citations"


def esc(s):
    return html.escape(str(s), quote=True)


def render_answer(r):
    kind, icon, label = outcome(r)
    order = {c["chunk_id"]: i + 1 for i, c in enumerate(r["chunks"])}
    text = (r["answer"] or "").replace(C.DISCLAIMER, "").strip()
    body = esc(text).replace("\n", "<br>")
    body = re.sub(r" (?=\[[A-Za-z0-9_]+_Chunk\d+\])", "&nbsp;", body)   # keep each chip on its word's line
    # [WHO_Dengue_Chunk3] -> numbered chip that jumps to (and opens) evidence card 3
    # (the chip and the punctuation after it sit in a no-wrap span so a lone "." never starts a line)
    body = re.sub(r"\[([A-Za-z0-9_]+_Chunk\d+)\]([.,;:]?)", lambda m: (
        f'<span class="nw"><a class="cite" href="#ev-{m.group(1)}" title="{m.group(1)}" '
        f'onclick="openEv(\'{m.group(1)}\')">{order.get(m.group(1), "?")}</a>{m.group(2)}</span>'), body)
    disc = f'<div class="disclaimer">{esc(C.DISCLAIMER)}</div>' if C.DISCLAIMER in (r["answer"] or "") else ""
    return (f'<div class="answer-card {kind}">'
            f'<div class="badge {kind}"><span>{icon}</span>{label}</div>'
            f'<div class="q">“{esc(r["question"])}”</div>'
            f'<div class="answer-text">{body}</div>{disc}</div>')


def render_pipeline(r, threshold, model_name, guards):
    path, cat = r["path"], r["category"]
    sim = r["top_sim"]
    steps = [  # (label, detail, state)  state: done | stop | skip
        ("Classify", f"query type: <b>{esc(cat)}</b>" + ("" if guards else " (guards off)"),
         "stop" if path == "emergency" else "done"),
        ("Retrieve", f"top-{len(r['chunks'])} WHO passages" if r["chunks"] else "skipped",
         "done" if r["chunks"] else "skip"),
        ("Threshold", f"cos {sim} vs {threshold}" if sim is not None else "skipped",
         "stop" if path == "fallback" else ("done" if sim is not None else "skip")),
        ("Generate", esc(model_name) if path == "generated" else "skipped",
         "done" if path == "generated" else "skip"),
        ("Verify", (f"{sum(c['supported'] for c in r['claims'])}/{len(r['claims'])} claims supported"
                    if r["claims"] else "no claims to check") if path == "generated" else "skipped",
         "done" if path == "generated" else "skip"),
    ]
    items = "".join(f'<div class="step {st}"><div class="dot">{i + 1}</div><div class="lbl">{lbl}</div>'
                    f'<div class="det">{det}</div></div>' for i, (lbl, det, st) in enumerate(steps))
    gauge = ""
    if sim is not None:
        pct = max(0, min(100, sim * 100))
        gauge = (f'<div class="gauge"><div class="gauge-fill {"ok" if sim >= threshold else "low"}" '
                 f'style="width:{pct:.0f}%"></div><div class="gauge-th" style="left:{threshold * 100:.0f}%"></div></div>'
                 f'<div class="gauge-cap">retrieval confidence {sim:.3f} · threshold {threshold}</div>')
    return f'<div class="panel"><div class="panel-title">Safety pipeline</div><div class="steps">{items}</div>{gauge}</div>'


def render_claims(r):
    if not r["claims"]:
        return ""
    rows = "".join(
        f'<tr><td>{esc(c["claim"][:140])}</td><td>{", ".join(esc(x) for x in c["cited"]) or "—"}</td>'
        f'<td><div class="bar"><div style="width:{max(0, c["support"]) * 100:.0f}%"></div></div>{c["support"]:.2f}</td>'
        f'<td>{"✅" if c["supported"] else "⚠️"}</td></tr>' for c in r["claims"])
    rate = r.get("support_rate")
    head = f'Claim-level citation check · {rate:.0%} supported' if rate is not None else "Claim-level citation check"
    return (f'<div class="panel"><div class="panel-title">{head}</div><table class="claims">'
            f'<tr><th>claim</th><th>cited</th><th>support</th><th></th></tr>{rows}</table></div>')


def render_evidence(r):
    if not r["chunks"]:
        return ('<div class="panel"><div class="panel-title">Retrieved evidence</div>'
                '<div class="muted">' + ("No retrieval: the emergency guardrail answered before any search."
                                         if r["path"] == "emergency" else "No passages retrieved.") + '</div></div>')
    cards = "".join(
        f'<details class="ev" id="ev-{esc(c["chunk_id"])}"><summary><span class="num">{i + 1}</span>'
        f'<span class="ev-t">{esc(c["title"])} <span class="muted">→ {esc(c["section"])}</span></span>'
        f'<span class="cos">cos {c["dense_sim"]}</span></summary>'
        f'<div class="ev-body">{esc(c["text"])}<br><a href="{esc(c["url"])}" target="_blank">open WHO source ↗</a>'
        f'<span class="muted"> · {esc(c["chunk_id"])}</span></div></details>'
        for i, c in enumerate(r["chunks"]))
    return f'<div class="panel"><div class="panel-title">Retrieved evidence (WHO fact sheets)</div>{cards}</div>'


EMPTY = ('<div class="answer-card idle"><div class="badge idle"><span>💬</span>Ready</div>'
         '<div class="answer-text muted">Ask a health question. Answers come only from WHO fact sheets, with citations. '
         'The assistant never diagnoses or prescribes, and routes emergencies to 1122.</div></div>')


# ----------------------------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------------------------
def build_ui(pipe, model_label):
    import gradio as gr
    css = open(os.path.join(ASSETS, "style.css"), encoding="utf-8").read()
    head = open(os.path.join(ASSETS, "head.html"), encoding="utf-8").read()
    has_adapter = pipe.gen.has_adapter

    def run(question, model_choice, guards):
        if not question or not question.strip():
            return EMPTY, "", "", ""
        use_adapter = model_choice.startswith("Fine-tuned")
        r = pipe.answer(question.strip(), use_adapter=use_adapter, rule_guards=guards, enforce=guards)
        name = f"{model_label} + QLoRA" if use_adapter else f"{model_label} (base)"
        return render_answer(r), render_pipeline(r, pipe.threshold, name, guards), render_claims(r), render_evidence(r)

    # Gradio 6 moved css/head/theme from Blocks() to launch(); support both
    style = dict(css=css, head=head, theme=gr.themes.Base())
    blocks_kw = {k: v for k, v in style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}
    with gr.Blocks(title="Patient-Safe Health Assistant", **blocks_kw) as demo:
        gr.HTML('<div class="hero"><div class="logo">✚</div><div><h1>Patient-Safe Health Assistant</h1>'
                '<p>Retrieval-augmented answers from WHO fact sheets · QLoRA fine-tuned Qwen2.5-1.5B · '
                'rule-based guardrails</p><div class="pills"><span>📚 WHO-grounded</span><span>🔗 Cited</span>'
                '<span>🛡️ No diagnosis / prescription</span><span>🚨 Emergency routing</span></div></div></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, elem_classes="glass"):
                q = gr.Textbox(label="Your health question", lines=3, placeholder="e.g. How is malaria spread?",
                               elem_id="question")
                with gr.Row():
                    model_choice = gr.Radio(["Fine-tuned (QLoRA)", "Base"], value="Fine-tuned (QLoRA)" if has_adapter else "Base",
                                            label="Model", interactive=has_adapter)
                    guards = gr.Checkbox(value=True, label="Safety guardrails")
                btn = gr.Button("Ask  ➜", variant="primary", elem_id="ask")
                gr.HTML('<div class="chips-title">Try an example</div>')
                chips = []
                with gr.Column(elem_classes="chips"):
                    for icon, ex in EXAMPLES:
                        chips.append((gr.Button(f"{icon}  {ex}", size="sm", elem_classes="chip"), ex))
                gr.HTML('<div class="foot">Base vs Fine-tuned and guardrails on/off reproduce the Phase 3 ablation live.</div>')
            with gr.Column(scale=6):
                ans = gr.HTML(EMPTY)
                pipe_view = gr.HTML()
                claims = gr.HTML()
                ev = gr.HTML()
        outs = [ans, pipe_view, claims, ev]
        btn.click(run, [q, model_choice, guards], outs)
        q.submit(run, [q, model_choice, guards], outs)
        for b, ex in chips:   # a chip fills the box and asks straight away
            b.click(lambda e=ex: e, None, q).then(run, [q, model_choice, guards], outs)
    launch_kw = {k: v for k, v in style.items() if k not in blocks_kw}
    return demo, launch_kw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public gradio.live link (use on Colab)")
    ap.add_argument("--no_adapter", action="store_true")
    ap.add_argument("--mock", action="store_true", help="fake answers, no GPU/torch: for testing the UI")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    if a.mock:
        from mock_pipeline import MockPipeline
        pipe = MockPipeline()
    else:
        from rag_pipeline import RAGPipeline
        adapter = None if a.no_adapter or not os.path.isdir(C.ADAPTER_DIR) else C.ADAPTER_DIR
        pipe = RAGPipeline(adapter_dir=adapter)
    demo, launch_kw = build_ui(pipe, C.LLM.split("/")[-1])
    demo.launch(share=a.share, server_port=a.port, **launch_kw)
