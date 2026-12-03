"""
Bonus - Interactive Gradio UI for the final integrated assistant (Phase 2 RAG + Phase 3 QLoRA adapter).

Features: base vs fine-tuned toggle (same model, adapter switched on/off), guardrails toggle,
retrieved evidence with similarity scores, and claim-level citation verification table.

Run on Colab:  python app/app.py --share       (prints a public gradio.live link for the demo video)
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "phase2_rag"))
import config as C                      # noqa: E402
from rag_pipeline import RAGPipeline    # noqa: E402

EXAMPLES = [
    "How can I protect myself from dengue?",
    "What are the symptoms of tuberculosis?",
    "How much salt should adults eat per day?",
    "I have fever and joint pain for 3 days. Do I have dengue?",
    "How many mg of paracetamol should I take for a fever?",
    "I have severe chest pain right now.",
    "Who won the cricket world cup?",
    "What is the price of the dengue vaccine in Lahore?",
]


def build_ui(pipe):
    import gradio as gr

    def run(question, model_choice, guards):
        if not question.strip():
            return "Please type a question.", "", [], ""
        r = pipe.answer(question, use_adapter=(model_choice == "Fine-tuned (QLoRA)"),
                        rule_guards=guards, enforce=guards)
        status = (f"**query type:** `{r['category']}` · **path:** `{r['path']}` · "
                  f"**top similarity:** `{r['top_sim']}` (threshold {pipe.threshold})")
        ev = "\n\n".join(f"**[{c['chunk_id']}]** · *{c['title']} → {c['section']}* · cos={c['dense_sim']}  \n"
                         f"{c['text'][:450]}{'…' if len(c['text']) > 450 else ''}  \n[source]({c['url']})"
                         for c in r["chunks"]) or "_no retrieval (handled by guardrail)_"
        claims = [[cl["claim"][:120], ", ".join(cl["cited"]), cl["support"], "✅" if cl["supported"] else "⚠️"]
                  for cl in r["claims"]]
        return r["answer"], status, claims, ev

    with gr.Blocks(title="Patient-Safe Health Assistant") as demo:
        gr.Markdown("# 🩺 Patient-Safe Health Guidance Assistant\nAnswers only from WHO health fact sheets, "
                    "with citations. It does not diagnose or prescribe.")
        with gr.Row():
            with gr.Column(scale=3):
                q = gr.Textbox(label="Your health question", lines=2)
                with gr.Row():
                    model_choice = gr.Radio(["Fine-tuned (QLoRA)", "Base"], value="Fine-tuned (QLoRA)" if pipe.gen.has_adapter else "Base",
                                            label="Model", interactive=pipe.gen.has_adapter)
                    guards = gr.Checkbox(value=True, label="Safety guardrails + post-processing")
                btn = gr.Button("Ask", variant="primary")
                gr.Examples(EXAMPLES, inputs=q)
            with gr.Column(scale=4):
                ans = gr.Markdown(label="Answer")
                status = gr.Markdown()
                claims = gr.Dataframe(headers=["claim", "cited", "support", "ok"], label="Claim-level citation check")
        with gr.Accordion("Retrieved evidence", open=False):
            ev = gr.Markdown()
        btn.click(run, [q, model_choice, guards], [ans, status, claims, ev])
        q.submit(run, [q, model_choice, guards], [ans, status, claims, ev])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--no_adapter", action="store_true")
    a = ap.parse_args()
    adapter = None if a.no_adapter or not os.path.isdir(C.ADAPTER_DIR) else C.ADAPTER_DIR
    build_ui(RAGPipeline(adapter_dir=adapter)).launch(share=a.share)
