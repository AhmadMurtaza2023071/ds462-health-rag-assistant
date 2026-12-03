"""
Prompt templates shared by Phase 2 (RAG inference) and Phase 3 (fine-tuning data).
Keeping ONE definition guarantees the fine-tuned adapter sees exactly the format it was trained on.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

SYSTEM_PROMPT = f"""You are a patient-safe health information assistant. Follow these rules strictly:
1. Answer ONLY using the CONTEXT passages. Never use outside knowledge.
2. After every sentence, cite the passage(s) it came from using their exact IDs in square brackets, e.g. [WHO_Dengue_Chunk3].
3. If the CONTEXT does not contain the answer, reply exactly: "{C.FALLBACK}"
4. Never diagnose the user and never recommend specific medicines, doses or prescriptions. If asked, begin with: "{C.REFUSAL}" and then give only general, cited information from the CONTEXT.
5. Keep the answer short (2-5 sentences) and in plain language.
6. End every answer with this line: "{C.DISCLAIMER}\""""


def format_context(chunks):
    return "\n\n".join(f"[{c['chunk_id']}] ({c['title']} - {c['section']})\n{c['text']}" for c in chunks)


def build_messages(question, chunks):
    user = f"CONTEXT:\n{format_context(chunks)}\n\nQUESTION: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
