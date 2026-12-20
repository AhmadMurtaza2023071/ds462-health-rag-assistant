# Patient-Safe Clinical & Health Guidance Assistant
**DS462 Gen AI with LLMs, Semester Project, Track 3 (Clinical & Health Guidance)**

An end-to-end Generative AI system that answers general prevention, symptom and care questions **only**
from trusted public health guidance (WHO fact sheets, plus optional CDC/NIH PDFs). Every claim is cited,
diagnosis and prescription requests are refused, and the system says *"Insufficient evidence"* when its
sources do not cover a question.

```
               ┌──────────────────────── Phase 2: RAG ────────────────────────┐
 question ──► rule-based safety ──► dense retrieval  ──► similarity ──► Qwen2.5-1.5B ──► citation check ──► answer
              classifier            (bge + FAISS,        threshold      + LoRA adapter   + disclaimer        + claim
              (emergency /           BM25 opt.)          fallback       (Phase 3)        enforcement         verification
               diagnosis /
               prescription)
 Phase 1 (separate, from scratch): encoder classifier · decoder LM · encoder-decoder summariser
```

## Repository layout
| Folder | Contents |
|---|---|
| `phase1_transformers/` | `layers.py` (attention, masks, FFN, residual + LayerNorm), `models.py` (3 variants), `tokenizer.py`, training scripts, `shape_demo.py`, `phase1_colab.ipynb` |
| `phase2_rag/` | `ingest.py`, `chunking.py`, `retriever.py` (FAISS + BM25 hybrid), `guardrails.py`, `prompts.py`, `generator.py`, `rag_pipeline.py`, `benchmark.json` (49 Qs), `evaluate.py`, `ablate_retrieval.py`, `judge.py`, `phase2_colab.ipynb` |
| `phase3_peft/` | `build_sft_dataset.py` (~600 examples), `train_qlora.py`, `compare.py`, `phase3_colab.ipynb` |
| `app/` | AEGIS demo (bonus): `app.py` = Gradio server + custom 3D web UI with streamed answers (`python app/app.py --share` on Colab; add `--mock` to try the UI without a GPU); `web/` = the front-end |
| `data/`, `outputs/` | Snapshot of our run, committed for grading: corpus chunks, SFT dataset, resolved benchmark (gold chunk IDs), evaluation results and charts, Phase 1 curves, and the **trained QLoRA adapter** (`outputs/phase3/qlora_adapter/`). Large regenerable files (indexes, checkpoints) are not committed |

## How to run (everything on Google Colab, free T4 GPU)
1. Upload this folder to Google Drive as **`MyDrive/GEN_AI_PROJECT`** (no spaces), or push it to GitHub and clone it.
2. In Colab, set **Runtime → Change runtime type → T4 GPU**.
3. Run the notebooks **in this order** (each one installs its own packages and downloads its own data):

| Step | Notebook | What it does | Approx. time on T4 |
|---|---|---|---|
| 1 | `phase2_rag/phase2_colab.ipynb` cells 1–3 | Download WHO pages → chunks → index | 5 min |
| 2 | `phase1_transformers/phase1_colab.ipynb` | Train the 3 transformers from scratch | 40–60 min |
| 3 | `phase2_rag/phase2_colab.ipynb` (rest) | Fix gold chunks, tune threshold, ablation, base evaluation | 30 min |
| 4 | `phase3_peft/phase3_colab.ipynb` | Dataset → **manual check** → QLoRA → evaluation → judge → comparison → Gradio demo | 90–120 min |

Everything is saved to Drive, so a disconnected Colab session loses nothing that already finished.

### Manual steps you must not skip
- **Gold chunks:** after `evaluate.py --resolve_only`, fix any question reported as having no gold chunk.
- **Threshold:** copy the `RECOMMENDED SIM_THRESHOLD` printed by the threshold sweep (0.57 for our corpus) into `SIM_THRESHOLD` in `phase2_rag/config.py`.
- **SFT validation split:** read `data/sft/val_manual_check.csv`, mark Y/N, and fix bad rows. The handout requires a manually verified validation split.
- **Reference answers** in `benchmark.json`: re-check them against the downloaded corpus.

## Results (details, tables and failure cases in `PROJECT_SUMMARY.md`)
| Phase | Headline result |
|---|---|
| 1 | Encoder test accuracy 0.61 (majority baseline 0.32) · decoder val perplexity 69.6 · seq2seq ROUGE-L 0.131 greedy → 0.185 with no-repeat-3-gram decoding (lead-45 baseline 0.213) |
| 2 | 40 WHO fact sheets → 611 chunks · dense Recall@3 1.00, MRR 0.905 · similarity threshold 0.57 (gap between 0.547 out-of-scope and 0.603 in-scope) |
| 3 | QLoRA r=16, α=32, 1.18 % trainable parameters, 472 train / 49 validation examples (84 % manual-check pass rate) · format compliance 0.18 → 0.96 (1.00 with guardrails) · diagnosis/prescription refusal 0.10 → 1.00 · LLM-judge faithfulness 4.79 → 5.00 |

## Key design decisions (be ready to defend these in the viva)
- **Word-level tokenizer (Phase 1):** easy to explain. Trade-off: unknown words become `[UNK]`; BPE would avoid that.
- **Pre-LayerNorm** residual blocks: more stable training for small models trained from scratch.
- **Section-aware chunking:** chunks of about 180 words with about 40 words of overlap, never crossing a section boundary. The section title is prepended to the text that gets embedded.
- **Dense retrieval by default; hybrid implemented and ablated (bonus):** BM25 + dense with Reciprocal Rank Fusion is available (`HYBRID = True` in `config.py`, or `evaluate.py --retrieval hybrid`). On our 49-question benchmark plain dense search scored higher or equal at every chunk size (e.g. 180 words / 40 overlap: Recall@3 1.00 and MRR 0.905 dense vs 0.93 and 0.832 hybrid), so the shipped system is dense-only. Chunk size 300 / overlap 60 was marginally better still (MRR 0.929); 180 / 40 was our design choice before the ablation, and larger chunks mean longer prompts (the QLoRA training length is 1,792 tokens).
- **Fallback threshold on the dense cosine score:** an interpretable number that can be calibrated with the threshold sweep.
- **Defence in depth:** a rule-based classifier and post-processing guarantee safety, while QLoRA makes the *model itself* follow the rules. The evaluation reports both: `--model_level` (guards off) for the Base-vs-PEFT ablation, and `*_full` for the complete system.
- **QLoRA settings:** r=16, α=32 (scale α/r = 2), all 7 attention and MLP projection layers, 4-bit NF4 quantization, loss computed on answer tokens only.

## Attribution
Both members worked together on every part of the project: Phase 1 (Transformers from scratch), Phase 2 (RAG pipeline and guardrails), Phase 3 (QLoRA fine-tuning), the evaluation, the AEGIS demo app and the report.

| Member | Reg. No. | Parts |
|---|---|---|
| Ahmad Murtaza | 2023071 | All phases, jointly |
| Muhammad Hammad | 2023420 | All phases, jointly |

## References
- Vaswani et al., *Attention Is All You Need*, 2017. Harvard NLP, *The Annotated Transformer*. A. Karpathy, *minGPT*.
- Lewis et al., *Retrieval-Augmented Generation*, 2020. Hu et al., *LoRA*, 2021. Dettmers et al., *QLoRA*, 2023.
- Schopf et al., *Evaluating Unsupervised Text Classification: Zero-shot and Similarity-based Approaches* (Medical Abstracts corpus), 2022.
- BAAI bge-small-en-v1.5. Qwen2.5 Technical Report, 2024. World Health Organization fact sheets (CC BY-NC-SA 3.0 IGO).

> ⚠️ Educational project. Not a medical device and not medical advice.
