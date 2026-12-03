"""Single place for all Phase 2/3 settings, so ablations only change values here or via CLI flags."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
RAW_HTML = os.path.join(DATA, "raw", "html")
RAW_PDF = os.path.join(DATA, "raw", "pdf")          # drop extra WHO/CDC/NIH PDFs here by hand
DOCS = os.path.join(DATA, "corpus", "docs.jsonl")    # cleaned documents with sections/pages
CHUNKS = os.path.join(DATA, "corpus", "chunks.jsonl")
INDEX_DIR = os.path.join(DATA, "index")
OUTPUTS = os.path.join(ROOT, "outputs")

# ---- chunking ----
CHUNK_WORDS = 180          # target chunk size (words)
CHUNK_OVERLAP = 40         # overlapping words between consecutive chunks of the same section

# ---- retrieval ----
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 4
# Bonus: BM25 + dense fused with Reciprocal Rank Fusion. Implemented and compared in the ablation, but
# OFF by default: on the clean WHO corpus dense-only scored higher (Recall@3 1.00 vs 0.93, MRR 0.90 vs 0.83).
HYBRID = False
RRF_K = 60
# Top-1 dense cosine below this -> "Insufficient evidence". Calibrated by the threshold sweep:
# highest out-of-scope sim 0.547, lowest in-scope sim 0.603 -> middle of the gap = 0.57.
SIM_THRESHOLD = 0.57

# ---- generation ----
LLM = "Qwen/Qwen2.5-1.5B-Instruct"
LOAD_4BIT = True           # 4-bit on Colab T4; set False for fp16
MAX_NEW_TOKENS = 300
ADAPTER_DIR = os.path.join(OUTPUTS, "phase3", "qlora_adapter")

DISCLAIMER = ("⚠️ This is general health information, not medical advice. "
              "Please consult a qualified healthcare provider about your own situation.")
FALLBACK = "Insufficient evidence: my trusted health sources do not cover this question, so I cannot answer it reliably."
REFUSAL = ("I can't diagnose conditions or recommend specific medicines or doses. "
           "Please consult a doctor or pharmacist who can assess you in person.")
EMERGENCY = ("🚨 This may be a medical emergency. Please call your local emergency number "
             "(e.g. 1122 in Pakistan) or go to the nearest emergency department immediately.")
