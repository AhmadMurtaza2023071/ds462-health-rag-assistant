"""
Phase 2.1b - Section-aware chunking with overlap, preserving metadata.

Strategy
  1. Never let a chunk cross a section boundary (a "Symptoms" chunk never mixes with "Treatment").
  2. Inside a section, pack whole sentences until ~CHUNK_WORDS words.
  3. Start the next chunk with the last ~CHUNK_OVERLAP words of sentences from the previous one,
     so a fact split across a boundary is still fully contained in at least one chunk.
  4. The section title is prepended to the embedded text ("Dengue - Prevention: ...") which helps
     retrieval for questions like "how to prevent dengue".

Each chunk: {"chunk_id": "WHO_Dengue_Chunk4", "doc_id", "title", "section", "page", "url", "text", "embed_text"}

Run:  python phase2_rag/chunking.py [--chunk_words 180 --overlap 40]
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402


def split_sentences(text):
    # split on sentence end or on bullet-line boundaries
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_section(sentences, chunk_words, overlap):
    chunks, cur, cur_len = [], [], 0
    for s in sentences:
        n = len(s.split())
        if cur and cur_len + n > chunk_words:
            chunks.append(cur)
            # carry over trailing sentences up to `overlap` words
            carry, carry_len = [], 0
            for prev in reversed(cur):
                if carry_len + len(prev.split()) > overlap:
                    break
                carry.insert(0, prev); carry_len += len(prev.split())
            cur, cur_len = carry, carry_len
        cur.append(s); cur_len += n
    if cur and (not chunks or cur_len > overlap):   # skip a tail that is only overlap
        chunks.append(cur)
    return [" ".join(c) for c in chunks]


def build_chunks(docs, chunk_words=C.CHUNK_WORDS, overlap=C.CHUNK_OVERLAP):
    out = []
    for d in docs:
        k = 0
        short_title = re.sub(r"\s*\(.*?\)", "", d["title"]).strip()
        for sec in d["sections"]:
            for text in chunk_section(split_sentences(sec["text"]), chunk_words, overlap):
                if len(text.split()) < 12:
                    continue
                k += 1
                out.append({
                    "chunk_id": f"{d['doc_id']}_Chunk{k}",
                    "doc_id": d["doc_id"], "title": d["title"], "section": sec["section"],
                    "page": sec["page"], "url": d["url"], "text": text,
                    "embed_text": f"{short_title} - {sec['section']}: {text}",
                })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk_words", type=int, default=C.CHUNK_WORDS)
    ap.add_argument("--overlap", type=int, default=C.CHUNK_OVERLAP)
    ap.add_argument("--out", default=C.CHUNKS)
    args = ap.parse_args()
    docs = [json.loads(l) for l in open(C.DOCS, encoding="utf-8")]
    chunks = build_chunks(docs, args.chunk_words, args.overlap)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    lens = [len(c["text"].split()) for c in chunks]
    print(f"{len(docs)} docs -> {len(chunks)} chunks | words/chunk avg {sum(lens) / len(lens):.0f}, "
          f"min {min(lens)}, max {max(lens)} -> {args.out}")


if __name__ == "__main__":
    main()
