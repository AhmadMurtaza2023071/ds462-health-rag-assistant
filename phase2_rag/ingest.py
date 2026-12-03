"""
Phase 2.1a - Ingestion: download + parse + clean health documents into structured sections.

Two input types:
  * HTML fact sheets listed in sources.json  (sections = <h2>/<h3> headings, page = 1)
  * PDFs dropped into data/raw/pdf/           (sections = detected by font size, real page numbers)

Output: data/corpus/docs.jsonl, one line per document:
  {"doc_id", "title", "source", "url", "sections": [{"section", "page", "text"}, ...]}

Run:  python phase2_rag/ingest.py
"""
import json
import os
import re
import statistics
import sys
import time
from collections import Counter

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
SKIP_SECTIONS = {"references", "related", "related links", "more information", "see also", "fact sheets",
                 "related health topics", "multimedia", "news", "events", "publications"}


# --------------------------------------------------------------------------------------
# Cleaning helpers (handle noisy text: WP5 real-world ambiguity)
# --------------------------------------------------------------------------------------
def clean_text(t: str) -> str:
    t = t.replace(" ", " ").replace("­", "")             # nbsp, soft hyphen
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)                         # join words hyphenated across lines
    t = re.sub(r"\[\d+(?:[,–-]\d+)*\]", "", t)                 # remove numeric reference markers [1], [2-4]
    t = re.sub(r"https?://\S+", "", t)                             # strip raw URLs
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    return t.strip()


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------
def fetch(url, path):
    if os.path.exists(path):                       # cache: reproducible re-runs, no repeat downloads
        return open(path, encoding="utf-8").read()
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    open(path, "w", encoding="utf-8").write(r.text)
    time.sleep(1.0)                                # be polite to the server
    return r.text


def parse_html(html, doc_id, url):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    title = (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else doc_id)
    root = soup.find("article") or soup.find("main") or soup.body
    sections, current, buf = [], "Overview", []

    def flush():
        text = clean_text("\n".join(buf))
        if len(text.split()) >= 15 and current.lower() not in SKIP_SECTIONS:
            sections.append({"section": current, "page": 1, "text": text})

    for el in root.find_all(["h2", "h3", "p", "li"]):
        txt = el.get_text(" ", strip=True)
        if not txt:
            continue
        if el.name in ("h2", "h3"):
            flush(); buf = []
            current = txt[:80]
        elif el.name == "li" and el.find_parent(["nav", "footer"]):
            continue
        elif el.name == "p" and el.find_parent("li"):     # text already captured by the parent <li>
            continue
        else:
            buf.append(("- " if el.name == "li" else "") + txt)
    flush()
    return {"doc_id": doc_id, "title": title, "source": "WHO" if "who.int" in url else "web", "url": url, "sections": sections}


# --------------------------------------------------------------------------------------
# PDF (PyMuPDF): detect headings by font size, keep page numbers
# --------------------------------------------------------------------------------------
def parse_pdf(path):
    import fitz  # PyMuPDF
    doc = fitz.open(path)
    lines = []                                     # (page, text, max_font_size)
    for pno, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text:
                    lines.append((pno, text, max(s["size"] for s in line["spans"])))
    if not lines:
        return None
    body_size = statistics.median(s for _, _, s in lines)
    # running headers/footers repeat on many pages -> drop lines seen on > 30% of pages
    freq = Counter(t for _, t, _ in lines)
    repeated = {t for t, c in freq.items() if c > max(3, 0.3 * len(doc))}

    sections, current, page_of_section, buf = [], "Introduction", 1, []

    def flush():
        text = clean_text("\n".join(buf))
        if len(text.split()) >= 15 and current.lower() not in SKIP_SECTIONS:
            sections.append({"section": current, "page": page_of_section, "text": text})

    for pno, text, size in lines:
        if text in repeated or re.fullmatch(r"\d+", text):        # page numbers / headers
            continue
        is_heading = size >= body_size * 1.15 and len(text.split()) <= 12 and not text.endswith(".")
        if is_heading:
            flush(); buf = []
            current, page_of_section = text[:80], pno
        else:
            buf.append(text)
    flush()
    name = os.path.splitext(os.path.basename(path))[0]
    doc_id = re.sub(r"[^A-Za-z0-9]+", "_", name)[:40]
    return {"doc_id": doc_id, "title": doc.metadata.get("title") or name, "source": "PDF",
            "url": os.path.basename(path), "sections": sections}


def main():
    os.makedirs(C.RAW_HTML, exist_ok=True)
    os.makedirs(C.RAW_PDF, exist_ok=True)
    os.makedirs(os.path.dirname(C.DOCS), exist_ok=True)
    sources = json.load(open(os.path.join(os.path.dirname(__file__), "sources.json")))["sources"]
    docs, failed = [], []
    for s in sources:
        try:
            html = fetch(s["url"], os.path.join(C.RAW_HTML, s["doc_id"] + ".html"))
            d = parse_html(html, s["doc_id"], s["url"])
            if d["sections"]:
                docs.append(d)
                print(f"OK   {s['doc_id']:<28} {len(d['sections'])} sections")
            else:
                failed.append((s["doc_id"], "no content parsed"))
        except Exception as e:  # noqa: BLE001
            failed.append((s["doc_id"], str(e)[:80]))
    for f in sorted(os.listdir(C.RAW_PDF)):
        if f.lower().endswith(".pdf"):
            d = parse_pdf(os.path.join(C.RAW_PDF, f))
            if d and d["sections"]:
                docs.append(d)
                print(f"OK   {d['doc_id']:<28} {len(d['sections'])} sections (PDF, {d['sections'][-1]['page']} pages)")
    with open(C.DOCS, "w", encoding="utf-8") as fo:
        for d in docs:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"\n{len(docs)} documents saved to {C.DOCS}")
    for doc_id, why in failed:
        print(f"FAIL {doc_id}: {why}")


if __name__ == "__main__":
    main()
