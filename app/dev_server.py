"""
Local development server for the AEGIS UI - pure Python standard library, no Gradio / torch needed.
Serves the same page as app.py and answers POST /api/ask with the mock pipeline (or the real one with --real).

Run:  python app/dev_server.py            then open http://localhost:8800
"""
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(__file__))
from app import C, page_head          # noqa: E402
from payload import stream_events, to_json   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--real", action="store_true", help="use the real RAG pipeline (needs GPU + built index)")
    a = ap.parse_args()
    if a.real:
        from rag_pipeline import RAGPipeline
        from generator import Generator
        pipe = RAGPipeline(generator=Generator(adapter_dir=C.ADAPTER_DIR if os.path.isdir(C.ADAPTER_DIR) else None,
                                               load_4bit=False))
    else:
        from mock_pipeline import MockPipeline
        pipe = MockPipeline()
    label = C.LLM.split("/")[-1]

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body.encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            if self.path.split("?")[0] in ("/", "/index.html"):
                head = page_head(pipe, mode="rest")   # re-read the files on every load = live editing
                self._send(200, f"<!doctype html><html><head><meta charset='utf-8'><title>AEGIS (dev)</title>{head}</head><body></body></html>",
                           "text/html; charset=utf-8")
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, "not found", "text/plain")
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            # newline-delimited JSON, flushed event by event (same events as the Gradio stream)
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache"); self.end_headers()
            try:
                for ev in stream_events(pipe, req.get("question", ""), req.get("model", ""), req.get("guards", True), label):
                    self.wfile.write((to_json(ev) + "\n").encode("utf-8")); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    print(f"AEGIS dev server on http://localhost:{a.port}  ({'real' if a.real else 'mock'} backend)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
