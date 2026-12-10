"""웹 챗봇 (표준 라이브러리 http.server). python app/server.py → http://127.0.0.1:8765

POST /api/ask  {"question": "...", "session": "id", "model": "qwen3:1.7b"}
응답은 NDJSON 스트림: {"type":"token"} 여러 개 → {"type":"done", ...결과}
"""

import json
import sys
import threading
import urllib.error
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.llm import available_models  # noqa: E402
from rag.pipeline import Session  # noqa: E402

PAGE = (Path(__file__).with_name("index.html")).read_bytes()
SESSIONS, LOCK = {}, threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path == "/api/health":
            try:
                self._json(200, {"ok": True, "models": available_models()})
            except OSError:
                self._json(503, {"ok": False, "error": "Ollama에 연결하지 못했어요. 'ollama serve'를 확인하세요."})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/ask":
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length > 4096:
            return self._json(413, {"error": "질문이 너무 길어요."})
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "JSON 형식이 아니에요."})
        question = str(payload.get("question") or "").strip()[:400]
        if not question:
            return self._json(400, {"error": "질문을 입력하세요."})
        key = str(payload.get("session") or uuid.uuid4())
        model = payload.get("model") or None
        with LOCK:
            session = SESSIONS.get(key)
            if session is None or session.model != model:
                session = SESSIONS[key] = Session(model=model)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.end_headers()

        def emit(event):
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        try:
            result = session.ask(question, on_token=lambda piece: emit({"type": "token", "text": piece}))
            cards = [session.knowledge.card_by_id[i] for i in result.get("card_ids", [])[:12]]
            for card in cards:
                card["owned"] = session.knowledge.owned.get(card["id"], 0)
            emit({"type": "done", **result, "cards": cards, "session": key})
        except urllib.error.URLError:
            emit({"type": "error", "text": "Ollama에 연결하지 못했어요. 'ollama serve'와 모델 설치를 확인하세요."})
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Conan Lens RAG 웹 챗봇: http://127.0.0.1:{port}  (종료: Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
