import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sentiment_core import OllamaSentimentService


BASE_DIR = Path(__file__).resolve().parent.parent
APP_HTML_PATH = BASE_DIR / "app.html"
BACKGROUND_VIDEO_PATH = Path("/Users/phamminhhuy/Downloads/68619F33-054B-4AC9-912E-14DD0759619F.MOV")
HOST = "127.0.0.1"
PORT = int(os.getenv("PORT", "8020"))
SERVICE = OllamaSentimentService()


class SentimentRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, body: str, content_type: str = "text/html; charset=utf-8", status: int = HTTPStatus.OK) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_binary_file(self, path: Path, content_type: str | None = None) -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        file_size = path.stat().st_size
        resolved_type = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        range_header = self.headers.get("Range", "").strip()

        if range_header.startswith("bytes="):
            byte_range = range_header.removeprefix("bytes=")
            start_str, _, end_str = byte_range.partition("-")
            try:
                start = int(start_str) if start_str else 0
                end = int(end_str) if end_str else file_size - 1
            except ValueError:
                self._send_json({"error": "Invalid range request"}, status=HTTPStatus.BAD_REQUEST)
                return

            start = max(0, start)
            end = min(end, file_size - 1)
            if start > end:
                self._send_json({"error": "Invalid range request"}, status=HTTPStatus.BAD_REQUEST)
                return

            chunk_size = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", resolved_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(chunk_size))
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()

            with path.open("rb") as file_obj:
                file_obj.seek(start)
                self.wfile.write(file_obj.read(chunk_size))
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", resolved_type)
        self.send_header("Content-Length", str(file_size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with path.open("rb") as file_obj:
            self.wfile.write(file_obj.read())

    def do_GET(self) -> None:
        if self.path in {"/", "/app.html"}:
            self._send_text(APP_HTML_PATH.read_text(encoding="utf-8"))
            return

        if self.path == "/assets/background-video":
            self._send_binary_file(BACKGROUND_VIDEO_PATH, content_type="video/quicktime")
            return

        if self.path == "/api/meta":
            self._send_json(SERVICE.get_meta())
            return

        if self.path == "/health":
            self._send_json({"status": "ok"})
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            payload = json.loads(raw_body or "{}")
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON request body."}, status=HTTPStatus.BAD_REQUEST)
            return

        text = str(payload.get("text", "")).strip()
        model = str(payload.get("model", "")).strip() or None
        customer_tier = str(payload.get("customer_tier", "standard")).strip().lower() or "standard"

        if not text:
            self._send_json({"error": "Vui lòng nhập đánh giá cần phân tích."}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            result = SERVICE.classify(text=text, model=model, customer_tier=customer_tier)
            self._send_json(
                {
                    "input_text": text,
                    "label": result.label,
                    "label_display": result.label_display,
                    "model": result.model,
                    "customer_tier": result.customer_tier,
                    "vip_primary_title": result.vip_primary_title,
                    "vip_primary_text": result.vip_primary_text,
                    "vip_secondary_title": result.vip_secondary_title,
                    "vip_secondary_text": result.vip_secondary_text,
                    "raw_output": result.raw_output,
                }
            )
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), SentimentRequestHandler)
    print(f"Web app is running at: http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
