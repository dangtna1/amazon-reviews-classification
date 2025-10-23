"""Minimal HTTP server exposing the sentiment classifier for deployment demos."""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amazon_reviews import NaiveBayesTextClassifier


class PredictionRequestHandler(BaseHTTPRequestHandler):
    """Handle prediction requests routed to ``/predict``."""

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if self.path == "/health":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode("utf-8"))
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if self.path != "/predict":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(content_length)

        try:
            request_data = json.loads(payload.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(HTTPStatus.BAD_REQUEST, "Request body must be valid JSON")
            return

        text = request_data.get("text")
        if not isinstance(text, str) or not text.strip():
            self.send_error(HTTPStatus.BAD_REQUEST, "Field 'text' must be a non-empty string")
            return

        probabilities = self.server.classifier.predict_proba(text)  # type: ignore[attr-defined]
        label = max(probabilities.items(), key=lambda item: item[1])[0]
        response = {"label": label, "probabilities": probabilities}

        body = json.dumps(response).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class PredictionServer(HTTPServer):
    def __init__(self, address: tuple[str, int], model_path: Path) -> None:
        handler = PredictionRequestHandler
        super().__init__(address, handler)
        self.classifier = NaiveBayesTextClassifier.load(model_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind the HTTP server to.")
    parser.add_argument("--port", type=int, default=8000, help="Port for the HTTP server.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/naive_bayes.json"),
        help="Path to the trained model JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(
            f"Could not find trained model at {args.model_path!s}. Run scripts/train_model.py first."
        )

    server = PredictionServer((args.host, args.port), args.model_path)
    print(f"Serving predictions on http://{args.host}:{args.port}")
    print("Press CTRL+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
