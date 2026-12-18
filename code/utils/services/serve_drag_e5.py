"""Serve DRAG's E5 embeddings using the historical /encode protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class E5Encoder:
    def __init__(self, model: str, device: str, cache_dir: Path):
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.model = AutoModel.from_pretrained(model, local_files_only=True).to(device).eval()
        self.model_id = str(Path(model).resolve())
        self.device = device
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        outputs = []
        with torch.inference_mode():
            for offset in range(0, len(texts), 64):
                inputs = self.tokenizer(
                    [("query: " if is_query else "passage: ") + text for text in texts[offset:offset + 64]],
                    padding=True, truncation=True, max_length=128 if is_query else 180,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"]
                pooled = hidden.masked_fill(~mask[..., None].bool(), 0.0).sum(1) / mask.sum(1)[:, None]
                outputs.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(outputs)

    def run(self, data: dict) -> dict:
        texts = data.get("texts")
        if data.get("kind") != "e5" or not isinstance(texts, list) or not texts or not all(isinstance(x, str) for x in texts):
            raise ValueError("Expected kind=e5 and a non-empty list of texts")
        key = hashlib.sha256(json.dumps({"model": self.model_id, **data}, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.npy"
        with self.lock:
            if data.get("cache") and path.is_file():
                return {"path": str(path), "cache_hit": True}
            result = self.encode(texts, bool(data.get("is_query", False)))
            if data.get("cache"):
                np.save(path, result)
                return {"path": str(path), "cache_hit": False}
            return {"embeddings": result.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-dir", default="./results/drag_e5_cache")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7027)
    args = parser.parse_args()
    encoder = E5Encoder(args.model, args.device, Path(args.cache_dir))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._send(200, {"ok": True, "model": encoder.model_id})

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._send(200, encoder.run(data))
            except Exception as exc:
                self._send(500, {"error": str(exc)})

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
