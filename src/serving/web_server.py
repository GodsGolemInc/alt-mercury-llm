import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from core.infer import diffuse_generate
from core.train import TinyDiffusionLM
from core.utils import load_json


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            html = (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
            self._send(200, html, "text/html; charset=utf-8")
            return
        if self.path == "/fast" or self.path == "/fast.html":
            html = (Path(__file__).parent / "web" / "fast.html").read_text(encoding="utf-8")
            self._send(200, html, "text/html; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/infer":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(length)
        data = json.loads(payload.decode("utf-8"))

        mode = data.get("mode", "prompt")
        prompt = data.get("prompt", "")
        prefix = data.get("prefix", "")
        suffix = data.get("suffix", "")
        show_masks = bool(data.get("show_masks", True))
        fill_rate = float(data.get("fill_rate", 1.0))
        pin_text = data.get("pin_text", "")
        pin_offset = int(data.get("pin_offset", 0))
        prompt = prompt.replace("\\n", "\n").replace("\\t", "\t")
        prefix = prefix.replace("\\n", "\n").replace("\\t", "\t")
        suffix = suffix.replace("\\n", "\n").replace("\\t", "\t")
        target_len = int(data.get("target_len", 32))
        steps = int(data.get("steps", 8))

        max_target = CFG["seq_len"] - (len(prefix) + len(suffix) + 1)
        if max_target <= 0:
            target_len = 1
        if target_len > max_target:
            target_len = max_target

        if mode == "fim":
            _, frames = diffuse_generate(
                MODEL,
                VOCAB,
                "",
                target_len=target_len,
                steps=steps,
                prefix=prefix,
                suffix=suffix,
                return_steps=True,
                mask_placeholder="_" if show_masks else None,
                fill_rate=fill_rate,
                pin_text=pin_text,
                pin_offset=pin_offset,
            )
        else:
            _, frames = diffuse_generate(
                MODEL,
                VOCAB,
                prompt,
                target_len=target_len,
                steps=steps,
                return_steps=True,
                mask_placeholder="_" if show_masks else None,
                fill_rate=fill_rate,
                pin_text=pin_text,
                pin_offset=pin_offset,
            )
        self._send(200, json.dumps({"frames": frames}))


def load_model(model_path, vocab_path, device):
    vocab = load_json(vocab_path)
    cfg_path = str(model_path).replace("model.pt", "config.json")
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    model = TinyDiffusionLM(
        cfg["vocab_size"], cfg["model_dim"], cfg["layers"], cfg["heads"], cfg["seq_len"]
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, vocab, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vocab", required=True)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    global MODEL, VOCAB, CFG
    MODEL, VOCAB, CFG = load_model(args.model, args.vocab, device)

    httpd = HTTPServer((args.host, args.port), Handler)
    print(f"Serving on http://{args.host}:{args.port}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
