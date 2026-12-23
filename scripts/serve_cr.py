"""Loopback-only greedy benchmark adapter for the local Strata kernel extension."""

import argparse
import json
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from qwen_cr import Qwen, encode, tokenizer

MODEL = "Qwen3-4B-INT8-CR"


class Handler(BaseHTTPRequestHandler):
    def send(self, value, status=200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/v1/models":
            return self.send({}, 404)
        self.send({"data": [{"id": MODEL}]})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send({}, 404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("Request size")
            data = json.loads(self.rfile.read(size))
            msgs = data["messages"]
            if (
                data.get("stream")
                or data.get("temperature", 0) != 0
                or len(msgs) != 1
                or msgs[0]["role"] != "user"
            ):
                raise ValueError(
                    "Single user message with temperature=0 and stream=false only"
                )
            limit = int(data.get("max_tokens", 128))
            ids = encode(tok, msgs[0]["content"])
            n = len(ids)
            if not 1 <= limit <= model.cap - n:
                raise ValueError("Context size")
            # Avoid a CPU roundtrip per token. Reject short samples in the bench.
            tokens, pp, dec = model.generate(ids, limit, stop=False)
            k = next((i for i, t in enumerate(tokens) if t in (151643, 151645)), limit)
            result = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": tok.decode(tokens[:k]),
                        },
                        "finish_reason": "length" if k == limit else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": n,
                    "completion_tokens": k,
                    "total_tokens": n + k,
                },
            }
            if k == limit:
                result["timings"] = {
                    "cache_n": 0,
                    "prompt_n": n,
                    "predicted_n": k,
                    "prompt_ms": pp,
                    "predicted_ms": dec,
                    "prompt_per_second": 1000 * n / pp,
                    "predicted_per_second": 1000 * (k - 1) / dec if dec else 0,
                }
            self.send(result)
            print(
                "input",
                n,
                "out",
                k,
                "allocated_peak_MiB",
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
        except (ValueError, TypeError, KeyError) as e:
            self.send({"error": str(e)}, 400)
        except (RuntimeError, ArithmeticError, AssertionError):
            traceback.print_exc()
            self.send({"error": "Inference failed"}, 500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--w4a4", action="store_true")
    arg = parser.parse_args()
    if arg.w4a4:
        MODEL = "Qwen3-4B-W4A4-CR"
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        tok = tokenizer()
        assert torch.cuda.get_device_capability() == (7, 5)
        model = Qwen(w4a4=arg.w4a4)
        model.graph()
        print(
            torch.cuda.get_device_name(),
            MODEL,
            "KV FP16 2560, Strata primitives",
            "CUTLASS Turing INT4" if arg.w4a4 else "DP4A + torch._int_mm",
            flush=True,
        )
        with HTTPServer(("127.0.0.1", arg.port), Handler) as server:
            server.serve_forever()
