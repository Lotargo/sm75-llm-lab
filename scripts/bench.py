"""Single-client comparison of warm chat completions. No external server required."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
MODEL = Path("models/Qwen3-4B-Q8_0.gguf")
RUST = Path("vendor/RustingStrata/target/release/rustingstrata.exe")
LLAMA = Path("work/llama/bin/llama-server.exe")
HTTP = build_opener(ProxyHandler({}))
TOKENS = 128
LENGTHS = (512, 2048)


def request(url, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    with HTTP.open(
        Request(url, data, {"Content-Type": "application/json"}), timeout=timeout
    ) as res:
        return json.load(res)


def prompt(tok, n, variant):
    # The Qwen3 template with thinking disabled, no system message.
    start = (
        chr(65 + variant) + ". Read these notes, then follow the final instruction.\n"
    )
    end = "\nWrite the integers from 1 to 500 separated by commas. Only output the sequence, starting with 1."
    text = " On Monday the research team recorded the temperature and wind speed at the station."

    def size(msg):
        return len(
            tok.encode(
                "<|im_start|>user\n"
                + msg
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ).ids
        )

    base = start + text * ((n - size(start + end) - 8) // len(tok.encode(text).ids))
    msg = base + " more" * (1 + n - size(base + " more" + end)) + end
    assert size(msg) == n, (n, size(msg))
    return msg


def args_for(engine, port):
    if engine == "rs":
        return [
            str(RUST),
            "serve",
            "--addr",
            f"127.0.0.1:{port}",
            "--model",
            str(MODEL),
            "--gpu",
            "--backend",
            "cuda",
            "--kv",
            "f16",
            "--ctx",
            "2560",
            "--chunk",
            "512",
            "--threads",
            "6",
            "--cache-ram",
            "0",
            "--mtp",
            "0",
        ]
    return [
        str(LLAMA),
        "-m",
        str(MODEL),
        "-lv",
        "4",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "2560",
        "-ngl",
        "99",
        "-np",
        "1",
        "-t",
        "6",
        "-b",
        "512",
        "-ub",
        "512",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-fa",
        "on",
        "--jinja",
        "--cache-ram",
        "0",
    ]


def run(engine, block, folder, reps, prompts):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    addr = "http://127.0.0.1:" + str(port)
    cmd = args_for(engine, port)
    name = f"{block}-{engine}"
    with (folder / (name + ".log")).open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            t = time.perf_counter()
            while True:
                if proc.poll() is not None or time.perf_counter() - t > 360:
                    raise RuntimeError(f"{name} startup failed, see its log")
                try:
                    mid = request(addr + "/v1/models", timeout=2)["data"][0]["id"]
                    break
                except (OSError, ValueError, KeyError, IndexError):
                    time.sleep(0.5)
            print(
                name,
                "HTTP listening in",
                round(time.perf_counter() - t, 2),
                mid,
                flush=True,
            )
            # Keep functional smoke separate from the timing series.
            msg = "List the first 8 prime numbers. Output only the numbers separated by commas."
            body = {
                "model": mid,
                "messages": [{"role": "user", "content": msg}],
                "max_tokens": 64,
                "temperature": 0,
                "stream": False,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            check = request(addr + "/v1/chat/completions", body, timeout=900)
            answer = check["choices"][0]["message"]["content"]
            (folder / (name + ".check.txt")).write_text(answer, encoding="utf8")
            print("smoke:", ascii(answer), flush=True)
            out = []
            for j in range(reps + 1):
                for n in LENGTHS if j % 2 == 0 else LENGTHS[::-1]:
                    msg = prompts[n, j]
                    body = {
                        "model": mid,
                        "messages": [{"role": "user", "content": msg}],
                        "max_tokens": TOKENS,
                        "temperature": 0,
                        "stream": False,
                        "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    t = time.perf_counter()
                    start_ns = time.time_ns()
                    response = request(addr + "/v1/chat/completions", body)
                    elapsed = time.perf_counter() - t
                    tm = response["timings"]
                    usage = response["usage"]
                    content = response["choices"][0]["message"]["content"] or ""
                    row = {
                        "start_ns": start_ns,
                        "engine": engine,
                        "block": block,
                        "sample": j,
                        "expected": n,
                        "wall_s": elapsed,
                        "output_sha256": hashlib.sha256(content.encode()).hexdigest(),
                        "usage": usage,
                        "timings": tm,
                        "finish": response["choices"][0]["finish_reason"],
                        "text": content,
                    }
                    print(
                        name,
                        j,
                        n,
                        round(elapsed, 3),
                        tm.get("cache_n"),
                        tm["prompt_n"],
                        tm["predicted_n"],
                        round(tm["prompt_per_second"], 1),
                        round(tm["predicted_per_second"], 2),
                        content[:18],
                        flush=True,
                    )
                    out.append(row)
                    (folder / (name + ".json")).write_text(
                        json.dumps({"cmd": cmd, "samples": out}, indent=2),
                        encoding="utf8",
                    )
                    if (
                        tm.get("cache_n", 0)
                        or tm["prompt_n"] != n
                        or tm["predicted_n"] != TOKENS
                        or usage["prompt_tokens"] != n
                        or usage["completion_tokens"] != TOKENS
                    ):
                        raise RuntimeError("Workload mismatch, inspect " + name)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--order", default="rs,ll,ll,rs")
    parser.add_argument("--reps", type=int, default=3)
    a = parser.parse_args()
    a.folder.mkdir(parents=True, exist_ok=False)
    os.environ["PATH"] = os.environ["CUDA_PATH"] + r"\bin\x64;" + os.environ["PATH"]
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("work/Qwen3-4B/tokenizer.json")
    prompts = {(n, j): prompt(tok, n, j) for n in LENGTHS for j in range(a.reps + 1)}
    (a.folder / "prompts.json").write_text(
        json.dumps({f"{n}-{j}": msg for (n, j), msg in prompts.items()}, indent=2)
    )
    gpu = (a.folder / "gpu.csv").open("wb")
    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,power.draw",
            "--format=csv,nounits",
            "--loop-ms=500",
        ],
        stdout=gpu,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        for block, engine in enumerate(a.order.split(","), 1):
            assert engine in ("rs", "ll")
            run(engine, block, a.folder, a.reps, prompts)
            time.sleep(3)
    finally:
        if monitor.poll() is None:
            monitor.terminate()
            monitor.wait(timeout=10)
        gpu.close()
