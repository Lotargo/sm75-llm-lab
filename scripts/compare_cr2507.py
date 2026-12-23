"""Reproduce the 2507 Strata fixtures and 512/128 benchmark with identical token IDs."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

from bench import LLAMA, ROOT, request
from run_2507 import speed_prompt
from tokenizers import Tokenizer
from vram import Meter

WORK = ROOT / "work/cr2507"
WORK.mkdir(exist_ok=True)
SOURCE = ROOT / "work/Qwen3-4B-Instruct-2507"
TOK = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
EOS = {151643, 151645}


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def tasks(url=None):
    folder = ROOT / "vendor/Strata/terminal/bench/prompts/standard-v1"
    hashes = {
        line.split()[1]: line.split()[0]
        for line in (folder / "MANIFEST.sha256").read_text().splitlines()
    }
    ref = load(ROOT / "results/2507/q2507-dense-cases.json")
    path = WORK / "inputs.json"
    inputs = {} if url else load(path)
    items = []
    for row in ref:
        key = row["id"]
        name = f"requests/sanity-{key}.json"
        data = (folder / name).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        assert sha == hashes[name] == row["sha256"]
        r = json.loads(data)
        if url:
            body = {
                "messages": r["messages"],
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if r["tools"]:
                body.update(tools=r["tools"], tool_choice="auto")
            rendered = request(url + "/apply-template", body)["prompt"]
            ids = request(
                url + "/tokenize",
                {"content": rendered, "add_special": False, "parse_special": True},
            )["tokens"]
            assert TOK.encode(rendered, add_special_tokens=False).ids == ids, key
            inputs[key] = ids
        ids = inputs[key]
        assert len(ids) == row["timings"]["prompt_n"], (
            key,
            len(ids),
            row["timings"]["prompt_n"],
        )
        items.append((key, sha, ids, r["expected"]))
    assert len(items) == 12
    if url:
        if path.exists():
            assert inputs == load(path)
        else:
            save(path, inputs)
    return items


def dense_start(cap, cache, log, meter):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    addr = f"http://127.0.0.1:{port}"
    args = [
        str(LLAMA),
        "-m",
        "models/Qwen3-4B-Instruct-2507-dense.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(cap),
        "-ctk",
        cache,
        "-ctv",
        cache,
        *[
            "-ngl",
            "99",
            "-lv",
            "4",
            "-np",
            "1",
            "-t",
            "6",
            "-fa",
            "on",
            "-b",
            "512",
            "-ub",
            "512",
            "--reasoning",
            "off",
            "--jinja",
            "--cache-ram",
            "0",
            "--no-context-shift",
        ],
    ]
    proc = subprocess.Popen(
        args,
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    meter.start(proc.pid)
    return proc, addr


def dense_reply(url, ids, limit, stop):
    ans = request(
        url + "/completion",
        {
            "prompt": ids,
            "temperature": 0,
            "seed": 1,
            "ignore_eos": not stop,
            "cache_prompt": False,
            "return_tokens": True,
            "n_predict": limit,
        },
        timeout=600,
    )
    t = ans["timings"]
    assert t["prompt_n"] == len(ids) and t["cache_n"] == 0, t
    tokens = ans["tokens"]
    if tokens and tokens[-1] in EOS and stop:
        tokens = tokens[:-1]
    if not stop:
        assert len(tokens) == limit == t["predicted_n"]
    return (
        tokens,
        "stop" if ans.get("stop_type") == "eos" else "length",
        t["prompt_ms"],
        t["predicted_ms"],
    )


def run(engine, mode, cap, cache, block):
    speed = mode == "speed"
    tag = f"{engine}-{mode}-{cap}-{cache}-{block}"
    dst = WORK / (tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    meter = Meter()
    proc = None
    log = (WORK / (tag + ".log")).open("wb")
    start = time.perf_counter()
    report = {
        "engine": engine,
        "mode": mode,
        "cap": cap,
        "cache": cache,
        "block": block,
        "samples": [],
    }
    try:
        if engine == "dense":
            proc, url = dense_start(cap, cache, log, meter)
            while True:
                if proc.poll() is not None or time.perf_counter() - start > 120:
                    raise RuntimeError("load failure")
                try:
                    if request(url + "/health", timeout=2)["status"] == "ok":
                        break
                except (OSError, ValueError, KeyError):
                    pass
                time.sleep(0.25)

            def generate(ids, n, stop):
                return dense_reply(url, ids, n, stop)
        else:
            import torch
            from qwen_cr import Qwen

            assert cache == "f16"
            meter.start(os.getpid())
            torch.set_num_threads(4)
            assert torch.cuda.get_device_capability() == (7, 5)
            model = Qwen(
                cap,
                w4a4=engine == "w4",
                host_kv=not speed and engine == "int8",
                instruct=True,
            )
            report["kv_device"] = model.kv.device.type
            if speed:
                model.graph()
            torch.cuda.synchronize()

            def generate(ids, n, stop):
                if speed:
                    tokens, pp, tg = model.generate(ids, n, stop=False)
                    assert len(tokens) == n
                    return tokens, "length", pp, tg
                tokens, reason = model.greedy(ids, n)
                return tokens, reason, None, None

        report["startup_s"] = time.perf_counter() - start
        meter.phase = "idle"
        time.sleep(0.6)
        print(tag, "ready", round(report["startup_s"], 2), flush=True)
        if speed:
            cases = [(str(i), None, speed_prompt(TOK, i), None) for i in range(4)]
        else:
            cases = tasks(url if proc else None)
            from tq_sanity import score
        for key, sha, ids, expected in cases:
            n = 16 if speed and key == "0" else 128
            meter.phase = "warmup" if n == 16 else key
            print("start", key, len(ids), flush=True)
            begin = time.perf_counter()
            tokens, reason, pp, tg = generate(ids, n, not speed)
            wall = time.perf_counter() - begin
            text = TOK.decode(tokens, skip_special_tokens=False)
            row = {
                "id": key,
                "fixture_sha256": sha,
                "input_sha256": digest(ids),
                "input": len(ids),
                "output": len(tokens),
                "output_sha256": digest(tokens),
                "finish": reason,
                "text": text,
                "wall_s": wall,
            }
            if speed:
                assert len(ids) == 512
                row.update(
                    pp_ms=pp, tg_ms=tg, pp_tps=512000 / pp, tg_tps=(n - 1) * 1000 / tg
                )
            else:
                row["ok"] = score(text, expected, reason)
            report["samples"].append(row)
            save(dst.with_suffix(".partial"), report)
            print(
                key,
                row.get("ok", row.get("tg_tps")),
                round(wall, 3),
                reason,
                ascii(text[:70]),
                flush=True,
            )
        report["memory"] = meter.finish()
        if not proc:
            report["pytorch"] = {
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            }
        assert max(s[3] for s in report["memory"]["samples"]) > 1000
        save(dst.with_suffix(".partial"), report)
        dst.with_suffix(".partial").rename(dst)
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=45)
        log.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("engine", choices=["dense", "int8", "w4"])
    cli.add_argument("mode", choices=["speed", "quality"])
    cli.add_argument("--block", type=int, default=1)
    cli.add_argument("--cap", type=int)
    cli.add_argument("--cache", default="f16")
    a = cli.parse_args()
    cap = a.cap or (2048 if a.mode == "speed" else 20480)
    os.environ["PATH"] = (
        str(Path(os.environ["CUDA_PATH"]) / "bin/x64") + os.pathsep + os.environ["PATH"]
    )
    if a.engine == "dense":
        run(a.engine, a.mode, cap, a.cache, a.block)
    else:
        import torch

        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run(a.engine, a.mode, cap, a.cache, a.block)
