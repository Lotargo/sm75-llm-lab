"""Run one original or mixed precision 2507 model using the local llama.cpp build."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from bench import LLAMA, request
from eval_server import run


def speed_prompt(tok, i):
    prefix = tok.encode("<|im_start|>user\n" + chr(65 + i) + ". Read these notes.").ids
    text = tok.encode(
        " On Monday the research team recorded the temperature and wind speed at the station."
        * 60
    ).ids
    tail = tok.encode(
        "\nWrite the integers from 1 to 500 separated by commas. Only output the sequence, starting with 1.<|im_end|>\n<|im_start|>assistant\n"
    ).ids
    tokens = prefix + text[: 512 - len(tail) - len(prefix)] + tail
    return tokens


def measure(name, port):
    import json

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("work/Qwen3-4B-Instruct-2507/tokenizer.json")
    rows = []
    for i in range(4):
        tokens = speed_prompt(tok, i)
        body = {
            "prompt": tokens,
            "temperature": 0,
            "seed": 1,
            "ignore_eos": True,
            "cache_prompt": False,
            "n_predict": 128 if i else 16,
        }
        ans = request(f"http://127.0.0.1:{port}/completion", body, timeout=360)
        t = ans["timings"]
        assert t["prompt_n"] == 512 and t["predicted_n"] == body["n_predict"], t
        print(i, t["prompt_per_second"], t["predicted_per_second"], flush=True)
        rows.append({"warmup": i == 0, "timings": t, "content": ans["content"]})
        Path(f"work/{name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8"
        )


def test(variant, speed=False, vulkan=False):
    name = "q2507-" + variant + ("-vk" if vulkan else "") + ("-speed" if speed else "")
    if variant == "bf16":
        model = "work/2507-bf16.gguf"
        fit = ["-fitt", "850"]
    elif variant == "tq67" and vulkan:
        model = "models/Qwen3-4B-Instruct-2507-tq67.gguf"
        fit = ["-ngl", "99"]
    else:
        assert variant == "dense"
        model = "models/Qwen3-4B-Instruct-2507-dense.gguf"
        fit = ["-ngl", "99"]
    assert Path(model).is_file()
    if Path(f"work/{name}-cases.json").exists() or Path(f"work/{name}.json").exists():
        raise FileExistsError(name)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = Path("work/agvk/bin/llama-server.exe") if vulkan else LLAMA
    if vulkan:
        fit += ["--device", "Vulkan0"]
    args = [
        str(server),
        "-m",
        model,
        "--alias",
        name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *fit,
        *[
            "-lv",
            "4",
            "-c",
            "20480",
            "-np",
            "1",
            "-t",
            "6",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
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
    with Path(f"work/{name}-native.log").open("wb") as log:
        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            t = time.perf_counter()
            while True:
                if proc.poll() is not None or time.perf_counter() - t > 360:
                    raise RuntimeError(name)
                try:
                    if (
                        request(f"http://127.0.0.1:{port}/health", timeout=2)["status"]
                        == "ok"
                    ):
                        break
                except (OSError, ValueError, KeyError):
                    pass
                time.sleep(0.5)
            print("Startup", time.perf_counter() - t)
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.free",
                    "--format=csv",
                ],
                check=True,
            )
            if speed:
                measure(name, port)
            else:
                run(name, port, False)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=45)


if __name__ == "__main__":
    os.environ["PATH"] = (
        str(Path(os.environ["CUDA_PATH"]) / "bin/x64") + os.pathsep + os.environ["PATH"]
    )
    test(sys.argv[1], "--speed" in sys.argv, "--vk" in sys.argv)
