"""Paired local Qwen3 inference, no HTTP, identical 512/2048 prompts and 128 steps."""

import hashlib
import json
from statistics import median

import torch
from bench import prompt
from convert_cr import BASE
from convert_tq import FF
from qwen_cr import Qwen, encode, tokenizer


def measure(mode, tok, index):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    q = Qwen(tq=FF if mode == "tq" else None)
    q.graph()
    tests = json.loads(
        (BASE / "results/w4a4/check-w4.json").read_text(encoding="utf8")
    )["prompts"]
    answers = []
    for msg in tests:
        ids = encode(tok, msg)
        tokens, _, _ = q.generate(ids, 64)
        answers.append(tok.decode(tokens))
    print(mode, ascii(answers)[:220], flush=True)
    samples = []
    for j in range(3):
        for size in [512, 2048] if j % 2 == 0 else [2048, 512]:
            ids = encode(tok, prompt(tok, size, j))
            assert len(ids) == size
            out, pp, tg = q.generate(ids, 128, stop=False)
            assert len(out) == 128 and torch.isfinite(q.logits).all()
            end = next((i for i, t in enumerate(out) if t in (151643, 151645)), 128)
            row = {
                "n": size,
                "sample": j,
                "prompt_ms": pp,
                "decode_ms": tg,
                "prompt_tps": size * 1000 / pp,
                "interval_tps": 127000 / tg,
                "ms": pp + tg,
                "until_eos": end,
                "digest": hashlib.sha256(json.dumps(out).encode()).hexdigest(),
                "text": tok.decode(out[:end]),
            }
            print(mode, size, j, round(row["interval_tps"], 2), end, flush=True)
            samples.append(row)
    return {
        "mode": mode,
        "block": index,
        "answers": answers,
        "peak_torch_mib": torch.cuda.max_memory_allocated() / 2**20,
        "samples": samples,
    }


@torch.inference_mode()
def run():
    tok = tokenizer()
    blocks = []
    for i, mode in enumerate(("tq", "cr", "cr", "tq")):
        blocks.append(measure(mode, tok, i + 1))
    medians = {}
    for mode in ("tq", "cr"):
        for n in (512, 2048):
            rows = [
                r
                for b in blocks
                if b["mode"] == mode
                for r in b["samples"]
                if r["sample"] and r["n"] == n
            ]
            assert len(rows) == 4
            medians[f"{mode}-{n}"] = {
                k: round(median(r[k] for r in rows), 3)
                for k in ("prompt_tps", "interval_tps", "ms", "until_eos")
            }
    (BASE / "work/tq-pairs.json").write_text(
        json.dumps(
            {"blocks": blocks, "medians": medians}, indent=2, ensure_ascii=False
        ),
        encoding="utf8",
    )
    print(medians)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
