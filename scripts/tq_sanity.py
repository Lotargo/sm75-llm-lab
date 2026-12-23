"""One greedy pass over the 12 Strata fixtures using the Qwen3 chat template."""

import argparse
import hashlib
import json
import re

import torch
from convert_cr import BASE, SRC
from convert_tq import FF
from jinja2.sandbox import ImmutableSandboxedEnvironment
from qwen_cr import Qwen, tokenizer

BUNDLE = BASE / "vendor/Strata/terminal/bench/prompts/standard-v1"


def strict(text):
    def pairs(xs):
        values = dict(xs)
        if len(values) != len(xs):
            raise ValueError("duplicate key")
        return values

    return json.loads(text, object_pairs_hook=pairs)


def score(text, expected, finish):
    if finish != "stop":
        return False
    text = text.strip(" \t\r\n\v\f")
    if expected["kind"] == "text":
        return text == expected["value"]
    try:
        if expected["kind"] == "tool_call":
            m = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
            if not m:
                return False
            obj = strict(m[1])
            target = {k: expected[k] for k in ("name", "arguments")}
        else:
            assert expected["kind"] == "json"
            obj = strict(text)
            target = expected["value"]
        return json.dumps(obj, sort_keys=True) == json.dumps(target, sort_keys=True)
    except ValueError:
        return False


def fixtures():
    manifest = {
        line.split()[1]: line.split()[0]
        for line in (BUNDLE / "MANIFEST.sha256").read_text().splitlines()
    }
    tok = tokenizer()
    template = json.loads(
        (SRC.parent / "tokenizer_config.json").read_text(encoding="utf8")
    )["chat_template"]
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    renderer = env.from_string(template)
    tasks = []
    for group in "ITR":
        for j in range(1, 5):
            ident = f"{group}{j}"
            name = f"requests/sanity-{ident}.json"
            data = (BUNDLE / name).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            assert manifest[name] == digest
            r = json.loads(data)
            rendered = renderer.render(
                messages=r["messages"],
                tools=r["tools"],
                enable_thinking=False,
                add_generation_prompt=True,
            )
            ids = tok.encode(rendered).ids
            tasks.append((ident, digest, ids, r["expected"]))
    return tasks


@torch.inference_mode()
def run(mode):
    torch.set_num_threads(4)
    tok = tokenizer()
    tasks = fixtures()
    limit = 128
    cap = max(len(t[2]) for t in tasks) + limit
    print(cap, flush=True)
    out = BASE / f"work/sanity-{mode}.json"
    report = {
        "mode": mode,
        "max_out": limit,
        "thinking": False,
        "temperature": 0,
        "cases": [],
    }
    if out.exists():
        report = json.loads(out.read_text(encoding="utf8"))
        assert report["mode"] == mode and report["max_out"] == limit
        for saved, (ident, digest, ids, expected) in zip(
            report["cases"], tasks[: len(report["cases"])], strict=True
        ):
            assert (saved["id"], saved["fixture_sha256"], saved["input"]) == (
                ident,
                digest,
                len(ids),
            )
            assert score(saved["text"], expected, saved["finish"]) == saved["ok"]
        if len(report["cases"]) == len(tasks):
            print("Already completed", report["passed"])
            return
    model = Qwen(cap=cap, tq=FF if mode == "tq" else None, host_kv=mode == "cr")
    for ident, digest, ids, expected in tasks[len(report["cases"]) :]:
        print("start", ident, len(ids), flush=True)
        tokens, finish = model.greedy(ids, limit)
        text = tok.decode(tokens, skip_special_tokens=False)
        passed = score(text, expected, finish)
        row = {
            "id": ident,
            "fixture_sha256": digest,
            "input": len(ids),
            "output": len(tokens),
            "finish": finish,
            "text": text,
            "ok": passed,
        }
        print(ident, passed, ascii(text[:90]), flush=True)
        report["cases"].append(row)
        report["passed"] = sum(r["ok"] for r in report["cases"])
        out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
        )
    print("passed", report["passed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["cr", "tq"])
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args().mode)
