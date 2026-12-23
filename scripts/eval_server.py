"""Use the published Strata requests on an already loaded local llama.cpp model."""

import base64
import hashlib
import json
import sys
import time

from bench import ROOT, request


def score(msg, expected, finish):
    def pairs(xs):
        if len(dict(xs)) != len(xs):
            raise ValueError()
        return dict(xs)

    try:
        if expected["kind"] == "tool_call":
            (call,) = msg["tool_calls"]
            f = call["function"]
            obj = json.loads(f["arguments"], object_pairs_hook=pairs)
            target = expected["arguments"]
            if f["name"] != expected["name"] or finish not in ("stop", "tool_calls"):
                return False
        else:
            if finish != "stop":
                return False
            text = msg["content"].strip()
            if expected["kind"] == "text":
                return text == expected["value"]
            obj = json.loads(text, object_pairs_hook=pairs)
            target = expected["value"]
        return json.dumps(obj, sort_keys=True) == json.dumps(target, sort_keys=True)
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def run(name, port, vision):
    folder = ROOT / "vendor/Strata/terminal/bench/prompts/standard-v1"
    hashes = {
        line.split()[1]: line.split()[0]
        for line in (folder / "MANIFEST.sha256").read_text().splitlines()
    }
    url = f"http://127.0.0.1:{port}/v1"
    actual = request(url + "/models")["data"][0]["id"]
    assert actual == name, actual
    path = ROOT / f"work/{name}-cases.json"
    cases = json.loads(path.read_text(encoding="utf8")) if path.exists() else []
    for ident in (["vision"] if vision else []) + [
        f"{s}{j}" for s in "ITR" for j in range(1, 5)
    ]:
        if any(c["id"] == ident for c in cases):
            continue
        payload = {
            "temperature": 0,
            "max_tokens": 128,
            "seed": 1,
            "stream": False,
            "cache_prompt": False,
            "model": name,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if ident == "vision":
            raw = (
                ROOT / "vendor/llama.cpp/tools/mtmd/tests/test-1-positive.png"
            ).read_bytes()
            data = base64.b64encode(raw).decode()
            payload["messages"] = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + data},
                        },
                        {
                            "type": "text",
                            "text": "Transcribe the headline only, as one line. No formatting.",
                        },
                    ],
                }
            ]
            expected = {
                "kind": "text",
                "value": "A Powdery Surface Is Closely Explored",
            }
        else:
            file = f"requests/sanity-{ident}.json"
            raw = (folder / file).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == hashes[file]
            task = json.loads(raw)
            payload["messages"] = task["messages"]
            if task["tools"]:
                payload.update(tools=task["tools"], tool_choice="auto")
            expected = task["expected"]
        print("starting", ident, flush=True)
        start = time.perf_counter()
        ans = request(url + "/chat/completions", payload, timeout=1800)
        wall = time.perf_counter() - start
        row = ans["choices"][0]
        msg = row["message"]
        ok = score(msg, expected, row["finish_reason"])
        cases.append(
            {
                "id": ident,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "message": msg,
                "finish": row["finish_reason"],
                "ok": ok,
                "usage": ans["usage"],
                "timings": ans["timings"],
                "wall_s": wall,
            }
        )
        path.write_text(
            json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(ident, ok, round(wall, 2), ascii(msg)[:155], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "--vision" in sys.argv)
