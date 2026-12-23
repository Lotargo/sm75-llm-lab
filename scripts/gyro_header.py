"""Fetch only a bounded header range for the Gyro-S in Strata issue 7379."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "vendor/llama.cpp/gguf-py"))
import gguf

URL = "https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/resolve/1ada08422e404aca51ab9df665f089f34c419c6b/Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf"
ETAG = "c6ea1b08ca312f99095b27588ba35976b53f948268e7f91e7761926aa01d9c87"
SIZE = 58487015808
LIMIT = 16 * 1024**2


class Header(gguf.GGUFReader):
    # The upstream llama.cpp reader does not know Strata's custom GGML types.
    def _build_tensors(self, start_offs, fields):
        self.info = fields
        self.base = start_offs


def main():
    with requests.get(
        URL, headers={"Range": f"bytes=0-{LIMIT - 1}"}, stream=True, timeout=60
    ) as r:
        if (
            r.status_code != 206
            or r.headers.get("Content-Range") != f"bytes 0-{LIMIT - 1}/{SIZE}"
        ):
            raise ValueError("Unexpected byte range")
        if not any(
            redir.headers.get("x-linked-etag", "").strip('"') == ETAG
            for redir in r.history
        ):
            raise ValueError("Unexpected LFS identifier")
        prefix = r.raw.read(LIMIT)
        assert len(prefix) == LIMIT and prefix[:4] == b"GGUF"
    path = BASE / "work/gyro-header.gguf.part"
    path.write_bytes(prefix)
    g = Header(path)
    assert len(g.info) == 1224 and g.base < LIMIT
    kinds = Counter()
    examples = {}
    sections = []
    for f in g.info:
        typ = int(f.parts[4][0])
        key = {145: "TQK6", 146: "TQK7"}.get(typ)
        if key is None:
            try:
                key = gguf.GGMLQuantizationType(typ).name
            except ValueError:
                key = f"unknown_{typ}"
        kinds[key] += 1
        examples.setdefault(key, {})[f.name] = f.parts[3].tolist()
        sections.append((g.base + int(f.parts[5][0]), f.name, key))
    sections.sort()
    lengths = [
        (next_offset - offset, name, key)
        for (offset, name, key), (next_offset, _, _) in zip(
            sections, sections[1:] + [(SIZE, "", "")], strict=True
        )
    ]
    metadata = {
        key: g.fields[key].contents()
        for key in [
            "general.architecture",
            "qwen4exp.block_count",
            "qwen4exp.context_length",
            "qwen4exp.expert_count",
            "qwen4exp.expert_used_count",
            "qwen4exp.expert_feed_forward_length",
            "qwen4exp.embedding_length",
        ]
    }
    result = {
        "url": URL,
        "lfs_sha256_from_redirect": ETAG,
        "file_bytes": SIZE,
        "bytes_read": LIMIT,
        "prefix_sha256": hashlib.sha256(prefix).hexdigest(),
        "header_bytes": g.base,
        "metadata": metadata,
        "counts": dict(kinds),
        "sample_tensors": {k: dict(list(v.items())[:3]) for k, v in examples.items()},
        "largest_tensor_spans_including_padding": sorted(lengths, reverse=True)[:5],
        "total_span_per_type": {
            k: sum(l for l, _, t in lengths if t == k) for k in kinds
        },
    }
    print(metadata, dict(kinds), sorted(lengths, reverse=True)[:3])
    (BASE / "work/gyro-header.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
