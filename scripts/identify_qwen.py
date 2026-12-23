"""Identify the local checkpoint with small byte-range samples from two official releases."""

import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
CANDIDATES = {
    "Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
}


def header(buf):
    size = struct.unpack("<Q", buf[:8])[0]
    return size + 8, json.loads(buf[8 : size + 8])


def sample(url, off, size):
    with requests.get(
        url, headers={"Range": f"bytes={off}-{off + size - 1}"}, stream=True, timeout=35
    ) as r:
        if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(
            f"bytes {off}-{off + size - 1}/"
        ):
            raise ValueError(f"{r.status_code} range request refused")
        return r.raw.read(size)


def compare(item):
    name, i = item
    url = f"https://huggingface.co/Qwen/{name}/resolve/{CANDIDATES[name]}/model-{i:05d}-of-00003.safetensors"
    for attempt in range(3):
        try:
            prefix = sample(url, 0, 131072)
            base, data = header(prefix)
            break
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise

    data.pop("__metadata__", None)
    result = []
    with (BASE / "work/Qwen3-4B/model.safetensors").open("rb") as f:
        start, local = header(f.read(65536))
        for key in data:
            assert (
                local[key]["shape"] == data[key]["shape"]
                and local[key]["dtype"] == data[key]["dtype"]
            )
        key = min(
            (k for k in data if len(data[k]["shape"]) == 2),
            key=lambda k: data[k]["data_offsets"][0],
        )
        left, right = data[key]["data_offsets"]
        for offset in (0, 8192, 16384):
            assert left + offset + 4096 <= right
            remote = prefix[base + left + offset : base + left + offset + 4096]
            f.seek(start + local[key]["data_offsets"][0] + offset)
            current = f.read(4096)
            assert len(remote) == len(current) == 4096
            result.append(
                {
                    "tensor": key,
                    "offset": offset,
                    "bytes": 4096,
                    "match": current == remote,
                    "remote_sha256": hashlib.sha256(remote).hexdigest(),
                    "local_sha256": hashlib.sha256(current).hexdigest(),
                }
            )
    print(name, i, key, [r["match"] for r in result], flush=True)
    return {
        "name": name,
        "shard": i,
        "tensors": len(data),
        "url": url,
        "samples": result,
    }


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(
            pool.map(compare, [(name, i) for name in CANDIDATES for i in [1, 2, 3]])
        )
    for report in reports:
        print(
            report["name"],
            report["shard"],
            report["tensors"],
            [x["match"] for x in report["samples"]],
        )
    (BASE / "work/identity.json").write_text(json.dumps(reports, indent=2))
