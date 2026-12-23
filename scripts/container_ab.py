"""Lossless custom GGUF transport test. This is not a llama.cpp model."""

import argparse
import gc
import hashlib
import json
import sys
import time
from contextlib import nullcontext
from statistics import median

import torch
from bench import prompt
from convert_cr import BASE, DST, sha
from qwen_cr import Qwen, encode, tokenizer
from safetensors import safe_open

sys.path.insert(0, str(BASE / "vendor/llama.cpp/gguf-py"))
import gguf

GG = BASE / "work/Qwen3-4B-INT8-CR.transport.gguf"
OUT = BASE / "work/container-ab.json"
Q = gguf.GGMLQuantizationType


class Transport:
    def __init__(self, path):
        self.reader = gguf.GGUFReader(path, mode="c")
        self.table = {t.name: t for t in self.reader.tensors}
        assert len(self.table) == len(self.reader.tensors) == 902

    def keys(self):
        return self.table.keys()

    def get_tensor(self, name):
        t = self.table[name]
        x = torch.from_numpy(t.data)
        if t.tensor_type == Q.BF16:
            return x.view(torch.bfloat16)
        if name.endswith(".comfy_quant"):
            return x.view(torch.uint8)
        return x


def repack():
    tmp = GG.with_suffix(".partial")
    if tmp.exists():
        raise FileExistsError(tmp)
    with safe_open(DST, framework="pt") as src:
        if not GG.exists():
            w = gguf.GGUFWriter(tmp, "convrot-transport")
            for key in sorted(src.keys()):
                x = src.get_tensor(key)
                if x.dtype == torch.bfloat16:
                    w.add_tensor(key, x.view(torch.int16).numpy(), raw_dtype=Q.BF16)
                else:
                    w.add_tensor(
                        key,
                        (x.view(torch.int8) if x.dtype == torch.uint8 else x).numpy(),
                    )
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            tmp.rename(GG)
        other = Transport(GG)
        assert set(src.keys()) == set(other.keys())
        for key in sorted(src.keys()):
            a, b = src.get_tensor(key), other.get_tensor(key)
            assert (
                a.shape == b.shape
                and a.dtype == b.dtype
                and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            ), key
        sf_hash = sha(DST)
        expected = json.loads(
            (BASE / "results/strata-cr/cr-conversion.json").read_text()
        )["output_sha256"]
        assert sf_hash == expected
        return {
            "identical_tensors": len(src.keys()),
            "safetensors_sha256": sf_hash,
            "gguf_sha256": sha(GG),
            "gguf_bytes": GG.stat().st_size,
        }


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def block(fmt, ids):
    gc.collect()
    torch.cuda.empty_cache()
    t0 = stamp()
    model = Qwen(source=nullcontext(Transport(GG)) if fmt == "gguf" else None)
    t1 = stamp()
    model.graph()
    t2 = stamp()
    runs = []
    for j in range(4):
        t = stamp()
        out, pp, tg = model.generate(ids, 128, stop=False)
        elapsed = stamp() - t
        assert len(out) == 128 and not set(out).intersection({151643, 151645})
        runs.append(
            {
                "sample": j,
                "wall_s": elapsed,
                "prompt_ms": pp,
                "decode_ms": tg,
                "interval_tps": 127000 / tg,
                "sha256": hashlib.sha256(json.dumps(out).encode()).hexdigest(),
            }
        )
    return {
        "fmt": fmt,
        "load_s": t1 - t0,
        "graph_s": t2 - t1,
        "first_s": runs[0]["wall_s"],
        "runs": runs,
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    data = repack()
    print(data, flush=True)
    if args.repack_only:
        return
    tok = tokenizer()
    ids = encode(tok, prompt(tok, 512, 1))
    assert len(ids) == 512
    data.update(prompt_n=len(ids), output_n=128, blocks=[])
    with torch.cuda.stream(torch.cuda.Stream()):
        for fmt in ["safetensors", "gguf", "gguf", "safetensors"]:
            b = block(fmt, ids)
            data["blocks"].append(b)
            print(fmt, b["load_s"], b["graph_s"], b["first_s"], flush=True)
    assert len({r["sha256"] for b in data["blocks"] for r in b["runs"]}) == 1
    data["median"] = {}
    for fmt in ("safetensors", "gguf"):
        bs = [b for b in data["blocks"] if b["fmt"] == fmt]
        row = {k: median(b[k] for b in bs) for k in ("load_s", "graph_s", "first_s")}
        row.update(
            {
                k: median(r[k] for b in bs for r in b["runs"][1:])
                for k in ("wall_s", "prompt_ms", "interval_tps")
            }
        )
        data["median"][fmt] = row
    print(data["median"])
    OUT.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repack-only", action="store_true")
    args = parser.parse_args()
    main()
