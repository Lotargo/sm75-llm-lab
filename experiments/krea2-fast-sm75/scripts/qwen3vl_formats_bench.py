"""Resident SM75 kernel comparison on Qwen3-VL BF16 weights with REAL 7-block activations."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
import numpy as np
import torch
import comfy_kitchen as ck
import probe as p

HERE = Path(__file__).parent
row_size = p.bind(p.base, "ggml_row_size", p.S, p.I, p.L)
FORMATS = {"ggml_q4_0": 2, "ggml_q4_k": 12, "ggml_q5_k": 13, "ggml_q8_0": 8}


def quant(w: np.ndarray, kind: int) -> np.ndarray:
    n, k = w.shape
    buf = np.empty(n * row_size(kind, k), np.uint8)
    count = p.quantize(kind, w.ctypes.data, buf.ctypes.data, 0, n, k, None)
    assert count == buf.nbytes
    return buf


def find_activation(caps: dict[str, torch.Tensor], layer_idx: int, role: str) -> torch.Tensor:
    suffix = f"layers.{layer_idx}.mlp.{role}"
    matches = [k for k in caps if k.endswith(suffix)]
    assert len(matches) == 1, f"Expected 1 activation for {suffix}, got {matches}"
    return caps[matches[0]].reshape(-1, caps[matches[0]].shape[-1]).half().contiguous()


def compare_layer(backend, src_path: Path, int8_path: Path, w4_path: Path, caps: dict[str, torch.Tensor], layer_idx: int, role: str) -> list[dict]:
    bf_key = f"model.language_model.layers.{layer_idx}.mlp.{role}.weight"
    q_key = f"model.layers.{layer_idx}.mlp.{role}.weight"
    w = p.read(src_path, bf_key).float().numpy()
    n, k = w.shape
    x_full = find_activation(caps, layer_idx, role)
    assert x_full.shape[1] == k, (x_full.shape, w.shape)
    packed8 = p.read(int8_path, q_key).cuda(), p.read(int8_path, q_key + "_scale").cuda()
    packed4 = p.read(w4_path, q_key).cuda(), p.read(w4_path, q_key + "_scale").cuda()
    qbufs = {name: quant(w, kind) for name, kind in FORMATS.items()}
    wg = torch.from_numpy(w).cuda()
    wh = wg.half()
    rows = []
    ms_list = sorted(set(min(x_full.shape[0], v) for v in (x_full.shape[0], 512)))
    for m in ms_list:
        xg = x_full[:m].cuda().half().contiguous()
        xcpu = xg.float().cpu().numpy()
        ref = xg.float() @ wg.T

        def fp16():
            out = xg @ wh.T
            torch.cuda.synchronize()
            return out

        def cr8():
            out = ck.int8_linear(xg, *packed8, out_dtype=torch.float16, convrot=True, convrot_groupsize=256)
            torch.cuda.synchronize()
            return out

        def cr4():
            out = ck.convrot_w4a4_linear(xg, *packed4)
            torch.cuda.synchronize()
            return out

        methods = {"fp16": fp16, "int8_cr": cr8, "w4a4_cr": cr4}
        order = list(methods) + list(FORMATS)
        measurements = []
        errors = {}
        for names in (order, order[::-1]):
            run = {}
            for name in names:
                if name in FORMATS:
                    run[name], out = p.ggml_bench(backend, qbufs[name], FORMATS[name], xcpu, n)
                else:
                    run[name] = p.bench(methods[name])
                    out = methods[name]()
                errors[name] = p.error(out, ref)
                del out
            measurements.append(run)
        row = {
            "layer": f"layers.{layer_idx}.mlp.{role}",
            "m": m,
            "n": n,
            "k": k,
            "ms": {name: statistics.median(r[name] for r in measurements) for name in order},
            "relative_l2": errors,
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    del w, wg, wh, packed8, packed4, qbufs
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    torch.set_num_threads(4)
    models = p.root / "models"
    src_path = models / "qwen3vl_4b_bf16.safetensors"
    int8_path = models / "qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors"
    w4_path = models / "qwen3vl_4b-W4A4-ConvRot-from-BF16.safetensors"
    caps = torch.load(HERE / "bf16-mlp-activations.pt", map_location="cpu", weights_only=True)
    print("captured keys:", {k: list(v.shape) for k, v in caps.items()}, flush=True)
    backend = p.backend_init(0)
    assert backend
    rows = []
    try:
        for layer_idx in (0, 17):
            for role in ("gate_proj", "down_proj"):
                rows += compare_layer(backend, src_path, int8_path, w4_path, caps, layer_idx, role)
        (HERE / "qwen3vl-q4-q8.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    finally:
        p.backend_free(backend)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
