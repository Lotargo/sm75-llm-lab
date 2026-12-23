"""Convert Felldude Qwen3-VL-4B-Instruct-Uncensored (FP32) directly to native INT8 ConvRot.

Keeps all 252 language linear matrices quantized directly from FP32, keeps
embed_tokens and all non-visual tensors (norms) in F32 as requested, and stores
the untouched vision tower in BF16 (its F32 weights match BF16 to 0.0004%).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, r"F:\projects\sm75-quant-lab\tools")
from quantize import int8_quantize, layer_config

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
SOURCE = MODELS / "qwen3vl_4b_uncensored_fp32.safetensors"
SOURCE_SHA256 = "a6a48c83cfa589fde9b72865194938f3608f62de3e0f0f4fb9f4774aecbad30c"
ORIG_BF16 = MODELS / "qwen3vl_4b_bf16.safetensors"
FP8_REF = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"
OUTPUT = MODELS / "qwen3vl_4b_uncensored-INT8-ConvRot-from-FP32.safetensors"
STAGE = OUTPUT.with_suffix(".safetensors.partial")


def read_header(path: Path):
    with path.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header, 8 + length


def normalized(name: str) -> str:
    return name.replace("model.language_model.", "model.")


def tensor_bytes(t: torch.Tensor) -> bytes:
    # numpy doesn't support bfloat16 directly; view as uint8 bytes
    return t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def dtype_bytes(dtype: str) -> int:
    return {"F32": 4, "BF16": 2, "F16": 2, "I8": 1, "U8": 1}[dtype]


def create_plan(names: dict[str, str], source_header: dict, selected: set[str]):
    header = {
        "__metadata__": {
            "format": "pt",
            "source": SOURCE.name,
            "source_sha256": SOURCE_SHA256,
            "quantizer": "int8_from_fp32",
            "embed_dtype": "F32",
            "vision_dtype": "BF16",
        }
    }
    offset = 0

    def add(key: str, dtype: str, shape: list[int], nbytes: int):
        nonlocal offset
        header[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes

    for name, src_name in names.items():
        shape = source_header[src_name]["shape"]
        numel = math.prod(shape)
        if name in selected:
            n, k = shape
            cfg = json.dumps(layer_config("int8", k), separators=(",", ":")).encode()
            add(name, "I8", [n, k], n * k)
            add(name + "_scale", "F32", [n, 1], 4 * n)
            add(name.removesuffix("weight") + "comfy_quant", "U8", [len(cfg)], len(cfg))
        elif "visual." in name:
            add(name, "BF16", shape, numel * 2)
        else:
            # embed_tokens and norms stay in F32
            add(name, "F32", shape, numel * 4)

    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-(8 + len(raw))) % 64)
    return header, struct.pack("<Q", len(raw)) + raw, offset


def main() -> None:
    if OUTPUT.exists() or STAGE.exists():
        raise FileExistsError(OUTPUT if OUTPUT.exists() else STAGE)
    torch.set_num_threads(4)
    src_header, _ = read_header(SOURCE)
    fp8_header, _ = read_header(FP8_REF)
    names = {normalized(k): k for k in src_header}
    selected = {k for k, v in fp8_header.items() if v["dtype"] == "F8_E4M3"}
    assert len(names) == 713 and len(selected) == 252
    assert all(src_header[names[k]]["dtype"] == "F32" for k in selected)

    header, prefix, payload_size = create_plan(names, src_header, selected)
    digest = hashlib.sha256()
    digest.update(prefix)

    counts = {"quantized": 0, "f32_kept": 0, "vision_bf16": 0}
    total_ref_f32 = 0.0
    total_err_vs_f32 = 0.0
    total_ref_bf16 = 0.0
    total_err_vs_orig_bf16 = 0.0
    t0 = time.perf_counter()

    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

    with ExitStack() as stack, torch.inference_mode():
        src = stack.enter_context(safe_open(str(SOURCE), framework="pt", device="cpu"))
        orig = stack.enter_context(safe_open(str(ORIG_BF16), framework="pt", device="cpu"))
        out = stack.enter_context(STAGE.open("xb"))
        out.write(prefix)

        def write(key: str, data: bytes):
            a, b = header[key]["data_offsets"]
            assert out.tell() == len(prefix) + a and len(data) == b - a, (key, out.tell(), len(prefix) + a, len(data), b - a)
            out.write(data)
            digest.update(data)

        for name, src_name in names.items():
            if name not in selected:
                t = src.get_tensor(src_name)
                if "visual." in name:
                    write(name, tensor_bytes(t.to(torch.bfloat16)))
                    counts["vision_bf16"] += 1
                else:
                    write(name, tensor_bytes(t.to(torch.float32)))
                    counts["f32_kept"] += 1
                del t
                continue

            w = src.get_tensor(src_name).to(device="cuda", dtype=torch.float32)
            n, k = w.shape
            q8, s8 = int8_quantize(w)
            assert torch.isfinite(s8).all().item() and (s8 > 0).all().item()
            cfg = json.dumps(layer_config("int8", k), separators=(",", ":")).encode()
            write(name, tensor_bytes(q8))
            write(name + "_scale", tensor_bytes(s8))
            write(name.removesuffix("weight") + "comfy_quant", cfg)

            # Sample 3 rows to measure quantization error vs FP32 source and vs original BF16
            ix = torch.tensor([0, n // 2, n - 1], device="cuda")
            h256 = _build_hadamard(256, w.device, torch.float32)
            ref_rot = _rotate_weight(w[ix], h256, 256)
            rec_rot = q8[ix].float() * s8[ix]
            total_ref_f32 += float(ref_rot.square().sum())
            total_err_vs_f32 += float((rec_rot - ref_rot).square().sum())

            orig_key = src_name if src_name in orig.keys() else name.replace("model.", "model.language_model.")
            wb = torch.cat([orig.get_slice(orig_key)[i : i + 1].float() for i in (0, n // 2, n - 1)]).cuda()
            wb_rot = _rotate_weight(wb, h256, 256)
            total_ref_bf16 += float(wb_rot.square().sum())
            total_err_vs_orig_bf16 += float((rec_rot - wb_rot).square().sum())

            counts["quantized"] += 1
            if counts["quantized"] % 36 == 0 or counts["quantized"] == len(selected):
                print(f"{counts['quantized']} / {len(selected)} elapsed {time.perf_counter() - t0:.1f}s", flush=True)
            del w, q8, s8, ref_rot, rec_rot, wb, wb_rot

        out.flush()
        os.fsync(out.fileno())

    assert STAGE.stat().st_size == len(prefix) + payload_size
    with STAGE.open("rb") as f:
        actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert actual_sha == digest.hexdigest()
    with safe_open(str(STAGE), framework="pt", device="cpu") as chk:
        assert set(chk.keys()) == set(header) - {"__metadata__"}
        for k in chk.keys():
            sl = chk.get_slice(k)
            assert sl.get_dtype() == header[k]["dtype"] and sl.get_shape() == header[k]["shape"]

    STAGE.rename(OUTPUT)
    report = {
        "source": SOURCE.name,
        "source_sha256": SOURCE_SHA256,
        "output": OUTPUT.name,
        "bytes": OUTPUT.stat().st_size,
        "sha256": actual_sha,
        "counts": counts,
        "sample_rel_l2_vs_fp32_source": math.sqrt(total_err_vs_f32 / total_ref_f32),
        "sample_rel_l2_vs_orig_bf16": math.sqrt(total_err_vs_orig_bf16 / total_ref_bf16),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (Path(__file__).parent / "uncensored-conversion.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
