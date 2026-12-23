"""Stream-merge krea2_turbo_4step_comfyui LoRA into Moody v4 BF16 and quantize directly to native W4A4 ConvRot."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import torch
import comfy_kitchen as ck
from safetensors import safe_open

sys.path.insert(0, r"F:\projects\sm75-quant-lab\tools")
from quantize import Field, codec, layer_config, select, source_header, tensor_bytes

SOURCE = Path(r"F:\projects\comfyui-performance-lab\runs\krea2-v40-bf16-20261220\moodyKrea2Mix_v40-BF16.safetensors")
LORA = Path(__file__).resolve().parents[2] / "models/loras-test/krea2_turbo_4step_comfyui.safetensors"
TARGET = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models/diffusion_models/moodyKrea2Mix_v40-4step-W4A4-ConvRot-from-BF16.safetensors"
STAGE = TARGET.with_suffix(".safetensors.partial")
STRENGTH = 1.0


def build_lora_map(lora_path: Path) -> dict[str, tuple[str, str]]:
    hdr = source_header(lora_path)
    meta = hdr.pop("__metadata__", {})
    print("LoRA metadata:", meta, flush=True)
    pairs: dict[str, dict[str, str]] = {}
    for k in hdr:
        assert k.startswith("diffusion_model."), f"Unexpected LoRA key: {k}"
        if k.endswith(".lora_down.weight"):
            base = k[len("diffusion_model."): -len(".lora_down.weight")] + ".weight"
            pairs.setdefault(base, {})["down"] = k
        elif k.endswith(".lora_up.weight"):
            base = k[len("diffusion_model."): -len(".lora_up.weight")] + ".weight"
            pairs.setdefault(base, {})["up"] = k
        else:
            raise ValueError(f"Unexpected LoRA suffix: {k}")
    assert all("down" in v and "up" in v for v in pairs.values())
    return {b: (v["down"], v["up"]) for b, v in pairs.items()}


def main() -> None:
    if TARGET.exists() or STAGE.exists():
        raise FileExistsError(TARGET if TARGET.exists() else STAGE)
    torch.set_num_threads(4)

    lora_map = build_lora_map(LORA)
    src_info = source_header(SOURCE)
    src_info.pop("__metadata__", None)
    prefix = "model.diffusion_model."
    assert all(k.startswith(prefix) for k in src_info)
    names = {k.removeprefix(prefix): k for k in src_info}

    missing = set(lora_map) - set(names)
    assert not missing, f"LoRA targets missing in base model: {sorted(missing)[:10]}"
    print(f"LoRA pairs: {len(lora_map)} (all matched in base model {len(names)} tensors)", flush=True)

    fields: dict[str, Field] = {}
    configs: dict[str, bytes] = {}
    for name, orig in names.items():
        shape = tuple(src_info[orig]["shape"])
        if select(name, shape, "krea2"):
            rows, cols = shape
            cfg = codec(layer_config("w4a4", cols))
            fields[name] = Field("I8", (rows, cols // 2), rows * (cols // 2))
            fields[name + "_scale"] = Field("F32", (rows,), rows * 4)
            fields[name.removesuffix("weight") + "comfy_quant"] = Field("U8", (len(cfg),), len(cfg))
            configs[name] = cfg
        else:
            fields[name] = Field("F32", shape, 4 * torch.Size(shape).numel())
    assert len(configs) == 256, len(configs)

    header = {
        "__metadata__": {
            "format": "pt",
            "source": SOURCE.name,
            "baked_lora": LORA.name,
            "baked_lora_strength": str(STRENGTH),
            "quantizer": "w4a4",
            "architecture": "krea2",
        }
    }
    position = 0
    for name, field in fields.items():
        header[name] = {"dtype": field.dtype, "shape": list(field.shape), "data_offsets": [position, position + field.nbytes]}
        position += field.nbytes
    raw_header = codec(header)
    raw_header += b" " * ((-(8 + len(raw_header))) % 64)

    t0 = time.perf_counter()
    digest = hashlib.sha256()
    n_quant = 0
    n_merged = 0

    with (
        safe_open(str(SOURCE), framework="pt", device="cpu") as src,
        safe_open(str(LORA), framework="pt", device="cpu") as lor,
        STAGE.open("xb") as out,
        torch.inference_mode(),
    ):
        out.write(struct.pack("<Q", len(raw_header)))
        out.write(raw_header)

        def write(key: str, data):
            view = memoryview(data)
            start, end = header[key]["data_offsets"]
            assert len(view) == end - start and out.tell() == 8 + len(raw_header) + start, key
            out.write(view)
            digest.update(view)

        for name, orig in names.items():
            w = src.get_tensor(orig).to(device="cuda", dtype=torch.float32)
            if name in lora_map:
                kd, ku = lora_map[name]
                down = lor.get_tensor(kd).to(device="cuda", dtype=torch.float32)
                up = lor.get_tensor(ku).to(device="cuda", dtype=torch.float32)
                assert down.shape[1] == w.shape[1] and up.shape[0] == w.shape[0], (name, w.shape, down.shape, up.shape)
                w.addmm_(up, down, beta=1.0, alpha=STRENGTH)
                del down, up
                n_merged += 1
            assert torch.isfinite(w).all().item(), f"Nonfinite tensor: {name}"
            if name in configs:
                q, s = ck.quantize_convrot_w4a4_weight(w, convrot_groupsize=256, stochastic_rounding=0)
                s = s.reshape(-1)
                assert q.dtype == torch.int8 and tuple(q.shape) == fields[name].shape
                assert s.dtype == torch.float32 and tuple(s.shape) == fields[name + "_scale"].shape
                assert torch.isfinite(s).all().item() and (s >= 0).all().item()
                write(name, tensor_bytes(q))
                write(name + "_scale", tensor_bytes(s))
                write(name.removesuffix("weight") + "comfy_quant", configs[name])
                del q, s
                n_quant += 1
                if n_quant % 32 == 0 or n_quant == len(configs):
                    print(f"quantized {n_quant}/{len(configs)} merged={n_merged}/{len(lora_map)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            else:
                write(name, tensor_bytes(w))
            del w

        out.flush()
        os.fsync(out.fileno())

    assert n_merged == len(lora_map), (n_merged, len(lora_map))
    with STAGE.open("rb") as f:
        sz = struct.unpack("<Q", f.read(8))[0]
        assert json.loads(f.read(sz)) == header
        actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert actual_sha == digest.hexdigest() and STAGE.stat().st_size == 8 + len(raw_header) + position
    with safe_open(str(STAGE), framework="pt", device="cpu") as chk:
        assert set(chk.keys()) == set(fields)
        for k, field in fields.items():
            sl = chk.get_slice(k)
            assert tuple(sl.get_shape()) == field.shape and sl.get_dtype() == field.dtype

    STAGE.rename(TARGET)
    report = {
        "source": SOURCE.name,
        "baked_lora": LORA.name,
        "baked_lora_strength": STRENGTH,
        "merged_layers": n_merged,
        "quantized_layers": n_quant,
        "output": str(TARGET),
        "bytes": TARGET.stat().st_size,
        "payload_sha256": actual_sha,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (Path(__file__).parent / "bake-4step-w4a4.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
