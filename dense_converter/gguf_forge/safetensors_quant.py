"""Universal streaming ConvRot & precision converter for diffusion / encoder .safetensors checkpoints.

Supports Krea 2 (BF16/FP16/FP32/FP8 and scaled FP8), SDXL / SD1.5 (full checkpoints preserving
CLIP & VAE or standalone UNets), WAN 2.1/2.2, Qwen3-VL / text encoders, and generic diffusion
safetensors. Emits native ComfyUI ConvRot (.comfy_quant + _scale) safetensors for instant startup.

Inspection, planning, and verification use Python standard library only (no torch required).
Actual quantization uses torch (+ comfy_kitchen when available, with pure-PyTorch Walsh-Hadamard
fallback for INT8 ConvRot).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Callable

from .types import LIMIT, exact, format_bytes, load_json, read_num, require, sha256_file, unique

EventCallback = Callable[[dict[str, Any]], None]

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}
FLOAT_ST_TYPES = frozenset({"F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"})
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale", ".input_scale")

KREA_LINEAR_RE = re.compile(
    r"^(?:blocks\.\d+|txtfusion\.(?:layerwise_blocks|refiner_blocks)\.\d+)\."
    r"(?:attn\.(?:gate|wk|wo|wq|wv)|mlp\.(?:down|gate|up))\.weight$"
)
SDXL_TRANSFORMER_RE = re.compile(
    r"^model\.diffusion_model\.(?:input_blocks|middle_block|output_blocks)\..*"
    r"transformer_blocks\.\d+\.(?:attn[12]\.(?:to_q|to_k|to_v|to_out\.0)|ff\.net\.(?:0\.proj|2))\.weight$"
)
QWEN_VL_LINEAR_RE = re.compile(
    r"^(?:model\.(?:language_model\.)?)?layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$"
)

DIFFUSION_FORMATS = ("int8_convrot", "w4a4_convrot", "fp16", "bf16")


def _emit(cb: EventCallback | None, payload: dict[str, Any]) -> None:
    if cb is not None:
        cb(payload)


def _codec(data: dict[str, Any]) -> bytes:
    return json.dumps(data, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int]:
    """Read and validate a single .safetensors file header.

    Returns (tensors_map, metadata_dict, data_start_offset).
    """
    p = Path(path).resolve(strict=True)
    file_size = p.stat().st_size
    with p.open("rb") as f:
        hlen = read_num(f, "Q")
        require(0 < hlen <= LIMIT, f"Invalid safetensors header size: {hlen}")
        raw = json.loads(exact(f, hlen), object_pairs_hook=unique)
        data_start = f.tell()

    meta = raw.pop("__metadata__", {}) or {}
    pos = 0
    for k, v in sorted(raw.items(), key=lambda kv: kv[1]["data_offsets"]):
        a, b = v["data_offsets"]
        require(
            type(a) is int and type(b) is int and a == pos and b >= a,
            f"Noncontiguous or bad safetensors offsets for {k}",
        )
        dt = v["dtype"]
        require(dt in SAFETENSORS_DTYPE_BYTES, f"Unknown safetensors dtype {dt} for {k}")
        expected_nbytes = math.prod(v["shape"]) * SAFETENSORS_DTYPE_BYTES[dt]
        require(b - a == expected_nbytes, f"Byte size mismatch for {k}")
        pos = b
    require(bool(raw) and data_start + pos == file_size, "Safetensors file size does not match header")
    return raw, meta, data_start


@dataclass
class DiffusionInfo:
    source_path: Path
    name: str
    architecture: str  # krea2, sdxl, sd15, wan, qwen3vl_encoder, diffusion_generic
    arch_label: str
    tensor_count: int
    source_bytes: int
    source_dtypes: dict[str, int]
    is_scaled_fp8: bool = False
    is_quantized: bool = False
    has_clip_vae: bool = False
    strip_prefix: str = ""
    quantized_layers_existing: int = 0
    warnings: list[str] = dc_field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "source_kind": "diffusion_safetensors",
            "name": self.name,
            "architecture": self.architecture,
            "arch_label": self.arch_label,
            "tensor_count": self.tensor_count,
            "source_bytes": self.source_bytes,
            "source_dtypes": self.source_dtypes,
            "is_scaled_fp8": self.is_scaled_fp8,
            "is_quantized": self.is_quantized,
            "has_clip_vae": self.has_clip_vae,
            "strip_prefix": self.strip_prefix,
            "quantized_layers_existing": self.quantized_layers_existing,
            "warnings": self.warnings,
        }


@dataclass
class DiffusionPlanEntry:
    name: str
    source_name: str
    shape: tuple[int, ...]
    in_dtype: str
    out_dtype: str
    action: str  # "int8_convrot", "w4a4_convrot", "fp16", "bf16", "keep", "cast_f32"
    in_bytes: int
    out_bytes: int
    group_size: int = 0
    fallback_reason: str = ""
    component: str = "diffusion"  # "diffusion", "clip", "vae", "vision", "other"

    @property
    def is_fallback(self) -> bool:
        return bool(self.fallback_reason)


@dataclass
class DiffusionPlan:
    info: DiffusionInfo
    fmt: str
    entries: list[DiffusionPlanEntry]
    header_bytes: int
    data_bytes: int
    total_bytes: int
    quantized_count: int
    kept_count: int
    fallbacks: list[DiffusionPlanEntry]
    counts: dict[str, int]
    warnings: list[str] = dc_field(default_factory=list)

    @property
    def compression_ratio(self) -> float:
        if self.info.source_bytes <= 0:
            return 1.0
        return self.total_bytes / self.info.source_bytes


def inspect_diffusion_safetensors(path: Path) -> tuple[DiffusionInfo, dict[str, dict[str, Any]], dict[str, Any]]:
    """Identify a standalone diffusion or encoder .safetensors file from its header."""
    p = Path(path).resolve(strict=True)
    header, meta, _start = read_safetensors_header(p)
    dtypes = dict(Counter(v["dtype"] for v in header.values()))
    src_bytes = p.stat().st_size

    cq_keys = [k for k in header if k.endswith(".comfy_quant")]
    scale_keys = [k for k in header if k.endswith(".weight_scale")]
    i8_count = dtypes.get("I8", 0)
    f8_count = dtypes.get("F8_E4M3", 0) + dtypes.get("F8_E5M2", 0)
    is_already_convrot = i8_count > 0 and len(cq_keys) > 0
    is_scaled_fp8 = (not is_already_convrot) and (len(cq_keys) > 0 or len(scale_keys) > 0) and f8_count > 0

    keys = set(header.keys())
    has_clip = any(k.startswith(("conditioner.", "cond_stage_model.")) for k in keys)
    has_vae = any(k.startswith("first_stage_model.") for k in keys)
    has_diff_prefix = any(k.startswith("model.diffusion_model.") for k in keys)
    all_diff_prefix = all(k.startswith("model.diffusion_model.") for k in keys)

    norm_keys = {k.removeprefix("model.diffusion_model.") for k in keys} if all_diff_prefix else keys

    arch = "diffusion_generic"
    label = "Diffusion Safetensors"
    strip_prefix = ""

    if "blocks.0.attn.wq.weight" in norm_keys and (
        "txtfusion.refiner_blocks.0.attn.wq.weight" in norm_keys
        or "txtfusion.layerwise_blocks.0.attn.wq.weight" in norm_keys
    ):
        arch = "krea2"
        label = "Krea 2" + (" (FP8 scaled)" if is_scaled_fp8 else "")
        strip_prefix = "model.diffusion_model." if all_diff_prefix else ""
    elif "blocks.0.self_attn.q.weight" in norm_keys and "blocks.0.cross_attn.k.weight" in norm_keys:
        arch = "wan"
        label = "WAN 2.1 / 2.2"
        strip_prefix = "model.diffusion_model." if all_diff_prefix else ""
    elif any(k.startswith("model.diffusion_model.input_blocks.") for k in keys) or (
        "input_blocks.1.0.in_layers.2.weight" in norm_keys and "middle_block.1.transformer_blocks.0.attn1.to_q.weight" in norm_keys
    ):
        is_sdxl = any("label_emb." in k or "conditioner.embedders.1." in k for k in keys)
        arch = "sdxl" if is_sdxl else "sd15"
        if has_clip or has_vae:
            label = "SDXL Checkpoint" if is_sdxl else "SD 1.5 Checkpoint"
        else:
            label = "SDXL UNet" if is_sdxl else "SD 1.5 UNet"
    elif any("visual." in k or "vision." in k for k in keys) and any("embed_tokens.weight" in k for k in keys):
        arch = "qwen3vl_encoder"
        label = "Qwen3-VL Text Encoder" + (" (FP8 scaled)" if is_scaled_fp8 else "")
    elif any(k.startswith(("text_model.encoder.layers.", "encoder.block.")) for k in keys):
        arch = "text_encoder"
        label = "CLIP / T5 Text Encoder"

    warnings: list[str] = []
    if is_already_convrot:
        warnings.append("source_already_quantized")
    if is_scaled_fp8:
        warnings.append("scaled_fp8_source")

    info = DiffusionInfo(
        source_path=p,
        name=p.stem,
        architecture=arch,
        arch_label=label,
        tensor_count=len(header),
        source_bytes=src_bytes,
        source_dtypes=dtypes,
        is_scaled_fp8=is_scaled_fp8,
        is_quantized=is_already_convrot,
        has_clip_vae=(has_clip or has_vae),
        strip_prefix=strip_prefix,
        quantized_layers_existing=len(cq_keys) if is_already_convrot else 0,
        warnings=warnings,
    )
    return info, header, meta


def _component_of(key: str) -> str:
    if key.startswith(("conditioner.", "cond_stage_model.")):
        return "clip"
    if key.startswith("first_stage_model."):
        return "vae"
    if "visual." in key or "vision." in key:
        return "vision"
    return "diffusion"


def _select_diffusion_tensor(
    norm_name: str,
    shape: tuple[int, ...],
    arch: str,
    *,
    quantize_clip_vae: bool = False,
    quantize_all_2d: bool = False,
) -> bool:
    if len(shape) != 2 or not norm_name.endswith(".weight"):
        return False
    comp = _component_of(norm_name)
    if comp in ("clip", "vae") and not quantize_clip_vae:
        return False
    if comp == "vision":
        return False

    if arch == "krea2":
        return KREA_LINEAR_RE.fullmatch(norm_name) is not None
    if arch in ("sdxl", "sd15"):
        if quantize_all_2d:
            return norm_name.startswith("model.diffusion_model.") or not comp in ("clip", "vae")
        if SDXL_TRANSFORMER_RE.fullmatch(norm_name):
            return True
        # Standalone UNet without model.diffusion_model. prefix
        if SDXL_TRANSFORMER_RE.fullmatch("model.diffusion_model." + norm_name):
            return True
        return False
    if arch == "wan":
        return True
    if arch == "qwen3vl_encoder":
        return QWEN_VL_LINEAR_RE.fullmatch(norm_name) is not None
    if arch == "text_encoder":
        return "embeddings" not in norm_name and "norm" not in norm_name and shape[0] >= 64 and shape[1] >= 64
    # Generic diffusion safetensors: quantize 2D linear weights with reasonable size (skip norms/tiny emb)
    if "norm" in norm_name.lower() or "embed" in norm_name.lower():
        return False
    return shape[0] >= 64 and shape[1] >= 64


def _convrot_layer_config(fmt: str, cols: int) -> tuple[dict[str, Any], int]:
    if fmt == "w4a4_convrot":
        require(cols % 256 == 0, f"W4A4 requires columns divisible by 256, got {cols}")
        return (
            {
                "format": "convrot_w4a4",
                "convrot_groupsize": 256,
                "linear_dtype": "int4",
            },
            256,
        )
    group = next((g for g in (256, 64, 16, 4) if cols % g == 0), None)
    cfg: dict[str, Any] = {
        "format": "int8_tensorwise",
        "convrot": group is not None,
        "weight_rotated": group is not None,
        "per_row": True,
    }
    if group:
        cfg["convrot_groupsize"] = group
    return cfg, (group or 0)


def plan_diffusion_safetensors(
    info: DiffusionInfo,
    header: dict[str, dict[str, Any]],
    fmt: str = "int8_convrot",
    *,
    quantize_clip_vae: bool = False,
    quantize_all_2d: bool = False,
    keep_untouched_dtype: bool = True,
) -> DiffusionPlan:
    """Build a complete per-tensor safetensors conversion plan without touching tensor data."""
    require(fmt in DIFFUSION_FORMATS, f"Unsupported diffusion format: {fmt}")
    require(
        not info.is_quantized,
        "Source safetensors is already ConvRot-quantized. Re-quantization is not supported.",
    )

    # Filter out auxiliary scaled-FP8 metadata keys that will be folded back during dequant
    aux_keys = {k for k in header if k.endswith(QUANT_SUFFIXES)} if info.is_scaled_fp8 else set()
    weight_keys = [k for k in header if k not in aux_keys]

    entries: list[DiffusionPlanEntry] = []
    fallbacks: list[DiffusionPlanEntry] = []
    out_header_sim: dict[str, Any] = {"__metadata__": {"format": "pt", "source": info.source_path.name, "quantizer": fmt}}
    data_bytes = 0
    counts: Counter[str] = Counter()
    q_count = 0
    k_count = 0

    for orig_name in weight_keys:
        v = header[orig_name]
        shape = tuple(v["shape"])
        in_dt = v["dtype"]
        in_bytes = v["data_offsets"][1] - v["data_offsets"][0]
        norm_name = orig_name.removeprefix(info.strip_prefix) if info.strip_prefix else orig_name
        comp = _component_of(orig_name)

        want_quant = _select_diffusion_tensor(
            norm_name,
            shape,
            info.architecture,
            quantize_clip_vae=quantize_clip_vae,
            quantize_all_2d=quantize_all_2d,
        )

        if fmt in ("fp16", "bf16"):
            target_dt = "F16" if fmt == "fp16" else "BF16"
            if in_dt in FLOAT_ST_TYPES and len(shape) >= 2 and (comp == "diffusion" or quantize_clip_vae):
                out_b = math.prod(shape) * 2
                act = fmt
                out_dt = target_dt
            else:
                out_b = in_bytes
                act = "keep"
                out_dt = in_dt
            entries.append(
                DiffusionPlanEntry(
                    name=norm_name,
                    source_name=orig_name,
                    shape=shape,
                    in_dtype=in_dt,
                    out_dtype=out_dt,
                    action=act,
                    in_bytes=in_bytes,
                    out_bytes=out_b,
                    component=comp,
                )
            )
            out_header_sim[norm_name] = {"dtype": out_dt, "shape": list(shape), "data_offsets": [data_bytes, data_bytes + out_b]}
            data_bytes += out_b
            counts[out_dt] += 1
            k_count += 1
            continue

        # ConvRot INT8 or W4A4
        if want_quant and in_dt in FLOAT_ST_TYPES:
            rows, cols = shape
            eff_fmt = fmt
            fb_reason = ""
            if fmt == "w4a4_convrot" and cols % 256 != 0:
                eff_fmt = "int8_convrot"
                fb_reason = f"width {cols} not divisible by 256 for W4A4_CR, fell back to INT8_CR"

            cfg, grp = _convrot_layer_config(eff_fmt, cols)
            cfg_bytes = _codec(cfg)
            q_cols = cols // 2 if eff_fmt == "w4a4_convrot" else cols
            w_bytes = rows * q_cols
            s_shape = [rows] if eff_fmt == "w4a4_convrot" else [rows, 1]
            s_bytes = rows * 4
            c_bytes = len(cfg_bytes)
            total_t_bytes = w_bytes + s_bytes + c_bytes

            out_dt = "W4A4_CR" if eff_fmt == "w4a4_convrot" else "INT8_CR"
            entry = DiffusionPlanEntry(
                name=norm_name,
                source_name=orig_name,
                shape=shape,
                in_dtype=in_dt,
                out_dtype=out_dt,
                action=eff_fmt,
                in_bytes=in_bytes,
                out_bytes=total_t_bytes,
                group_size=grp,
                fallback_reason=fb_reason,
                component=comp,
            )
            entries.append(entry)
            if fb_reason:
                fallbacks.append(entry)
            out_header_sim[norm_name] = {"dtype": "I8", "shape": [rows, q_cols], "data_offsets": [data_bytes, data_bytes + w_bytes]}
            data_bytes += w_bytes
            out_header_sim[norm_name + "_scale"] = {"dtype": "F32", "shape": s_shape, "data_offsets": [data_bytes, data_bytes + s_bytes]}
            data_bytes += s_bytes
            cq_name = norm_name.removesuffix("weight") + "comfy_quant"
            out_header_sim[cq_name] = {"dtype": "U8", "shape": [c_bytes], "data_offsets": [data_bytes, data_bytes + c_bytes]}
            data_bytes += c_bytes
            counts[out_dt] += 1
            q_count += 1
        else:
            if keep_untouched_dtype and not info.is_scaled_fp8:
                out_dt = in_dt
                out_b = in_bytes
                act = "keep"
            elif in_dt in FLOAT_ST_TYPES and (not keep_untouched_dtype or in_dt in ("F8_E4M3", "F8_E5M2")):
                out_dt = "F32" if not keep_untouched_dtype else "F16"
                out_b = math.prod(shape) * SAFETENSORS_DTYPE_BYTES[out_dt]
                act = "cast_f32" if out_dt == "F32" else "fp16"
            else:
                out_dt = in_dt
                out_b = in_bytes
                act = "keep"
            entries.append(
                DiffusionPlanEntry(
                    name=norm_name,
                    source_name=orig_name,
                    shape=shape,
                    in_dtype=in_dt,
                    out_dtype=out_dt,
                    action=act,
                    in_bytes=in_bytes,
                    out_bytes=out_b,
                    component=comp,
                )
            )
            out_header_sim[norm_name] = {"dtype": out_dt, "shape": list(shape), "data_offsets": [data_bytes, data_bytes + out_b]}
            data_bytes += out_b
            counts[out_dt] += 1
            k_count += 1

    raw_h = _codec(out_header_sim)
    raw_h += b" " * ((-(8 + len(raw_h))) % 64)
    header_bytes = 8 + len(raw_h)

    return DiffusionPlan(
        info=info,
        fmt=fmt,
        entries=entries,
        header_bytes=header_bytes,
        data_bytes=data_bytes,
        total_bytes=header_bytes + data_bytes,
        quantized_count=q_count,
        kept_count=k_count,
        fallbacks=fallbacks,
        counts=dict(counts),
        warnings=list(info.warnings),
    )


# ---------------------------------------------------------------------------
# Pure-PyTorch Walsh-Hadamard fallback + comfy_kitchen accelerated ConvRot
# ---------------------------------------------------------------------------

def _hadamard_matrix(size: int, device, dtype):
    """Exact base-4 Kronecker Walsh-Hadamard matrix matching comfy_kitchen._build_hadamard."""
    import torch

    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        device=device,
        dtype=dtype,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    return h / math.sqrt(size)


def _int8_convrot_quantize(weight, hadamard_cache: dict):
    """Symmetric per-output-channel INT8 ConvRot matching ComfyUI / comfy-kitchen bit-for-bit."""
    import torch

    cols = weight.shape[1]
    group = next((g for g in (256, 64, 16, 4) if cols % g == 0), None)
    if group is not None:
        key = (group, str(weight.device))
        h = hadamard_cache.get(key)
        if h is None:
            try:
                from comfy_kitchen.tensor.int8_utils import _build_hadamard

                h = _build_hadamard(group, weight.device, torch.float32)
            except Exception:
                h = _hadamard_matrix(group, weight.device, torch.float32)
            hadamard_cache[key] = h
        rows = weight.shape[0]
        weight = (weight.reshape(rows, cols // group, group) @ h.T).reshape(rows, cols)

    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-9) / 127.0
    codes = (weight / scale).round().clamp(-128, 127).to(torch.int8)
    return codes, scale


def _build_lora_map(lora_path: Path, valid_names: set[str]) -> tuple[dict[str, tuple[str, str, str | None]], float | None, float | None]:
    header, meta, _ = read_safetensors_header(lora_path)
    meta_alpha = None
    for k in ("lora_alpha", "ss_network_alpha"):
        if meta.get(k) is not None:
            v = float(meta[k])
            if math.isfinite(v) and v > 0:
                meta_alpha = v
                break
    meta_rank = None
    for k in ("lora_rank", "ss_network_dim"):
        if meta.get(k) is not None:
            v = float(meta[k])
            if math.isfinite(v) and v > 0:
                meta_rank = v
                break

    pairs: dict[str, dict[str, str]] = {}
    for key in header:
        norm = key
        for prefix in ("model.diffusion_model.", "diffusion_model."):
            if norm.startswith(prefix):
                norm = norm.removeprefix(prefix)
                break
        if norm.endswith(".lora_down.weight"):
            base = norm.removesuffix(".lora_down.weight") + ".weight"
            pairs.setdefault(base, {})["down"] = key
        elif norm.endswith(".lora_up.weight"):
            base = norm.removesuffix(".lora_up.weight") + ".weight"
            pairs.setdefault(base, {})["up"] = key
        elif norm.endswith(".alpha"):
            base = norm.removesuffix(".alpha") + ".weight"
            pairs.setdefault(base, {})["alpha"] = key

    resolved: dict[str, tuple[str, str, str | None]] = {}
    for base, entry in pairs.items():
        if "down" not in entry or "up" not in entry:
            continue
        # Match either stripped or prefixed target key
        target = base if base in valid_names else (
            f"model.diffusion_model.{base}" if f"model.diffusion_model.{base}" in valid_names else None
        )
        if target is not None:
            resolved[target] = (entry["down"], entry["up"], entry.get("alpha"))
    require(bool(resolved), f"LoRA {lora_path.name} matched 0 layers in target model")
    return resolved, meta_alpha, meta_rank


def _tensor_to_bytes(tensor) -> bytes:
    return memoryview(tensor.detach().contiguous().cpu().numpy()).cast("B").tobytes()


def convert_diffusion_safetensors(
    source: Path,
    output: Path | None,
    fmt: str = "int8_convrot",
    *,
    device: str = "auto",
    quantize_clip_vae: bool = False,
    quantize_all_2d: bool = False,
    keep_untouched_dtype: bool = True,
    bake_lora: Path | None = None,
    lora_strength: float = 1.0,
    conflict: str = "error",
    on_event: EventCallback | None = None,
    print_text: bool = True,
) -> dict[str, Any]:
    """Stream-convert a diffusion/encoder .safetensors model into native ComfyUI ConvRot or FP16/BF16."""
    import torch
    from safetensors import safe_open

    src = Path(source).resolve(strict=True)
    info, src_header, _src_meta = inspect_diffusion_safetensors(src)
    plan = plan_diffusion_safetensors(
        info,
        src_header,
        fmt,
        quantize_clip_vae=quantize_clip_vae,
        quantize_all_2d=quantize_all_2d,
        keep_untouched_dtype=keep_untouched_dtype,
    )

    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device
    if fmt == "w4a4_convrot":
        try:
            import comfy_kitchen as ck
        except ImportError as exc:
            raise ValueError("W4A4 ConvRot requires comfy-kitchen installed in the torch Python environment") from exc
        require(dev.startswith("cuda") and torch.cuda.is_available(), "W4A4 ConvRot requires CUDA GPU")
    else:
        ck = None

    suffix_map = {
        "int8_convrot": "INT8-ConvRot",
        "w4a4_convrot": "W4A4-ConvRot",
        "fp16": "FP16",
        "bf16": "BF16",
    }
    dst_raw = (output or src.with_name(f"{src.stem}-{suffix_map[fmt]}.safetensors")).absolute()
    require(dst_raw.suffix.lower() == ".safetensors", "Diffusion output must use .safetensors extension")
    require(dst_raw.resolve() != src, "Source and destination are identical")

    if conflict == "rename":
        dst = dst_raw
        idx = 2
        while dst.exists() or dst.with_suffix(".json").exists():
            dst = dst_raw.with_name(f"{dst_raw.stem}-{idx}{dst_raw.suffix}")
            idx += 1
    else:
        dst = dst_raw

    report = dst.with_suffix(".json")
    overwrite = conflict == "overwrite"
    if not overwrite:
        for p in (dst, report):
            require(not p.exists() and not p.is_symlink(), f"Already exists: {p}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(dst.parent).free >= plan.total_bytes + 4 * 1024**2,
        "Insufficient free space",
    )

    # Load scaled FP8 weight scales if present
    fp8_scales: dict[str, Any] = {}
    if info.is_scaled_fp8:
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            for e in plan.entries:
                if e.in_dtype == "F8_E4M3":
                    sname = e.source_name + "_scale"
                    if sname in src_header:
                        fp8_scales[e.source_name] = sf.get_tensor(sname).float().clone()

    lora_map: dict[str, tuple[str, str, str | None]] = {}
    lora_meta_alpha: float | None = None
    lora_meta_rank: float | None = None
    if bake_lora is not None:
        valid_names = {e.name for e in plan.entries}
        lora_map, lora_meta_alpha, lora_meta_rank = _build_lora_map(Path(bake_lora), valid_names)

    # Build exact output safetensors header
    out_meta = {
        "format": "pt",
        "source": src.name,
        "quantizer": fmt,
        "architecture": info.architecture,
    }
    if info.is_scaled_fp8:
        out_meta["source_quantization"] = "scaled_fp8_e4m3fn"
    if bake_lora is not None:
        out_meta["baked_lora"] = Path(bake_lora).name
        out_meta["baked_lora_strength"] = str(lora_strength)

    out_header: dict[str, Any] = {"__metadata__": out_meta}
    pos = 0
    entry_cfgs: dict[str, bytes] = {}
    for e in plan.entries:
        if e.action in ("int8_convrot", "w4a4_convrot"):
            rows, cols = e.shape
            cfg, _grp = _convrot_layer_config(e.action, cols)
            cfg_b = _codec(cfg)
            entry_cfgs[e.name] = cfg_b
            q_cols = cols // 2 if e.action == "w4a4_convrot" else cols
            w_b = rows * q_cols
            s_shape = [rows] if e.action == "w4a4_convrot" else [rows, 1]
            s_b = rows * 4
            c_b = len(cfg_b)
            out_header[e.name] = {"dtype": "I8", "shape": [rows, q_cols], "data_offsets": [pos, pos + w_b]}
            pos += w_b
            out_header[e.name + "_scale"] = {"dtype": "F32", "shape": s_shape, "data_offsets": [pos, pos + s_b]}
            pos += s_b
            cq_name = e.name.removesuffix("weight") + "comfy_quant"
            out_header[cq_name] = {"dtype": "U8", "shape": [c_b], "data_offsets": [pos, pos + c_b]}
            pos += c_b
        else:
            out_header[e.name] = {"dtype": e.out_dtype, "shape": list(e.shape), "data_offsets": [pos, pos + e.out_bytes]}
            pos += e.out_bytes

    raw_h = _codec(out_header)
    raw_h += b" " * ((-(8 + len(raw_h))) % 64)
    prefix = struct.pack("<Q", len(raw_h)) + raw_h
    total_bytes = len(prefix) + pos

    _emit(
        on_event,
        {
            "event": "start",
            "total_tensors": len(plan.entries),
            "total_bytes": total_bytes,
        },
    )
    if print_text:
        print(
            f"{info.arch_label} -> {fmt} ({dev}) | {len(plan.entries)} tensors ({plan.quantized_count} quantized) | {format_bytes(total_bytes)}",
            flush=True,
        )

    stage = dst.with_suffix(".safetensors.partial")
    if stage.exists():
        stage.unlink()

    start = time.monotonic()
    digest = hashlib.sha256()
    hadamard_cache: dict[tuple[int, str], Any] = {}
    _, _, src_data_start = read_safetensors_header(src)
    n_merged = 0

    try:
        with ExitStack() as stack, torch.inference_mode():
            sf = stack.enter_context(safe_open(str(src), framework="pt", device="cpu"))
            raw_src = stack.enter_context(src.open("rb"))
            lor = (
                stack.enter_context(safe_open(str(bake_lora), framework="pt", device="cpu"))
                if bake_lora is not None
                else None
            )
            out = stack.enter_context(stage.open("xb"))
            out.write(prefix)
            digest.update(prefix)
            written = len(prefix)

            def _write_blob(data: bytes) -> None:
                nonlocal written
                out.write(data)
                digest.update(data)
                written += len(data)

            for idx_e, e in enumerate(plan.entries, 1):
                need_lora = lor is not None and e.name in lora_map
                if e.action == "keep" and not need_lora and e.source_name not in fp8_scales:
                    # Fast zero-copy raw byte transfer (no FP32 conversion overhead!)
                    a_off, b_off = src_header[e.source_name]["data_offsets"]
                    raw_src.seek(src_data_start + a_off)
                    rem = b_off - a_off
                    while rem > 0:
                        chunk = raw_src.read(min(rem, 16 * 1024 * 1024))
                        require(bool(chunk), f"Truncated read on {e.source_name}")
                        _write_blob(chunk)
                        rem -= len(chunk)
                else:
                    w = sf.get_tensor(e.source_name).float()
                    if e.source_name in fp8_scales:
                        w.mul_(fp8_scales[e.source_name])
                    if need_lora:
                        w = w.to(dev)
                        d_key, u_key, a_key = lora_map[e.name]
                        down = lor.get_tensor(d_key).to(device=dev, dtype=torch.float32)
                        up = lor.get_tensor(u_key).to(device=dev, dtype=torch.float32)
                        rank = float(down.shape[0])
                        if a_key is not None:
                            scale = lora_strength * (float(lor.get_tensor(a_key).float().item()) / rank)
                        elif lora_meta_alpha is not None:
                            denom = lora_meta_rank if lora_meta_rank is not None else rank
                            scale = lora_strength * (lora_meta_alpha / denom)
                        else:
                            scale = lora_strength
                        w.addmm_(up, down, beta=1.0, alpha=scale)
                        del down, up
                        n_merged += 1

                    require(torch.isfinite(w).all().item(), f"Non-finite values in {e.name}")

                    if e.action == "w4a4_convrot":
                        w = w.to(dev)
                        q, s = ck.quantize_convrot_w4a4_weight(
                            w, convrot_groupsize=256, stochastic_rounding=0
                        )
                        s = s.reshape(-1)
                        _write_blob(_tensor_to_bytes(q))
                        _write_blob(_tensor_to_bytes(s))
                        _write_blob(entry_cfgs[e.name])
                        del q, s
                    elif e.action == "int8_convrot":
                        w = w.to(dev)
                        q, s = _int8_convrot_quantize(w, hadamard_cache)
                        _write_blob(_tensor_to_bytes(q))
                        _write_blob(_tensor_to_bytes(s))
                        _write_blob(entry_cfgs[e.name])
                        del q, s
                    elif e.action == "fp16":
                        _write_blob(_tensor_to_bytes(w.to(torch.float16)))
                    elif e.action == "bf16":
                        # Convert via numpy uint16 view since numpy has no native bfloat16
                        b16 = w.to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy().tobytes()
                        _write_blob(b16)
                    else:
                        _write_blob(_tensor_to_bytes(w))
                    del w

                elapsed = time.monotonic() - start
                _emit(
                    on_event,
                    {
                        "event": "progress",
                        "index": idx_e,
                        "total": len(plan.entries),
                        "tensor": e.name,
                        "dtype": e.out_dtype,
                        "bytes_done": written,
                        "bytes_total": total_bytes,
                        "elapsed": round(elapsed, 2),
                    },
                )
                if print_text and (idx_e == 1 or idx_e % 50 == 0 or idx_e == len(plan.entries)):
                    print(f"{idx_e}/{len(plan.entries)}  {e.name}  {e.out_dtype}  {elapsed:.1f}s", flush=True)

            out.flush()
            os.fsync(out.fileno())

        require(written == total_bytes, f"Size mismatch: wrote {written} vs expected {total_bytes}")
        file_sha = digest.hexdigest()
        _emit(on_event, {"event": "hash", "sha256": file_sha})
        if print_text:
            print("SHA-256", file_sha, flush=True)

        # Quick header & contiguity verification before publish
        v_res = verify_safetensors_file(stage, print_text=False)
        require(v_res["ok"], f"Post-write verification failed: {v_res['errors']}")

        elapsed = round(time.monotonic() - start, 2)
        record = {
            "format": "safetensors",
            "quantizer": fmt,
            "architecture": info.architecture,
            "device": dev,
            "input": src.name,
            "output": dst.name,
            "bytes": total_bytes,
            "sha256": file_sha,
            "quantized_matrices": plan.quantized_count,
            "kept_tensors": plan.kept_count,
            "merged_lora_layers": n_merged,
            "counts": plan.counts,
            "seconds": elapsed,
            "tensors": [
                {
                    "name": e.name,
                    "in": e.in_dtype,
                    "out": e.out_dtype,
                    "shape": list(e.shape),
                    "bytes": e.out_bytes,
                }
                for e in plan.entries
            ],
        }
        tmp_manifest = dst.with_suffix(".json.partial")
        tmp_manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, report)
        os.replace(stage, dst)

        _emit(
            on_event,
            {
                "event": "done",
                "output": str(dst),
                "manifest": str(report),
                "sha256": file_sha,
                "bytes": total_bytes,
                "seconds": elapsed,
                "counts": plan.counts,
            },
        )
        if print_text:
            print(f"OK in {elapsed} s. Manifest: {report}", flush=True)
        return record
    except BaseException:
        stage.unlink(missing_ok=True)
        raise


def verify_safetensors_file(
    path: Path,
    *,
    expect_sha256: str | None = None,
    on_event: EventCallback | None = None,
    print_text: bool = True,
) -> dict[str, Any]:
    """Verify a .safetensors file (structure, .comfy_quant JSON & scales, optional manifest, SHA-256)."""
    p = Path(path).resolve(strict=True)
    errors: list[str] = []
    counts: dict[str, int] = {}
    arch = ""
    tensor_count = 0
    actual_sha = ""
    mode = "structure"

    try:
        info, header, meta = inspect_diffusion_safetensors(p)
        arch = info.architecture
        tensor_count = len(header)
        counts = dict(info.source_dtypes)
        _, _, data_start = read_safetensors_header(p)

        # Validate every .comfy_quant metadata blob and its paired weight/scale
        cq_keys = [k for k in header if k.endswith(".comfy_quant")]
        with p.open("rb") as f:
            for cqk in cq_keys:
                a, b = header[cqk]["data_offsets"]
                f.seek(data_start + a)
                raw = exact(f, b - a)
                try:
                    cfg = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    errors.append(f"{cqk}: invalid JSON ({exc})")
                    continue
                base_w = cqk.removesuffix("comfy_quant") + "weight"
                if base_w not in header:
                    errors.append(f"{cqk}: missing paired weight {base_w}")
                elif (base_w + "_scale") not in header:
                    errors.append(f"{cqk}: missing paired scale {base_w}_scale")
                if len(errors) >= 10:
                    break

        # Check sidecar manifest if present
        mpath = p.with_suffix(".json")
        if mpath.is_file():
            try:
                mdata = load_json(mpath)
                if isinstance(mdata, dict) and mdata.get("format") == "safetensors" and "bytes" in mdata:
                    mode = "manifest"
                    if mdata["bytes"] != p.stat().st_size:
                        errors.append(f"Size mismatch vs manifest: {p.stat().st_size} vs {mdata['bytes']}")
                    if not expect_sha256 and isinstance(mdata.get("sha256"), str):
                        expect_sha256 = mdata["sha256"]
            except Exception:
                pass

        _emit(on_event, {"event": "hashing", "path": str(p)})
        actual_sha = sha256_file(p)
        _emit(on_event, {"event": "hash", "sha256": actual_sha})
        if print_text:
            print(f"{arch} ({mode})", counts, flush=True)
            print("SHA-256", actual_sha, flush=True)

        if expect_sha256 and actual_sha != expect_sha256.lower():
            errors.append(f"SHA-256 mismatch: expected {expect_sha256.lower()[:16]}..., got {actual_sha[:16]}...")
    except Exception as exc:
        errors.append(str(exc))

    ok = len(errors) == 0
    res = {
        "ok": ok,
        "mode": mode,
        "path": str(p),
        "architecture": arch,
        "tensor_count": tensor_count,
        "counts": counts,
        "sha256": actual_sha,
        "expected_sha256": (expect_sha256 or "").lower(),
        "errors": errors,
    }
    _emit(on_event, {"event": "verify", **res})
    if print_text:
        print("OK" if ok else f"ERROR: {'; '.join(errors)}", flush=True)
    return res


def detect_torch_python() -> tuple[Path | None, bool]:
    """Find a Python interpreter with torch + safetensors (and check if comfy_kitchen is present)."""
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    roots: list[Path] = []
    for base in (here, here.parent, here.parent.parent, here.parent.parent.parent, Path.cwd().resolve()):
        if base not in roots:
            roots.append(base)
    cands: list[Path] = []
    for r in roots:
        for rel in (r / ".venv" / "Scripts" / "python.exe", r / ".venv" / "bin" / "python"):
            if rel.is_file() and rel not in cands:
                cands.append(rel)
    if not getattr(sys, "frozen", False):
        cur = Path(sys.executable)
        if cur.is_file() and cur not in cands:
            cands.append(cur)
    which_py = shutil.which("python") or shutil.which("python3")
    if which_py:
        wp = Path(which_py)
        if wp.is_file() and wp not in cands:
            cands.append(wp)

    for py in cands:
        try:
            r = subprocess.run(
                [str(py), "-c", "import torch, safetensors, importlib.util as u; print(int(bool(u.find_spec('comfy_kitchen'))))"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if r.returncode == 0:
                return py, r.stdout.strip() == "1"
        except Exception:
            continue
    return None, False
