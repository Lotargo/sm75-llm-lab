"""Core data types, GGML type registry, GGUF binary helpers, and role grouping."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any

# GGUF scalar format codes indexed by GGUF value type ID (0..12)
FORMATS = "BbHhIif?xxQqd"
LIMIT = 128 * 1024**2


@dataclass(frozen=True)
class GGMLTypeInfo:
    name: str
    code: int
    block_size: int
    block_bytes: int
    is_raw: bool = False
    requires_imatrix: bool = False
    imatrix_gated: bool = False  # Hidden/disabled in UI until an imatrix is loaded
    can_quantize: bool = True

    @property
    def bpw(self) -> float:
        return (self.block_bytes * 8.0) / self.block_size


# Complete catalog of GGML types supported by llama.cpp ggml-base.
TYPE_CATALOG: dict[str, GGMLTypeInfo] = {
    "F32": GGMLTypeInfo("F32", 0, 1, 4, is_raw=True),
    "F16": GGMLTypeInfo("F16", 1, 1, 2, is_raw=True),
    "BF16": GGMLTypeInfo("BF16", 30, 1, 2, is_raw=True),
    "Q8_0": GGMLTypeInfo("Q8_0", 8, 32, 34),
    "Q6_K": GGMLTypeInfo("Q6_K", 14, 256, 210),
    "Q5_K": GGMLTypeInfo("Q5_K", 13, 256, 176),
    "Q5_1": GGMLTypeInfo("Q5_1", 7, 32, 24),
    "Q5_0": GGMLTypeInfo("Q5_0", 6, 32, 22),
    "Q4_K": GGMLTypeInfo("Q4_K", 12, 256, 144),
    "Q4_1": GGMLTypeInfo("Q4_1", 3, 32, 20),
    "Q4_0": GGMLTypeInfo("Q4_0", 2, 32, 18),
    "IQ4_NL": GGMLTypeInfo("IQ4_NL", 20, 32, 18),
    "IQ4_XS": GGMLTypeInfo("IQ4_XS", 23, 256, 136),
    "MXFP4": GGMLTypeInfo("MXFP4", 39, 32, 17),
    "Q3_K": GGMLTypeInfo("Q3_K", 11, 256, 110),
    "Q2_K": GGMLTypeInfo("Q2_K", 10, 256, 84),
    "IQ3_S": GGMLTypeInfo("IQ3_S", 21, 256, 110, imatrix_gated=True),
    "IQ3_XXS": GGMLTypeInfo("IQ3_XXS", 18, 256, 98, imatrix_gated=True),
    "IQ2_S": GGMLTypeInfo("IQ2_S", 22, 256, 82, imatrix_gated=True),
    "IQ2_XS": GGMLTypeInfo(
        "IQ2_XS", 17, 256, 74, requires_imatrix=True, imatrix_gated=True
    ),
    "IQ2_XXS": GGMLTypeInfo(
        "IQ2_XXS", 16, 256, 66, requires_imatrix=True, imatrix_gated=True
    ),
    "TQ1_0": GGMLTypeInfo("TQ1_0", 34, 256, 54, can_quantize=False),
    "TQ2_0": GGMLTypeInfo("TQ2_0", 35, 256, 66, can_quantize=False),
    "IQ1_S": GGMLTypeInfo(
        "IQ1_S", 19, 256, 50, requires_imatrix=True, imatrix_gated=True, can_quantize=False
    ),
    "IQ1_M": GGMLTypeInfo("IQ1_M", 29, 256, 56, imatrix_gated=True, can_quantize=False),
}

# Backwards-compatible tuple table: name -> (code, block_size, block_bytes)
TYPES: dict[str, tuple[int, int, int]] = {
    k: (v.code, v.block_size, v.block_bytes) for k, v in TYPE_CATALOG.items()
}
CODE_TO_TYPE: dict[int, str] = {v.code: k for k, v in TYPE_CATALOG.items()}
RAW_TYPES: frozenset[str] = frozenset(k for k, v in TYPE_CATALOG.items() if v.is_raw)

# Ordered target types shown in GUI selectors
STANDARD_MATRIX_TYPES: tuple[str, ...] = (
    "F32",
    "F16",
    "BF16",
    "Q8_0",
    "Q6_K",
    "Q5_K",
    "Q5_1",
    "Q5_0",
    "Q4_K",
    "Q4_1",
    "Q4_0",
    "IQ4_NL",
    "IQ4_XS",
    "MXFP4",
    "Q3_K",
    "Q2_K",
)
IMATRIX_MATRIX_TYPES: tuple[str, ...] = (
    "IQ3_S",
    "IQ3_XXS",
    "IQ2_S",
    "IQ2_XS",
    "IQ2_XXS",
)
VECTOR_TYPES: tuple[str, ...] = ("F32", "F16", "BF16")

# Mapping dominant matrix dtype -> LlamaFileType integer code for file_type="auto"
AUTO_FILE_TYPE: dict[str, int] = {
    "F32": 0,
    "F16": 1,
    "BF16": 32,
    "Q4_0": 2,
    "Q4_1": 3,
    "Q8_0": 7,
    "Q5_0": 8,
    "Q5_1": 9,
    "Q2_K": 10,
    "Q3_K": 12,  # MOSTLY_Q3_K_M
    "Q4_K": 15,  # MOSTLY_Q4_K_M
    "Q5_K": 17,  # MOSTLY_Q5_K_M
    "Q6_K": 18,  # MOSTLY_Q6_K
    "IQ2_XXS": 19,
    "IQ2_XS": 20,
    "IQ3_XXS": 23,
    "IQ4_NL": 25,
    "IQ3_S": 26,
    "IQ2_S": 28,
    "IQ4_XS": 30,
    "MXFP4": 38,
}

# Logical role groups for UI precision editing
ROLE_GROUPS: tuple[str, ...] = (
    "embeddings",
    "output",
    "attention",
    "ffn_gate_up",
    "ffn_down",
    "moe_experts",
    "moe_shared",
    "moe_router",
    "norms",
    "other",
)


def require(ok: Any, message: str) -> None:
    if not ok:
        raise ValueError(message)


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def load_json(path: Path) -> Any:
    require(path.stat().st_size <= LIMIT, f"Oversized JSON: {path.name}")
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exact(f, n: int) -> bytes:
    require(0 <= n <= LIMIT, "Invalid read size")
    data = f.read(n)
    require(len(data) == n, "Truncated input")
    return data


def pack(fmt: str, *values: Any) -> bytes:
    return struct.pack("<" + fmt, *values)


def read_num(f, fmt: str) -> Any:
    return struct.unpack("<" + fmt, exact(f, struct.calcsize("<" + fmt)))[0]


def align(size: int, a: int = 32) -> int:
    return (size + a - 1) // a * a


def pack_string(s: str) -> bytes:
    data = s.encode("utf-8")
    return pack("Q", len(data)) + data


def read_string(f) -> str:
    return exact(f, read_num(f, "Q")).decode("utf-8")


def gguf_field(t: int, v: Any) -> bytes:
    if t == 8:
        return pack("I", 8) + pack_string(v)
    if t == 9:
        item, seq = v
        data = (
            b"".join(map(pack_string, seq))
            if item == 8
            else pack(str(len(seq)) + FORMATS[item], *seq)
        )
        return pack("IIQ", 9, item, len(seq)) + data
    return pack("I" + FORMATS[t], t, v)


def gguf_value(raw: bytes) -> Any:
    t = struct.unpack_from("<I", raw)[0]
    if t == 8:
        return raw[12:].decode("utf-8")
    require(t < len(FORMATS) and t != 9, "Expected scalar metadata")
    return struct.unpack("<" + FORMATS[t], raw[4:])[0]


def gguf_array_len(raw: bytes) -> int | None:
    if len(raw) < 16:
        return None
    t = struct.unpack_from("<I", raw)[0]
    if t != 9:
        return None
    return struct.unpack_from("<Q", raw, 8)[0]


_BLK_RE = re.compile(r"^(?:[va]\.)?blk\.(\d+)\.(.+)$")


def parse_tensor_name(name: str) -> tuple[int | None, str, str]:
    """Return (layer_index_or_None, role, suffix) from a GGUF tensor name.

    Examples:
        "blk.12.attn_q.weight" -> (12, "attn_q", "weight")
        "blk.0.ffn_down_exps.weight" -> (0, "ffn_down_exps", "weight")
        "blk.3.attn_k.bias" -> (3, "attn_k", "bias")
        "token_embd.weight" -> (None, "token_embd", "weight")
        "rope_freqs.weight" -> (None, "rope_freqs", "weight")
    """
    m = _BLK_RE.match(name)
    if m:
        layer = int(m.group(1))
        rest = m.group(2)
    else:
        layer = None
        rest = name

    if "." in rest:
        role, suffix = rest.rsplit(".", 1)
    else:
        role, suffix = rest, ""
    return layer, role, suffix


def classify_role_group(name: str, dims: tuple[int, ...]) -> str:
    """Map a GGUF tensor name and shape to a high-level UI role group."""
    _, role, suffix = parse_tensor_name(name)
    r = role.lower()
    # 1D vectors, biases, norms, and tiny conv1d kernels stay unquantized in 'norms'
    if suffix == "bias" or len(dims) == 1:
        if "embd" in r and len(dims) > 1:
            return "embeddings"
        return "norms"
    if "norm" in r or "conv1d" in r or "shortconv" in r:
        return "norms"
    if r in ("token_embd", "pos_embd", "token_types", "per_layer_token_embd") or "embd" in r:
        return "embeddings"
    if r == "output" or r.startswith("cls") or r.startswith("lm_head"):
        return "output"
    if "gate_inp" in r or "router" in r or r.endswith("_gate_inp"):
        return "moe_router"
    if r.startswith("hc_") or r.startswith("output_hc_") or r.startswith("indexer.") or r.startswith("ple_"):
        return "other"
    if "shexp" in r or "shared" in r:
        return "moe_shared"
    if "exps" in r or "_exp" in r or len(dims) >= 3:
        return "moe_experts"
    if r.startswith("attn_") or "qkv" in r or "ssm_" in r or "time_mix" in r:
        return "attention"
    if "ffn_down" in r or "ffn_out" in r:
        return "ffn_down"
    if r.startswith("ffn_") or "mlp" in r:
        return "ffn_gate_up"
    return "other"


def format_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    if n >= 1024**2:
        return f"{n / 1024**2:.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple[int, ...]
    dtype: str
    path: Path
    offset: int
    # Optional multi-shard source list for stacked MoE experts:
    # sequence of (path, offset, byte_length) slices concatenated in order.
    slices: tuple[tuple[Path, int, int], ...] | None = None
    # Optional HF->GGUF transforms:
    # row_perm_heads > 0: Llama/Mistral interleaved->NeoX Q/K row permutation per head
    # add_scalar != 0.0: Gemma2/3 RMSNorm +1.0 shift applied in FP32
    row_perm_heads: int = 0
    add_scalar: float = 0.0

    @property
    def width(self) -> int:
        return self.dims[0]

    @property
    def rank(self) -> int:
        return len(self.dims)

    @property
    def rows(self) -> int:
        return math.prod(self.dims) // self.width

    @property
    def layer(self) -> int | None:
        return parse_tensor_name(self.name)[0]

    @property
    def role(self) -> str:
        return parse_tensor_name(self.name)[1]

    @property
    def suffix(self) -> str:
        return parse_tensor_name(self.name)[2]

    @property
    def group(self) -> str:
        return classify_role_group(self.name, self.dims)

    def can_use_dtype(self, dtype: str) -> bool:
        info = TYPE_CATALOG.get(dtype)
        if info is None:
            return False
        return self.width % info.block_size == 0

    def size(self, dtype: str | None = None) -> int:
        dt = dtype or self.dtype
        require(dt in TYPES, f"{self.name}: unsupported GGML type {dt}")
        _, block, n = TYPES[dt]
        require(
            self.width % block == 0,
            f"{self.name}: {self.width} not divisible by {block} for {dt}",
        )
        return math.prod(self.dims) // block * n


@dataclass
class ModelInfo:
    source_path: Path
    source_kind: str  # "gguf", "hf_folder", "safetensors"
    name: str
    architecture: str
    block_count: int
    embedding_length: int | None = None
    feed_forward_length: int | None = None
    head_count: int | None = None
    head_count_kv: int | None = None
    context_length: int | None = None
    vocab_size: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    tokenizer_model: str = ""
    tokenizer_pre: str = ""
    has_chat_template: bool = False
    tied_embeddings: bool = False
    tensor_count: int = 0
    source_dtypes: dict[str, int] = dc_field(default_factory=dict)
    source_bytes: int = 0
    groups_present: list[str] = dc_field(default_factory=list)
    warnings: list[str] = dc_field(default_factory=list)
    needs_bridge: bool = False
    bridge_reason: str = ""
    alignment: int = 32

    @property
    def is_moe(self) -> bool:
        return bool(
            (self.expert_count and self.expert_count > 0)
            or "moe_experts" in self.groups_present
        )

    @property
    def is_quantized(self) -> bool:
        return any(
            (dt in TYPE_CATALOG and not TYPE_CATALOG[dt].is_raw)
            for dt in self.source_dtypes
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "source_kind": self.source_kind,
            "name": self.name,
            "architecture": self.architecture,
            "block_count": self.block_count,
            "embedding_length": self.embedding_length,
            "feed_forward_length": self.feed_forward_length,
            "head_count": self.head_count,
            "head_count_kv": self.head_count_kv,
            "context_length": self.context_length,
            "vocab_size": self.vocab_size,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "is_moe": self.is_moe,
            "is_quantized": self.is_quantized,
            "tokenizer_model": self.tokenizer_model,
            "tokenizer_pre": self.tokenizer_pre,
            "has_chat_template": self.has_chat_template,
            "tied_embeddings": self.tied_embeddings,
            "tensor_count": self.tensor_count,
            "source_dtypes": self.source_dtypes,
            "source_bytes": self.source_bytes,
            "groups_present": self.groups_present,
            "warnings": self.warnings,
            "needs_bridge": self.needs_bridge,
            "bridge_reason": self.bridge_reason,
            "alignment": self.alignment,
        }


@dataclass
class PlanEntry:
    tensor: Tensor
    dst_dtype: str
    offset: int
    dst_bytes: int
    requested_dtype: str = ""
    fallback_reason: str = ""
    rule_source: str = ""

    @property
    def is_fallback(self) -> bool:
        return bool(self.fallback_reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.tensor.name,
            "role": self.tensor.role,
            "group": self.tensor.group,
            "layer": self.tensor.layer,
            "dims": list(self.tensor.dims),
            "in_dtype": self.tensor.dtype,
            "out_dtype": self.dst_dtype,
            "requested_dtype": self.requested_dtype or self.dst_dtype,
            "in_bytes": self.tensor.size(),
            "out_bytes": self.dst_bytes,
            "fallback_reason": self.fallback_reason,
            "rule_source": self.rule_source,
        }


@dataclass
class ConversionPlan:
    model: ModelInfo
    profile_name: str
    file_type: int
    entries: list[PlanEntry]
    header_bytes: int
    data_bytes: int
    total_bytes: int
    counts: dict[str, int]
    fallbacks: list[PlanEntry]
    warnings: list[str] = dc_field(default_factory=list)
    alignment: int = 32

    @property
    def compression_ratio(self) -> float:
        if self.model.source_bytes <= 0:
            return 1.0
        return self.total_bytes / self.model.source_bytes

    def to_dict(self, include_tensors: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "profile": self.profile_name,
            "file_type": self.file_type,
            "header_bytes": self.header_bytes,
            "data_bytes": self.data_bytes,
            "total_bytes": self.total_bytes,
            "source_bytes": self.model.source_bytes,
            "tensor_count": len(self.entries),
            "counts": self.counts,
            "fallback_count": len(self.fallbacks),
            "fallbacks": [e.to_dict() for e in self.fallbacks],
            "warnings": self.warnings,
        }
        if include_tensors:
            data["tensors"] = [e.to_dict() for e in self.entries]
        return data


@dataclass
class VerifyResult:
    ok: bool
    mode: str  # "structure", "manifest", "profile"
    path: Path
    architecture: str = ""
    tensor_count: int = 0
    counts: dict[str, int] = dc_field(default_factory=dict)
    sha256: str = ""
    expected_sha256: str = ""
    manifest_path: Path | None = None
    profile_name: str = ""
    errors: list[str] = dc_field(default_factory=list)
    warnings: list[str] = dc_field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "path": str(self.path),
            "architecture": self.architecture,
            "tensor_count": self.tensor_count,
            "counts": self.counts,
            "sha256": self.sha256,
            "expected_sha256": self.expected_sha256,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "profile_name": self.profile_name,
            "errors": self.errors,
            "warnings": self.warnings,
        }
