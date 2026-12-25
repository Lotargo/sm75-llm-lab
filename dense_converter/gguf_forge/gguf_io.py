"""Architecture-agnostic GGUF v3 reader, metadata extractor, and header writer."""

from __future__ import annotations

import io
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Any

from .types import (
    CODE_TO_TYPE,
    FORMATS,
    LIMIT,
    RAW_TYPES,
    ROLE_GROUPS,
    TYPES,
    ModelInfo,
    Tensor,
    align,
    exact,
    gguf_array_len,
    gguf_field,
    gguf_value,
    pack,
    pack_string,
    read_num,
    read_string,
    require,
)


def validate_ranges(ts: list[Tensor]) -> None:
    require(len(ts) == len({t.name for t in ts}) > 0, "Duplicate or empty tensor list")
    # Collect contiguous single-file tensors for overlap checking
    by_path: dict[Path, list[tuple[int, int, str]]] = {}
    sizes: dict[Path, int] = {}
    for t in ts:
        require(
            t.dtype in TYPES
            and 1 <= len(t.dims) <= 4
            and all(type(n) is int and 0 < n <= 4_000_000 for n in t.dims),
            f"Invalid shape/type: {t.name} ({t.dims}, {t.dtype})",
        )
        if t.slices:
            total = 0
            for sp, off, blen in t.slices:
                if sp not in sizes:
                    sizes[sp] = sp.stat().st_size
                require(off >= 0 and blen > 0 and off + blen <= sizes[sp], f"Truncated slice: {t.name}")
                by_path.setdefault(sp, []).append((off, off + blen, t.name))
                total += blen
            require(total == t.size(), f"Slice byte length mismatch for {t.name}")
        else:
            if t.path not in sizes:
                sizes[t.path] = t.path.stat().st_size
            end = t.offset + t.size()
            require(t.offset >= 0 and end <= sizes[t.path], f"Truncated data: {t.name}")
            by_path.setdefault(t.path, []).append((t.offset, end, t.name))

    for sp, intervals in by_path.items():
        intervals.sort(key=lambda x: x[0])
        prev_end = 0
        for begin, end, name in intervals:
            require(begin >= prev_end, f"Overlapping tensor: {name} in {sp.name}")
            prev_end = end


def read_gguf(path: Path) -> tuple[dict[str, bytes], list[Tensor], int]:
    """Read a GGUF v3 file (any architecture, rank 1..4, any known GGML dtype).

    Returns (raw_meta_dict, tensors, alignment).
    """
    with path.open("rb") as f:
        magic = exact(f, 8)
        require(magic == b"GGUF\x03\0\0\0", "Need little-endian GGUF v3")
        count, nkv = read_num(f, "Q"), read_num(f, "Q")
        require(0 < count <= 200_000 and 0 < nkv < 100_000, "Invalid GGUF counts")

        meta: dict[str, bytes] = {}
        for _ in range(nkv):
            key = read_string(f)
            require(key not in meta, f"Duplicate GGUF metadata key: {key}")
            require(
                not key.startswith("split."),
                f"Split GGUF files are not supported yet (found key {key}). Merge shards first.",
            )
            begin = f.tell()
            kind = read_num(f, "I")
            n = 1
            if kind == 9:
                kind, n = read_num(f, "I"), read_num(f, "Q")
            require(
                kind < len(FORMATS) and kind != 9 and n <= 10_000_000,
                f"Unsupported metadata type {kind} for key {key}",
            )
            if kind == 8:
                for _ in range(n):
                    size = read_num(f, "Q")
                    require(size <= LIMIT, f"Bad GGUF string length in {key}")
                    f.seek(size, 1)
            else:
                f.seek(n * struct.calcsize("<" + FORMATS[kind]), 1)
            end = f.tell()
            require(end <= LIMIT, "Oversized GGUF metadata")
            f.seek(begin)
            meta[key] = exact(f, end - begin)

        a = int(gguf_value(meta.get("general.alignment", gguf_field(4, 32))))
        require(a >= 8 and (a & (a - 1)) == 0, f"Invalid GGUF alignment: {a}")

        info: list[tuple[str, tuple[int, ...], str, int]] = []
        for _ in range(count):
            name = read_string(f)
            nd = read_num(f, "I")
            require(1 <= nd <= 4, f"Unsupported tensor rank {nd} for {name}")
            dims = tuple(read_num(f, "Q") for _ in range(nd))
            typ, off = read_num(f, "I"), read_num(f, "Q")
            require(
                typ in CODE_TO_TYPE,
                f"{name}: unsupported GGML type ID {typ}",
            )
            require(
                off % a == 0,
                f"{name}: tensor offset {off} not aligned to {a} bytes",
            )
            info.append((name, dims, CODE_TO_TYPE[typ], off))
        start = align(f.tell(), a)

    ts = [Tensor(k, d, t, path, start + o) for k, d, t, o in info]
    validate_ranges(ts)
    return meta, ts, a


def build_header(
    meta: dict[str, bytes],
    rows: list[tuple[Tensor, str, int]],
    file_type: int,
    alignment: int = 32,
) -> bytes:
    """Serialize a deterministic GGUF v3 header for the planned tensors."""
    out_meta = dict(meta)
    for k in ("general.file_type", "general.quantization_version"):
        out_meta.pop(k, None)
    out_meta["general.quantization_version"] = gguf_field(4, 2)
    out_meta["general.file_type"] = gguf_field(4, int(file_type))

    out = io.BytesIO()
    out.write(pack("4sIQQ", b"GGUF", 3, len(rows), len(out_meta)))
    for k, v in out_meta.items():
        out.write(pack_string(k) + v)
    for t, kind, offset in rows:
        out.write(
            pack_string(t.name)
            + pack(
                "I" + "Q" * len(t.dims) + "IQ",
                len(t.dims),
                *t.dims,
                TYPES[kind][0],
                offset,
            )
        )
    pad = align(out.tell(), alignment) - out.tell()
    if pad:
        out.write(bytes(pad))
    return out.getvalue()


def _meta_scalar(meta: dict[str, bytes], *keys: str) -> Any:
    for k in keys:
        raw = meta.get(k)
        if raw is not None:
            try:
                return gguf_value(raw)
            except Exception:
                continue
    return None


def model_info_from_gguf_meta(
    source_path: Path,
    source_kind: str,
    meta: dict[str, bytes],
    ts: list[Tensor],
    alignment: int = 32,
    extra_warnings: list[str] | None = None,
) -> ModelInfo:
    arch = str(_meta_scalar(meta, "general.architecture") or "unknown")
    name = str(_meta_scalar(meta, "general.name") or source_path.stem)

    def arch_int(*suffixes: str) -> int | None:
        val = _meta_scalar(meta, *(f"{arch}.{s}" for s in suffixes))
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return int(val)
        return None

    block_count = arch_int("block_count", "vision.block_count", "audio.block_count")
    if block_count is None:
        # Infer from blk.<N> or v.blk.<N> tensor names
        layers = [t.layer for t in ts if t.layer is not None]
        block_count = (max(layers) + 1) if layers else 0

    embd = arch_int("embedding_length", "vision.embedding_length")
    ffn = arch_int("feed_forward_length", "expert_feed_forward_length", "vision.feed_forward_length")
    heads = arch_int("attention.head_count", "vision.attention.head_count")
    kv_heads = arch_int("attention.head_count_kv")
    ctx = arch_int("context_length")
    exp_cnt = arch_int("expert_count")
    exp_used = arch_int("expert_used_count")

    vocab_size = None
    if "tokenizer.ggml.tokens" in meta:
        vocab_size = gguf_array_len(meta["tokenizer.ggml.tokens"])

    tok_model = str(_meta_scalar(meta, "tokenizer.ggml.model") or "")
    tok_pre = str(_meta_scalar(meta, "tokenizer.ggml.pre") or "")
    has_chat = "tokenizer.chat_template" in meta

    names = {t.name for t in ts}
    tied = "token_embd.weight" in names and "output.weight" not in names

    dtype_counts = dict(Counter(t.dtype for t in ts))
    source_bytes = sum(t.size() for t in ts)
    present_set = {t.group for t in ts}
    groups_present = [g for g in ROLE_GROUPS if g in present_set]

    warnings: list[str] = list(extra_warnings or [])
    if any(dt not in RAW_TYPES for dt in dtype_counts):
        warnings.append("source_already_quantized")
    if "tokenizer.ggml.tokens" not in meta:
        warnings.append("missing_tokenizer")
    if exp_cnt or "moe_experts" in present_set:
        warnings.append("moe_model")
    if alignment != 32:
        warnings.append(f"non_standard_alignment:{alignment}")

    return ModelInfo(
        source_path=source_path,
        source_kind=source_kind,
        name=name,
        architecture=arch,
        block_count=block_count,
        embedding_length=embd,
        feed_forward_length=ffn,
        head_count=heads,
        head_count_kv=kv_heads,
        context_length=ctx,
        vocab_size=vocab_size,
        expert_count=exp_cnt,
        expert_used_count=exp_used,
        tokenizer_model=tok_model,
        tokenizer_pre=tok_pre,
        has_chat_template=has_chat,
        tied_embeddings=tied,
        tensor_count=len(ts),
        source_dtypes=dtype_counts,
        source_bytes=source_bytes,
        groups_present=groups_present,
        warnings=warnings,
        alignment=alignment,
    )


def sort_tensors_canonical(ts: list[Tensor]) -> list[Tensor]:
    """Deterministic ordering: non-block tensors first, then blk.0, blk.1, ... by name."""
    def _key(t: Tensor) -> tuple[int, str]:
        m = re.fullmatch(r"blk\.(\d+)\..+", t.name)
        return (int(m.group(1)) if m else -1, t.name)

    return sorted(ts, key=_key)
