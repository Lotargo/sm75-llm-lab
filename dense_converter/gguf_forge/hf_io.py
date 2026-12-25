"""Universal Hugging Face safetensors + config + tokenizer reader using vendored llama.cpp mappings."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gguf_io import model_info_from_gguf_meta, validate_ranges
from .types import (
    RAW_TYPES,
    ROLE_GROUPS,
    TYPES,
    ModelInfo,
    Tensor,
    exact,
    gguf_field,
    load_json,
    read_num,
    require,
    unique,
)
from .vendor_gguf.constants import MODEL_ARCH, MODEL_ARCH_NAMES
from .vendor_gguf.tensor_mapping import get_tensor_name_map

# Known BPE pre-tokenizer SHA-256 fingerprints -> tokenizer.ggml.pre
BPE_PRE_FINGERPRINTS: dict[str, str] = {
    "0b28ecf38f6989dc0b701e582a12941db3d350fa5e5c6dc08691b13ca7599f4e": "qwen2",
}

ARCH_DEFAULT_PRE: dict[str, str] = {
    "qwen2": "qwen2",
    "qwen2moe": "qwen2",
    "qwen3": "qwen2",
    "qwen3moe": "qwen2",
    "llama": "llama-bpe",
    "gemma2": "default",
    "gemma3": "default",
    "phi3": "default",
}


@dataclass(frozen=True)
class ArchSpec:
    gguf_arch: str
    model_arch: MODEL_ARCH
    permute_qk: bool = False
    norm_add_one: bool = False
    skip_lm_head: bool = False
    is_moe: bool = False


NATIVE_ARCH_BY_MODEL_TYPE: dict[str, ArchSpec] = {
    "qwen3": ArchSpec("qwen3", MODEL_ARCH.QWEN3),
    "qwen3_moe": ArchSpec("qwen3moe", MODEL_ARCH.QWEN3MOE, is_moe=True),
    "qwen2": ArchSpec("qwen2", MODEL_ARCH.QWEN2),
    "qwen2_moe": ArchSpec("qwen2moe", MODEL_ARCH.QWEN2MOE, is_moe=True),
    "llama": ArchSpec("llama", MODEL_ARCH.LLAMA, permute_qk=True),
    "mistral": ArchSpec("llama", MODEL_ARCH.LLAMA, permute_qk=True),
    "gemma2": ArchSpec("gemma2", MODEL_ARCH.GEMMA2, norm_add_one=True, skip_lm_head=True),
    "gemma3": ArchSpec("gemma3", MODEL_ARCH.GEMMA3, norm_add_one=True),
    "gemma3_text": ArchSpec("gemma3", MODEL_ARCH.GEMMA3, norm_add_one=True),
    "phi3": ArchSpec("phi3", MODEL_ARCH.PHI3),
}

NATIVE_ARCH_BY_CLASS: dict[str, ArchSpec] = {
    "Qwen3ForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["qwen3"],
    "Qwen3MoeForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["qwen3_moe"],
    "Qwen2ForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["qwen2"],
    "Qwen2MoeForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["qwen2_moe"],
    "LlamaForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["llama"],
    "MistralForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["mistral"],
    "Gemma2ForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["gemma2"],
    "Gemma3ForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["gemma3"],
    "Gemma3TextModel": NATIVE_ARCH_BY_MODEL_TYPE["gemma3_text"],
    "Phi3ForCausalLM": NATIVE_ARCH_BY_MODEL_TYPE["phi3"],
}

# Exact HF -> GGUF role table for standard Qwen3 (fast path)
QWEN3_ROLES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
}

_EXPERT_RE = re.compile(
    r"^(?:language_model\.)?model\.layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$"
)
_EXPERT_PROJ_MAP = {
    "gate_proj": "ffn_gate_exps",
    "w1": "ffn_gate_exps",
    "up_proj": "ffn_up_exps",
    "w3": "ffn_up_exps",
    "down_proj": "ffn_down_exps",
    "w2": "ffn_down_exps",
}


def resolve_hf_source(path: Path) -> Path:
    """If path is a .safetensors shard inside an HF folder, resolve to its parent folder."""
    if path.suffix.lower() == ".safetensors" and path.is_file():
        idx = path.parent / "model.safetensors.index.json"
        if idx.exists():
            valid = set(load_json(idx)["weight_map"].values())
        else:
            valid = {"model.safetensors"}
        require(
            path.name in valid or (path.parent / "config.json").is_file(),
            "Choose model.safetensors, a listed shard or its model directory",
        )
        return path.parent
    return path


def _unwrap_text_config(c: dict[str, Any]) -> dict[str, Any]:
    """Unwrap nested text_config (e.g. Gemma3ForConditionalGeneration) while keeping top-level hints."""
    if isinstance(c.get("text_config"), dict):
        merged = dict(c)
        merged.update(c["text_config"])
        return merged
    return c


def _detect_arch_spec(c: dict[str, Any]) -> ArchSpec | None:
    mt = str(c.get("model_type") or "").lower()
    if mt in NATIVE_ARCH_BY_MODEL_TYPE:
        return NATIVE_ARCH_BY_MODEL_TYPE[mt]
    for arch_cls in c.get("architectures") or []:
        if arch_cls in NATIVE_ARCH_BY_CLASS:
            return NATIVE_ARCH_BY_CLASS[arch_cls]
    return None


def _list_safetensor_shards(folder: Path) -> tuple[list[str], dict[str, str] | None]:
    idx = folder / "model.safetensors.index.json"
    if idx.exists():
        mapping = load_json(idx)["weight_map"]
        return sorted(set(mapping.values())), mapping
    if (folder / "model.safetensors").is_file():
        return ["model.safetensors"], None
    st_files = sorted(p.name for p in folder.glob("*.safetensors"))
    require(bool(st_files), f"No .safetensors files found in {folder.name}")
    return st_files, None


def _scan_safetensors_raw(
    folder: Path,
) -> tuple[list[tuple[str, tuple[int, ...], str, Path, int, int]], dict[str, str]]:
    """Read headers of all safetensors shards and validate contiguity/bounds.

    Returns (raw_entries, found_map) where each entry is:
        (hf_key, ggml_dims_reversed, dtype, shard_path, abs_offset, byte_len)
    """
    shards, mapping = _list_safetensor_shards(folder)
    found: dict[str, str] = {}
    entries: list[tuple[str, tuple[int, ...], str, Path, int, int]] = []
    for name in shards:
        require(
            re.fullmatch(r"[^/\\:]+\.safetensors", name),
            f"Invalid shard name: {name}",
        )
        path = folder / name
        require(path.is_file(), f"Missing safetensors shard: {name}")
        with path.open("rb") as f:
            header_len = read_num(f, "Q")
            config = json.loads(exact(f, header_len), object_pairs_hook=unique)
            start = f.tell()
        config.pop("__metadata__", None)
        spans: list[tuple[int, int]] = []
        for key, data in config.items():
            require(key not in found, f"Duplicate shard key: {key}")
            found[key] = name
            begin, end = data["data_offsets"]
            require(
                type(begin) is int and type(end) is int and 0 <= begin < end,
                f"Bad safetensors offsets for {key}",
            )
            spans.append((begin, end))
            dims = tuple(reversed(data["shape"]))
            dtype = data["dtype"]
            entries.append((key, dims, dtype, path, start + begin, end - begin))
        pos = 0
        for begin, end in sorted(spans):
            require(pos == begin, f"Noncontiguous safetensors in {name}")
            pos = end
        require(pos + start == path.stat().st_size, f"Incorrect shard length: {name}")
    require(mapping is None or mapping == found, "Index does not match model shards")
    return entries, found


def _map_hf_key_to_gguf(
    key: str,
    spec: ArchSpec,
    tmap,
    n_heads: int,
    n_kv_heads: int,
) -> tuple[str | None, int, float]:
    """Translate an HF safetensors key into (gguf_name, row_perm_heads, add_scalar).

    Returns (None, 0, 0.0) if the tensor should be skipped (e.g. rotary inv_freq, vision weights).
    """
    # Strip language_model. prefix for multimodal wrappers (e.g. Gemma3 conditional)
    clean_key = key
    if clean_key.startswith("language_model."):
        clean_key = clean_key[len("language_model.") :]
    elif clean_key.startswith(("vision_tower.", "multi_modal_projector.", "visual.")):
        return None, 0, 0.0

    if clean_key.endswith(".rotary_emb.inv_freq") or clean_key.endswith(".rotary_emb.cos_cached") or clean_key.endswith(".rotary_emb.sin_cached"):
        return None, 0, 0.0

    if spec.skip_lm_head and clean_key == "lm_head.weight":
        return None, 0, 0.0

    # Split suffix (.weight / .bias)
    if clean_key.endswith(".weight"):
        base, suffix = clean_key[: -len(".weight")], ".weight"
    elif clean_key.endswith(".bias"):
        base, suffix = clean_key[: -len(".bias")], ".bias"
    else:
        base, suffix = clean_key, ""

    gguf_base = tmap.get_name(base)
    if gguf_base is None:
        # Fallback for Qwen3 standard keys if needed
        if clean_key == "model.embed_tokens.weight":
            gguf_base = "token_embd"
        elif clean_key == "model.norm.weight":
            gguf_base = "output_norm"
        elif clean_key == "lm_head.weight":
            gguf_base = "output"
        else:
            m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", base)
            if m and m.group(2) in QWEN3_ROLES:
                gguf_base = f"blk.{m.group(1)}.{QWEN3_ROLES[m.group(2)]}"

    if gguf_base is None:
        return None, 0, 0.0

    gguf_name = gguf_base + suffix
    row_perm_heads = 0
    if spec.permute_qk and suffix == ".weight":
        if gguf_base.endswith(".attn_q"):
            row_perm_heads = n_heads
        elif gguf_base.endswith(".attn_k"):
            row_perm_heads = n_kv_heads

    add_scalar = 0.0
    if spec.norm_add_one and suffix == ".weight" and "norm" in gguf_base:
        add_scalar = 1.0

    return gguf_name, row_perm_heads, add_scalar


def _build_hf_tensors(
    folder: Path,
    c: dict[str, Any],
    spec: ArchSpec,
    strict_qwen3: bool = False,
) -> tuple[list[Tensor], list[str]]:
    """Load safetensors metadata and map all tensors to GGUF Tensor descriptors."""
    raw_entries, _found = _scan_safetensors_raw(folder)
    n_layers = int(c["num_hidden_layers"])
    n_heads = int(c["num_attention_heads"])
    n_kv_heads = int(c.get("num_key_value_heads", n_heads))

    tmap = get_tensor_name_map(spec.model_arch, n_layers)

    ts: list[Tensor] = []
    # Collect per-expert weights for stacking into 3D MoE tensors:
    # (layer_idx, gguf_role) -> {expert_idx: (dims, dtype, path, offset, byte_len)}
    expert_buckets: dict[tuple[int, str], dict[int, tuple[tuple[int, ...], str, Path, int, int]]] = {}
    unmapped: list[str] = []

    for key, dims, dtype, path, abs_off, byte_len in raw_entries:
        if strict_qwen3:
            require(
                dtype in RAW_TYPES and len(dims) in (1, 2),
                f"Bad safetensors type or rank: {key}",
            )
        m_exp = _EXPERT_RE.match(key)
        if m_exp:
            layer_i = int(m_exp.group(1))
            exp_i = int(m_exp.group(2))
            proj_role = _EXPERT_PROJ_MAP[m_exp.group(3)]
            require(dtype in RAW_TYPES, f"Unsupported expert dtype {dtype} for {key}")
            expert_buckets.setdefault((layer_i, proj_role), {})[exp_i] = (
                dims,
                dtype,
                path,
                abs_off,
                byte_len,
            )
            continue

        gguf_name, perm_heads, add_scalar = _map_hf_key_to_gguf(
            key, spec, tmap, n_heads, n_kv_heads
        )
        if gguf_name is None:
            if strict_qwen3:
                raise ValueError(f"Not a standard dense Qwen3 tensor: {key}")
            unmapped.append(key)
            continue

        require(
            dtype in RAW_TYPES and 1 <= len(dims) <= 4,
            f"Unsupported safetensors dtype/rank for {key}: {dtype} {dims}",
        )
        t = Tensor(
            name=gguf_name,
            dims=dims,
            dtype=dtype,
            path=path,
            offset=abs_off,
            row_perm_heads=perm_heads,
            add_scalar=add_scalar,
        )
        require(byte_len == t.size(), f"Bad safetensors size: {key}")
        ts.append(t)

    # Assemble stacked 3D MoE expert tensors
    for (layer_i, proj_role), exp_map in sorted(expert_buckets.items()):
        n_exp = len(exp_map)
        expected_indices = list(range(n_exp))
        require(
            sorted(exp_map.keys()) == expected_indices,
            f"Incomplete MoE experts for blk.{layer_i}.{proj_role}",
        )
        first_dims, first_dtype, first_path, first_off, first_blen = exp_map[0]
        slices: list[tuple[Path, int, int]] = []
        for e in expected_indices:
            edims, edtype, epath, eoff, eblen = exp_map[e]
            require(
                edims == first_dims and edtype == first_dtype and eblen == first_blen,
                f"Mismatched expert shape/dtype in blk.{layer_i}.{proj_role} expert {e}",
            )
            slices.append((epath, eoff, eblen))
        stacked_dims = (*first_dims, n_exp)
        t = Tensor(
            name=f"blk.{layer_i}.{proj_role}.weight",
            dims=stacked_dims,
            dtype=first_dtype,
            path=first_path,
            offset=first_off,
            slices=tuple(slices),
        )
        ts.append(t)

    validate_ranges(ts)
    return ts, unmapped


# ---------------------------------------------------------------------------
# Pure-Python SentencePiece protobuf parser (zero external dependencies)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_sp_piece(buf: bytes) -> tuple[str, float, int]:
    piece = ""
    score = 0.0
    ptype = 1  # NORMAL
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num, wire = tag >> 3, tag & 7
        if wire == 2:
            ln, pos = _read_varint(buf, pos)
            chunk = buf[pos : pos + ln]
            pos += ln
            if field_num == 1:
                piece = chunk.decode("utf-8", errors="replace")
        elif wire == 5:
            val_f = struct.unpack_from("<f", buf, pos)[0]
            pos += 4
            if field_num == 2:
                score = val_f
        elif wire == 0:
            val_i, pos = _read_varint(buf, pos)
            if field_num == 3:
                ptype = val_i
        elif wire == 1:
            pos += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire} in tokenizer.model")
    return piece, score, ptype


def _parse_sentencepiece_model(path: Path) -> tuple[list[str], list[float], list[int]]:
    """Parse SentencePiece ModelProto (tokenizer.model) into (tokens, scores, token_types)."""
    data = path.read_bytes()
    tokens: list[str] = []
    scores: list[float] = []
    types: list[int] = []
    # SP enum -> GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
    sp_to_gguf = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}

    pos = 0
    end = len(data)
    while pos < end:
        tag, pos = _read_varint(data, pos)
        field_num, wire = tag >> 3, tag & 7
        if wire == 2:
            ln, pos = _read_varint(data, pos)
            chunk = data[pos : pos + ln]
            pos += ln
            if field_num == 1:  # repeated SentencePiece pieces = 1;
                piece, score, ptype = _parse_sp_piece(chunk)
                tokens.append(piece)
                scores.append(score)
                types.append(sp_to_gguf.get(ptype, 1))
        elif wire == 0:
            _, pos = _read_varint(data, pos)
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        else:
            raise ValueError(f"Unsupported wire type {wire} in tokenizer.model")

    require(len(tokens) > 0, "Empty SentencePiece tokenizer.model")
    return tokens, scores, types


# ---------------------------------------------------------------------------
# HF Metadata & Tokenizer Builders
# ---------------------------------------------------------------------------

def _add_special_tokens_and_chat(
    meta: dict[str, bytes],
    folder: Path,
    c: dict[str, Any],
    tc: dict[str, Any],
    vocab: list[str],
    kinds: list[int],
    is_exact_qwen3: bool = False,
) -> None:
    def add(key: str, t: int, x: Any) -> None:
        meta[key] = gguf_field(t, x)

    n = len(vocab)
    token_keys = (
        [("eos", "eos"), ("pad", "padding"), ("bos", "bos")]
        if is_exact_qwen3
        else [("bos", "bos"), ("eos", "eos"), ("unk", "unknown"), ("pad", "padding")]
    )
    vocab_index = {s: i for i, s in enumerate(vocab)}

    for k, alias in token_keys:
        token = tc.get(k + "_token")
        if isinstance(token, dict):
            token = token.get("content")
        idx = None
        if isinstance(token, str) and token in vocab_index:
            idx = vocab_index[token]
        else:
            raw_id = c.get(k + "_token_id")
            if isinstance(raw_id, list) and raw_id:
                raw_id = raw_id[0]
            if isinstance(raw_id, int):
                idx = raw_id
        if idx is not None and 0 <= idx < n:
            if is_exact_qwen3:
                require(kinds[idx] != 5, "Bad " + k + " token")
            add("tokenizer.ggml." + alias + "_token_id", 4, idx)

    for k in ("bos", "eos"):
        if is_exact_qwen3:
            add("tokenizer.ggml.add_" + k + "_token", 7, bool(tc.get("add_" + k + "_token", False)))
        elif ("add_" + k + "_token") in tc:
            add("tokenizer.ggml.add_" + k + "_token", 7, bool(tc["add_" + k + "_token"]))

    template = folder / "chat_template.jinja"
    chat = (
        template.read_bytes().decode("utf-8")
        if template.is_file()
        else tc.get("chat_template")
    )
    if chat:
        if isinstance(chat, str):
            add("tokenizer.chat_template", 8, chat)
        elif is_exact_qwen3:
            raise ValueError("Unsupported multi-template tokenizer")


def _build_qwen3_exact_metadata(folder: Path, c: dict[str, Any]) -> dict[str, bytes]:
    """Exact byte-compatible metadata builder for Qwen3ForCausalLM (matches original dense.py)."""
    meta: dict[str, bytes] = {}

    def add(key: str, t: int, x: Any) -> None:
        meta[key] = gguf_field(t, x)

    add("general.architecture", 8, "qwen3")
    add("general.type", 8, "model")
    gen_path = folder / "generation_config.json"
    gen = load_json(gen_path) if gen_path.is_file() else {}
    for key, alias, t in [
        ("top_k", "top_k", 5),
        ("top_p", "top_p", 6),
        ("temperature", "temp", 6),
    ]:
        if gen.get(key) is not None:
            add("general.sampling." + alias, t, gen[key])
    m = re.fullmatch(
        r"Qwen3-(\d+(?:\.\d+)?B)(?:-(Instruct|Thinking))?(?:-(\d{4}))?", folder.name
    )
    add("general.name", 8, folder.name.replace("-", " ") if m else folder.name)
    if m:
        if m[3]:
            add("general.version", 8, m[3])
        if m[2]:
            add("general.finetune", 8, m[2])
        add("general.basename", 8, "Qwen3")
        add("general.size_label", 8, m[1])
    for key, hf in [
        ("block_count", "num_hidden_layers"),
        ("context_length", "max_position_embeddings"),
        ("embedding_length", "hidden_size"),
        ("feed_forward_length", "intermediate_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
    ]:
        add("qwen3." + key, 4, c[hf])
    add("qwen3.rope.freq_base", 6, c["rope_theta"])
    add("qwen3.attention.layer_norm_rms_epsilon", 6, c["rms_norm_eps"])
    for k in ("key", "value"):
        add("qwen3.attention." + k + "_length", 4, c["head_dim"])

    tok = load_json(folder / "tokenizer.json")
    tc = load_json(folder / "tokenizer_config.json")

    def fingerprint(key: str) -> str:
        return hashlib.sha256(json.dumps(tok[key], sort_keys=True).encode()).hexdigest()

    require(
        tok["model"]["type"] == "BPE"
        and fingerprint("pre_tokenizer")
        == "0b28ecf38f6989dc0b701e582a12941db3d350fa5e5c6dc08691b13ca7599f4e"
        and tok["normalizer"] == {"type": "NFC"},
        "Unsupported tokenizer. Use original llama.cpp HF export and pass an unquantized GGUF.",
    )
    n = c["vocab_size"]
    require(type(n) is int and 0 < n <= 2_000_000, "Invalid vocab size")
    vocab = [f"[PAD{i}]" for i in range(n)]
    kinds = [5] * n
    for s, i in tok["model"]["vocab"].items():
        require(0 <= i < n and kinds[i] == 5, "Bad vocabulary IDs")
        vocab[i], kinds[i] = s, 1
    for item in tok["added_tokens"]:
        i, s = item["id"], item["content"]
        require(0 <= i < n and (kinds[i] == 5 or vocab[i] == s), "Bad extra token ID")
        vocab[i], kinds[i] = (
            s,
            3 if item["special"] or (s.startswith("<|") and s.endswith("|>")) else 4,
        )
    merges = [" ".join(x) if isinstance(x, list) else x for x in tok["model"]["merges"]]
    add("tokenizer.ggml.model", 8, "gpt2")
    add("tokenizer.ggml.pre", 8, "qwen2")
    add("tokenizer.ggml.tokens", 9, (8, vocab))
    add("tokenizer.ggml.token_type", 9, (5, kinds))
    add("tokenizer.ggml.merges", 9, (8, merges))
    _add_special_tokens_and_chat(meta, folder, c, tc, vocab, kinds, is_exact_qwen3=True)
    add("tokenizer.ggml.normalizer.nfc", 7, True)
    add("tokenizer.ggml.clean_spaces", 7, tc.get("clean_up_tokenization_spaces", False))
    return meta


def _build_universal_hf_metadata(
    folder: Path,
    c: dict[str, Any],
    spec: ArchSpec,
) -> tuple[dict[str, bytes], list[str]]:
    """Build GGUF metadata for any supported native HF architecture."""
    # Exact byte-identical path for standard Qwen3
    if (
        spec.gguf_arch == "qwen3"
        and c.get("model_type") == "qwen3"
        and (folder / "tokenizer.json").is_file()
        and (folder / "tokenizer_config.json").is_file()
    ):
        try:
            return _build_qwen3_exact_metadata(folder, c), []
        except ValueError:
            pass  # Fall through to flexible builder if tokenizer variant differs

    meta: dict[str, bytes] = {}
    warnings: list[str] = []

    def add(key: str, t: int, x: Any) -> None:
        meta[key] = gguf_field(t, x)

    arch = spec.gguf_arch
    add("general.architecture", 8, arch)
    add("general.type", 8, "model")
    add("general.name", 8, folder.name)

    gen_path = folder / "generation_config.json"
    if gen_path.is_file():
        gen = load_json(gen_path)
        for key, alias, t in [
            ("top_k", "top_k", 5),
            ("top_p", "top_p", 6),
            ("temperature", "temp", 6),
        ]:
            if gen.get(key) is not None and isinstance(gen[key], (int, float)):
                add("general.sampling." + alias, t, gen[key])

    n_layers = int(c["num_hidden_layers"])
    hidden = int(c["hidden_size"])
    n_heads = int(c["num_attention_heads"])
    n_kv_heads = int(c.get("num_key_value_heads", n_heads))
    head_dim = int(c.get("head_dim") or (hidden // n_heads))
    ctx_len = int(c.get("max_position_embeddings", 4096))

    add(f"{arch}.block_count", 4, n_layers)
    add(f"{arch}.context_length", 4, ctx_len)
    add(f"{arch}.embedding_length", 4, hidden)
    if "intermediate_size" in c and c["intermediate_size"] is not None:
        add(f"{arch}.feed_forward_length", 4, int(c["intermediate_size"]))
    add(f"{arch}.attention.head_count", 4, n_heads)
    add(f"{arch}.attention.head_count_kv", 4, n_kv_heads)
    add(f"{arch}.attention.key_length", 4, head_dim)
    add(f"{arch}.attention.value_length", 4, head_dim)

    # RoPE settings
    rope_theta = c.get("rope_theta")
    if rope_theta is None and isinstance(c.get("rope_parameters"), dict):
        rp = c["rope_parameters"]
        rope_theta = rp.get("rope_theta") or (
            rp.get("full_attention", {}).get("rope_theta")
            if isinstance(rp.get("full_attention"), dict)
            else None
        )
    if rope_theta is not None:
        add(f"{arch}.rope.freq_base", 6, float(rope_theta))
    if arch == "llama":
        add("llama.rope.dimension_count", 4, head_dim)
    if c.get("rope_scaling"):
        warnings.append("non_standard_rope_scaling")

    rms_eps = c.get("rms_norm_eps", 1e-6)
    add(f"{arch}.attention.layer_norm_rms_epsilon", 6, float(rms_eps))

    # Architecture-specific extras
    if arch == "gemma2":
        if c.get("attn_logit_softcapping") is not None:
            add("gemma2.attn_logit_softcapping", 6, float(c["attn_logit_softcapping"]))
        if c.get("final_logit_softcapping") is not None:
            add("gemma2.final_logit_softcapping", 6, float(c["final_logit_softcapping"]))
        if c.get("sliding_window") is not None:
            add("gemma2.attention.sliding_window", 4, int(c["sliding_window"]))
    elif arch == "gemma3":
        if c.get("final_logit_softcapping") is not None:
            add("gemma3.final_logit_softcapping", 6, float(c["final_logit_softcapping"]))
        if c.get("sliding_window") is not None:
            add("gemma3.attention.sliding_window", 4, int(c["sliding_window"]))
    elif arch in ("qwen2moe", "qwen3moe"):
        n_exp = c.get("num_experts")
        n_used = c.get("num_experts_per_tok")
        if n_exp:
            add(f"{arch}.expert_count", 4, int(n_exp))
        if n_used:
            add(f"{arch}.expert_used_count", 4, int(n_used))
        if c.get("moe_intermediate_size"):
            add(f"{arch}.expert_feed_forward_length", 4, int(c["moe_intermediate_size"]))
        if c.get("shared_expert_intermediate_size"):
            add(
                f"{arch}.expert_shared_feed_forward_length",
                4,
                int(c["shared_expert_intermediate_size"]),
            )
    elif arch == "phi3" and c.get("sliding_window") is not None:
        add("phi3.attention.sliding_window", 4, int(c["sliding_window"]))

    # Tokenizer
    tc_path = folder / "tokenizer_config.json"
    tc = load_json(tc_path) if tc_path.is_file() else {}
    sp_path = folder / "tokenizer.model"
    tok_json_path = folder / "tokenizer.json"

    if sp_path.is_file() and arch in ("llama", "gemma2", "gemma3", "phi3"):
        tokens, scores, kinds = _parse_sentencepiece_model(sp_path)
        vocab_target = int(c.get("vocab_size") or len(tokens))
        while len(tokens) < vocab_target:
            tokens.append(f"[PAD{len(tokens)}]")
            scores.append(-10000.0)
            kinds.append(5)
        added_path = folder / "added_tokens.json"
        if added_path.is_file():
            added_map = load_json(added_path)
            if isinstance(added_map, dict):
                for tok_str, tok_id in added_map.items():
                    if isinstance(tok_id, int) and 0 <= tok_id < len(tokens):
                        tokens[tok_id] = tok_str
                        scores[tok_id] = -1000.0
                        kinds[tok_id] = 4
        add("tokenizer.ggml.model", 8, "llama")
        add("tokenizer.ggml.tokens", 9, (8, tokens))
        add("tokenizer.ggml.scores", 9, (6, scores))
        add("tokenizer.ggml.token_type", 9, (5, kinds))
        if arch in ("gemma2", "gemma3"):
            add("tokenizer.ggml.add_space_prefix", 7, False)
        _add_special_tokens_and_chat(meta, folder, c, tc, tokens, kinds)
    elif tok_json_path.is_file():
        tok = load_json(tok_json_path)
        mtype = (tok.get("model") or {}).get("type", "")
        vocab_size = int(c.get("vocab_size") or len((tok.get("model") or {}).get("vocab") or {}))
        require(0 < vocab_size <= 2_000_000, "Invalid vocab size")

        if mtype == "BPE":
            vocab = [f"[PAD{i}]" for i in range(vocab_size)]
            kinds = [5] * vocab_size
            for s, i in tok["model"]["vocab"].items():
                if 0 <= i < vocab_size:
                    vocab[i], kinds[i] = s, 1
            for item in tok.get("added_tokens") or []:
                i, s = item["id"], item["content"]
                if 0 <= i < vocab_size:
                    vocab[i], kinds[i] = (
                        s,
                        3 if item.get("special") or (s.startswith("<|") and s.endswith("|>")) else 4,
                    )
            merges = [
                " ".join(x) if isinstance(x, list) else x
                for x in (tok["model"].get("merges") or [])
            ]
            fp = hashlib.sha256(
                json.dumps(tok.get("pre_tokenizer"), sort_keys=True).encode()
            ).hexdigest()
            pre_name = BPE_PRE_FINGERPRINTS.get(fp, ARCH_DEFAULT_PRE.get(arch, "default"))
            if fp not in BPE_PRE_FINGERPRINTS and arch in ("qwen2", "qwen3"):
                warnings.append("unverified_bpe_pretokenizer")
            add("tokenizer.ggml.model", 8, "gpt2")
            add("tokenizer.ggml.pre", 8, pre_name)
            add("tokenizer.ggml.tokens", 9, (8, vocab))
            add("tokenizer.ggml.token_type", 9, (5, kinds))
            add("tokenizer.ggml.merges", 9, (8, merges))
            _add_special_tokens_and_chat(meta, folder, c, tc, vocab, kinds)
            if tok.get("normalizer") == {"type": "NFC"}:
                add("tokenizer.ggml.normalizer.nfc", 7, True)
            if "clean_up_tokenization_spaces" in tc:
                add(
                    "tokenizer.ggml.clean_spaces",
                    7,
                    bool(tc["clean_up_tokenization_spaces"]),
                )
        elif mtype == "Unigram":
            raw_vocab = tok["model"]["vocab"]
            vocab = [pair[0] for pair in raw_vocab]
            scores = [float(pair[1]) for pair in raw_vocab]
            kinds = [1] * len(vocab)
            for item in tok.get("added_tokens") or []:
                i, s = item["id"], item["content"]
                while len(vocab) <= i:
                    vocab.append(f"[PAD{len(vocab)}]")
                    scores.append(0.0)
                    kinds.append(5)
                vocab[i] = s
                kinds[i] = 3 if item.get("special") else 4
            add("tokenizer.ggml.model", 8, "llama")
            add("tokenizer.ggml.tokens", 9, (8, vocab))
            add("tokenizer.ggml.scores", 9, (6, scores))
            add("tokenizer.ggml.token_type", 9, (5, kinds))
            _add_special_tokens_and_chat(meta, folder, c, tc, vocab, kinds)
        else:
            warnings.append(f"unsupported_tokenizer_type:{mtype}")
    else:
        warnings.append("missing_tokenizer")

    return meta, warnings


def read_hf(
    folder: Path, strict_qwen3: bool = False
) -> tuple[dict[str, bytes], list[Tensor], list[str]]:
    """Read an HF model folder natively and return (gguf_meta, tensors, warnings)."""
    c_raw = load_json(folder / "config.json")
    c = _unwrap_text_config(c_raw)
    if strict_qwen3:
        require(
            c.get("model_type") == "qwen3"
            and c.get("architectures") == ["Qwen3ForCausalLM"]
            and not any(
                c.get(k)
                for k in (
                    "quantization_config",
                    "rope_scaling",
                    "rope_parameters",
                    "use_sliding_window",
                    "attention_bias",
                    "num_experts",
                    "mlp_bias",
                )
            )
            and c.get("hidden_act") == "silu",
            "Need unquantized, standard dense Qwen3ForCausalLM. Use GGUF for other tokenizer or RoPE settings.",
        )

    require(
        not c_raw.get("quantization_config") and not c.get("quantization_config"),
        "Pre-quantized Hugging Face models (AWQ/GPTQ/FP8/BitsAndBytes) are not supported; use BF16/F16/F32 weights.",
    )
    spec = _detect_arch_spec(c_raw) or _detect_arch_spec(c)
    require(
        spec is not None,
        f"Architecture '{c_raw.get('model_type') or c_raw.get('architectures')}' is not natively supported for direct HF import. "
        "Convert to BF16/F16 GGUF via llama.cpp bridge or convert_hf_to_gguf.py first.",
    )

    ts, unmapped = _build_hf_tensors(folder, c, spec, strict_qwen3=strict_qwen3)
    if strict_qwen3:
        require(
            any(t.name == "output.weight" for t in ts) != bool(c.get("tie_word_embeddings")),
            "Mismatched tied embeddings",
        )

    meta, warnings = _build_universal_hf_metadata(folder, c, spec)
    if unmapped:
        warnings.append(f"skipped_unmapped_tensors:{len(unmapped)}")
    return meta, ts, warnings


def inspect_hf_soft(folder: Path) -> tuple[ModelInfo, dict[str, bytes] | None, list[Tensor] | None]:
    """Inspect an HF folder without crashing on unsupported architectures.

    If natively supported, returns (ModelInfo, meta, tensors).
    If unsupported (e.g. Qwen4, DeepSeek, pre-quantized), returns (ModelInfo with needs_bridge=True, None, None).
    """
    cfg_path = folder / "config.json"
    require(cfg_path.is_file(), f"Missing config.json in {folder.name}")
    c_raw = load_json(cfg_path)
    c = _unwrap_text_config(c_raw)
    spec = _detect_arch_spec(c_raw) or _detect_arch_spec(c)
    is_prequant = bool(c_raw.get("quantization_config") or c.get("quantization_config"))

    if spec is not None and not is_prequant:
        try:
            meta, ts, extra_w = read_hf(folder)
            info = model_info_from_gguf_meta(
                folder, "hf_folder", meta, ts, alignment=32, extra_warnings=extra_w
            )
            return info, meta, ts
        except Exception as exc:
            # Fall back to soft inspection with bridge suggestion
            bridge_reason = str(exc)
    elif is_prequant:
        bridge_reason = "Pre-quantized HF checkpoint (quantization_config present)"
    else:
        arch_label = str(c_raw.get("model_type") or (c_raw.get("architectures") or ["unknown"])[0])
        bridge_reason = f"HF architecture '{arch_label}' requires llama.cpp convert_hf_to_gguf.py bridge"

    # Build lightweight ModelInfo from config.json + safetensors headers
    raw_entries, _ = _scan_safetensors_raw(folder)
    dtypes = dict(Counter(e[2] for e in raw_entries))
    src_bytes = sum(e[5] for e in raw_entries)
    arch_name = str(c.get("model_type") or c_raw.get("model_type") or "unknown")
    tok_model = (
        "sentencepiece"
        if (folder / "tokenizer.model").is_file()
        else (
            "bpe"
            if (folder / "tokenizer.json").is_file()
            else (
                "bpe (tokenizer-compat)"
                if (folder / "tokenizer-compat" / "tokenizer.json").is_file()
                else ("tiktoken" if (folder / "tiktoken.model").is_file() else "")
            )
        )
    )
    has_chat = (
        (folder / "chat_template.jinja").is_file()
        or (folder / "tokenizer-compat" / "chat_template.jinja").is_file()
    )
    info = ModelInfo(
        source_path=folder,
        source_kind="hf_folder",
        name=folder.name,
        architecture=arch_name,
        block_count=int(c.get("num_hidden_layers") or 0),
        embedding_length=int(c["hidden_size"]) if c.get("hidden_size") else None,
        feed_forward_length=int(c["intermediate_size"]) if c.get("intermediate_size") else None,
        head_count=int(c["num_attention_heads"]) if c.get("num_attention_heads") else None,
        head_count_kv=int(c["num_key_value_heads"]) if c.get("num_key_value_heads") else None,
        context_length=int(c["max_position_embeddings"]) if c.get("max_position_embeddings") else None,
        vocab_size=int(c["vocab_size"]) if c.get("vocab_size") else None,
        expert_count=int(c["num_experts"]) if c.get("num_experts") else None,
        expert_used_count=int(c["num_experts_per_tok"]) if c.get("num_experts_per_tok") else None,
        tokenizer_model=tok_model,
        has_chat_template=has_chat,
        tensor_count=len(raw_entries),
        source_dtypes=dtypes,
        source_bytes=src_bytes,
        groups_present=[],
        warnings=["needs_llama_bridge"],
        needs_bridge=True,
        bridge_reason=bridge_reason,
    )
    return info, None, None


# ---------------------------------------------------------------------------
# Optional llama.cpp convert_hf_to_gguf.py bridge detection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LlamaBridgeInfo:
    available: bool
    python_path: Path | None = None
    script_path: Path | None = None
    gguf_py_dir: Path | None = None
    reason: str = ""


def detect_llama_bridge() -> LlamaBridgeInfo:
    """Detect if convert_hf_to_gguf.py + a Python environment with torch are available."""
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    roots: list[Path] = []
    for base in (here, here.parent, here.parent.parent, Path.cwd().resolve()):
        if base not in roots:
            roots.append(base)

    script = None
    for r in roots:
        cand = r / "vendor" / "llama.cpp" / "convert_hf_to_gguf.py"
        if cand.is_file():
            script = cand
            break
    if script is None:
        return LlamaBridgeInfo(False, reason="convert_hf_to_gguf.py not found")

    gguf_py = script.parent / "gguf-py"
    py_candidates: list[Path] = []
    for r in roots:
        for rel in (r / ".venv" / "Scripts" / "python.exe", r / ".venv" / "bin" / "python"):
            if rel.is_file() and rel not in py_candidates:
                py_candidates.append(rel)
    if not getattr(sys, "frozen", False):
        cur_py = Path(sys.executable)
        if cur_py.is_file() and cur_py not in py_candidates:
            py_candidates.append(cur_py)
    which_py = shutil.which("python") or shutil.which("python3")
    if which_py:
        wp = Path(which_py)
        if wp.is_file() and wp not in py_candidates:
            py_candidates.append(wp)

    for py in py_candidates:
        if getattr(sys, "frozen", False) and py.resolve() == Path(sys.executable).resolve():
            continue
        try:
            res = subprocess.run(
                [str(py), "-c", "import torch, safetensors"],
                capture_output=True,
                timeout=8,
                check=False,
            )
            if res.returncode == 0:
                return LlamaBridgeInfo(
                    True,
                    python_path=py,
                    script_path=script,
                    gguf_py_dir=gguf_py if gguf_py.is_dir() else None,
                )
        except Exception:
            continue
    return LlamaBridgeInfo(False, script_path=script, reason="No Python with torch + safetensors found")
