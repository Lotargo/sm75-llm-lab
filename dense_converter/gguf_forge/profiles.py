"""Quantization profile loader/saver (v1 and v2), layer-range parser, and rule resolver."""

from __future__ import annotations

import copy
import fnmatch
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .types import (
    AUTO_FILE_TYPE,
    RAW_TYPES,
    ROLE_GROUPS,
    TYPE_CATALOG,
    Tensor,
    load_json,
    require,
)

DEFAULT_FALLBACK_BY_TYPE: dict[str, list[str]] = {
    "Q6_K": ["Q8_0", "F16", "F32"],
    "Q5_K": ["Q5_0", "Q8_0", "F16", "F32"],
    "Q4_K": ["Q4_0", "IQ4_NL", "Q8_0", "F16", "F32"],
    "Q3_K": ["Q4_0", "Q8_0", "F16", "F32"],
    "Q2_K": ["Q4_0", "Q8_0", "F16", "F32"],
    "IQ4_XS": ["IQ4_NL", "Q4_0", "Q8_0", "F16", "F32"],
    "IQ3_S": ["Q4_0", "Q8_0", "F16", "F32"],
    "IQ3_XXS": ["Q4_0", "Q8_0", "F16", "F32"],
    "IQ2_S": ["Q4_0", "Q8_0", "F16", "F32"],
    "IQ2_XS": ["Q4_0", "Q8_0", "F16", "F32"],
    "IQ2_XXS": ["Q4_0", "Q8_0", "F16", "F32"],
    "Q8_0": ["F16", "F32"],
    "Q5_1": ["Q8_0", "F16", "F32"],
    "Q5_0": ["Q8_0", "F16", "F32"],
    "Q4_1": ["Q8_0", "F16", "F32"],
    "Q4_0": ["Q8_0", "F16", "F32"],
    "IQ4_NL": ["Q4_0", "Q8_0", "F16", "F32"],
    "MXFP4": ["Q4_0", "Q8_0", "F16", "F32"],
}
DEFAULT_FALLBACK_CHAIN = ["Q5_0", "Q8_0", "F16", "F32"]


def parse_layer_spec(spec: str | None, block_count: int) -> set[int] | None:
    """Parse a layer range specification into a set of matching 0-based layer indices.

    Returns None when spec is empty or '*' (matches any layer, including non-layer tensors
    when combined with a role match; for layer-only filtering, callers check layer is not None).

    Supported tokens (comma-separated):
        "0"          -> layer 0
        "0-3"        -> layers 0, 1, 2, 3 (inclusive)
        "first-2"    -> first 2 layers (0, 1)
        "last-2"     -> last 2 layers (block_count-2, block_count-1)
        "even"       -> 0, 2, 4, ...
        "odd"        -> 1, 3, 5, ...
        "every-N"    -> 0, N, 2N, ... (N >= 1)
        "every-N+K"  -> K, N+K, 2N+K, ...
    """
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if not s or s == "*" or s == "all":
        return None
    if block_count <= 0:
        return set()

    result: set[int] = set()
    for raw_tok in s.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok == "even":
            result.update(range(0, block_count, 2))
            continue
        if tok == "odd":
            result.update(range(1, block_count, 2))
            continue
        m_first = re.fullmatch(r"first-(\d+)", tok)
        if m_first:
            k = int(m_first.group(1))
            result.update(range(0, min(k, block_count)))
            continue
        m_last = re.fullmatch(r"last-(\d+)", tok)
        if m_last:
            k = int(m_last.group(1))
            result.update(range(max(0, block_count - k), block_count))
            continue
        m_every = re.fullmatch(r"every-(\d+)(?:\+(\d+))?", tok)
        if m_every:
            step = max(1, int(m_every.group(1)))
            offset = int(m_every.group(2) or 0)
            result.update(range(offset, block_count, step))
            continue
        m_range = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if m_range:
            lo, hi = int(m_range.group(1)), int(m_range.group(2))
            if lo > hi:
                lo, hi = hi, lo
            result.update(range(max(0, lo), min(block_count, hi + 1)))
            continue
        m_single = re.fullmatch(r"(-?\d+)", tok)
        if m_single:
            idx = int(m_single.group(1))
            if idx < 0:
                idx = block_count + idx
            if 0 <= idx < block_count:
                result.add(idx)
            continue
        raise ValueError(f"Invalid layer range token: {tok!r}")
    return result


def validate_layer_spec(spec: str) -> tuple[bool, str]:
    """Validate a layer spec syntax without needing a concrete model."""
    try:
        parse_layer_spec(spec, 32)
        return True, ""
    except ValueError as exc:
        return False, str(exc)


def _match_pattern(pattern: str, tensor: Tensor) -> bool:
    """Match a rule's pattern against tensor.role or tensor.name."""
    if not pattern or pattern == "*":
        return True
    if pattern.startswith("re:"):
        rx = pattern[3:]
        return bool(re.search(rx, tensor.role) or re.search(rx, tensor.name))
    for part in pattern.split("|"):
        p = part.strip()
        if not p:
            continue
        if any(ch in p for ch in "*?[]"):
            if fnmatch.fnmatch(tensor.role, p) or fnmatch.fnmatch(tensor.name, p):
                return True
        else:
            if tensor.role == p or tensor.name == p:
                return True
    return False


def _match_rank(rank_spec: str | None, tensor: Tensor) -> bool:
    if not rank_spec:
        return True
    rs = rank_spec.strip().lower()
    if rs in ("1d", "vector"):
        return tensor.rank == 1 or tensor.suffix == "bias"
    if rs == "2d":
        return tensor.rank == 2
    if rs == "3d":
        return tensor.rank == 3
    if rs == "matrix":
        return tensor.rank >= 2 and tensor.suffix != "bias"
    return True


def is_v1_profile(profile: dict[str, Any]) -> bool:
    return (
        isinstance(profile, dict)
        and int(profile.get("version", 1)) == 1
        and isinstance(profile.get("types"), dict)
    )


def validate_profile(profile: dict[str, Any]) -> None:
    require(isinstance(profile, dict), "Profile must be a JSON object")
    require(bool(profile.get("name")), "Profile must have a non-empty 'name'")

    if is_v1_profile(profile):
        for role, dt in profile["types"].items():
            require(
                dt in TYPE_CATALOG,
                f"Unknown GGML type {dt!r} for role {role!r}",
            )
        if "general_file_type" in profile:
            require(
                isinstance(profile["general_file_type"], int),
                "general_file_type must be an integer",
            )
        return

    # v2 profile
    defaults = profile.get("defaults")
    if defaults is not None:
        require(isinstance(defaults, dict), "Profile 'defaults' must be an object")
        for k, dt in defaults.items():
            require(
                dt == "keep" or dt in TYPE_CATALOG,
                f"Unknown GGML type {dt!r} in defaults.{k}",
            )
    groups = profile.get("groups")
    if groups is not None:
        require(isinstance(groups, dict), "Profile 'groups' must be an object")
        for g, dt in groups.items():
            require(
                dt == "keep" or dt in TYPE_CATALOG,
                f"Unknown GGML type {dt!r} in groups.{g}",
            )
    rules = profile.get("rules", [])
    require(isinstance(rules, list), "Profile 'rules' must be a list")
    for idx, rule in enumerate(rules):
        require(isinstance(rule, dict), f"Rule #{idx} must be an object")
        dt = rule.get("type")
        require(
            dt == "keep" or dt in TYPE_CATALOG,
            f"Rule #{idx}: unknown GGML type {dt!r}",
        )
        if rule.get("layers"):
            ok, err = validate_layer_spec(str(rule["layers"]))
            require(ok, f"Rule #{idx}: {err}")
    fb = profile.get("fallback")
    if fb is not None:
        require(isinstance(fb, list), "Profile 'fallback' must be a list")
        for dt in fb:
            require(dt in TYPE_CATALOG, f"Unknown fallback type {dt!r}")
    ft = profile.get("file_type", profile.get("general_file_type", "auto"))
    require(
        ft == "auto" or (isinstance(ft, int) and ft >= 0),
        f"Invalid file_type: {ft!r}",
    )


def load_profile(path: Path) -> dict[str, Any]:
    data = load_json(path)
    validate_profile(data)
    return data


def save_profile(path: Path, profile: dict[str, Any]) -> None:
    validate_profile(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def profile_to_v2(profile: dict[str, Any]) -> dict[str, Any]:
    """Convert any v1 or v2 profile into a normalized editable v2 dict."""
    if not is_v1_profile(profile):
        out = copy.deepcopy(profile)
        out.setdefault("version", 2)
        out.setdefault("defaults", {"matrix": "Q5_K", "vector": "F32"})
        out.setdefault("groups", {})
        out.setdefault("rules", [])
        out.setdefault("fallback", list(DEFAULT_FALLBACK_CHAIN))
        out.setdefault("file_type", out.get("general_file_type", "auto"))
        return out

    types = profile["types"]
    # Infer group defaults from v1 role map
    def _pick(keys: tuple[str, ...], default: str) -> str:
        for k in keys:
            if k in types:
                return types[k]
        return default

    groups = {
        "embeddings": _pick(("token_embd",), "Q6_K"),
        "output": _pick(("output", "token_embd"), "Q6_K"),
        "attention": _pick(("attn_q", "attn_k", "attn_v", "attn_output"), "Q5_K"),
        "ffn_gate_up": _pick(("ffn_gate", "ffn_up"), "Q5_K"),
        "ffn_down": _pick(("ffn_down",), "Q8_0"),
        "moe_experts": _pick(("ffn_gate_exps", "ffn_gate"), "Q5_K"),
        "moe_shared": _pick(("ffn_gate_shexp", "ffn_gate"), "Q5_K"),
        "moe_router": "F32",
        "norms": _pick(("attn_norm", "output_norm"), "F32"),
        "other": _pick(("attn_q",), "Q5_K"),
    }
    # Preserve per-role overrides that differ from their group
    rules: list[dict[str, Any]] = []
    role_to_group_hint = {
        "token_embd": "embeddings",
        "output": "output",
        "attn_q": "attention",
        "attn_k": "attention",
        "attn_v": "attention",
        "attn_output": "attention",
        "ffn_gate": "ffn_gate_up",
        "ffn_up": "ffn_gate_up",
        "ffn_down": "ffn_down",
        "output_norm": "norms",
        "attn_norm": "norms",
        "attn_q_norm": "norms",
        "attn_k_norm": "norms",
        "ffn_norm": "norms",
    }
    for role, dt in types.items():
        g = role_to_group_hint.get(role)
        if g and groups.get(g) != dt:
            rules.append({"match": role, "type": dt})

    return {
        "version": 2,
        "name": profile["name"],
        "description": profile.get("description", ""),
        "defaults": {"matrix": groups["attention"], "vector": groups["norms"]},
        "groups": groups,
        "rules": rules,
        "fallback": list(DEFAULT_FALLBACK_CHAIN),
        "file_type": profile.get("general_file_type", "auto"),
    }


def resolve_tensor_dtype(
    tensor: Tensor,
    profile: dict[str, Any],
    block_count: int,
    allow_fallback: bool = True,
) -> tuple[str, str, str, str]:
    """Resolve target GGML dtype for a tensor under a v1 or v2 profile.

    Returns:
        (dst_dtype, requested_dtype, fallback_reason, rule_source)
    """
    is_vec = tensor.rank == 1 or tensor.suffix == "bias"

    if is_v1_profile(profile):
        types = profile["types"]
        if tensor.role in types:
            requested = types[tensor.role]
            rule_source = f"types.{tensor.role}"
        elif is_vec or tensor.group in ("norms", "moe_router"):
            requested = "F32"
            rule_source = "default.vector"
        else:
            # Universal fallback when a v1 profile is applied to another architecture
            matrix_vals = [v for v in types.values() if v not in ("F32", "F16", "BF16")]
            fallback_mat = Counter(matrix_vals).most_common(1)[0][0] if matrix_vals else "Q5_K"
            if tensor.group == "embeddings" and "token_embd" in types:
                requested = types["token_embd"]
                rule_source = "v1.group.embeddings"
            elif tensor.group == "output" and "output" in types:
                requested = types["output"]
                rule_source = "v1.group.output"
            elif tensor.group == "ffn_down" and "ffn_down" in types:
                requested = types["ffn_down"]
                rule_source = "v1.group.ffn_down"
            else:
                requested = fallback_mat
                rule_source = "v1.default.matrix"
        fb_chain = list(DEFAULT_FALLBACK_BY_TYPE.get(requested, DEFAULT_FALLBACK_CHAIN))
    else:
        defaults = profile.get("defaults", {})
        groups = profile.get("groups", {})
        rules = profile.get("rules", [])

        if is_vec:
            requested = defaults.get("vector", "F32")
            rule_source = "defaults.vector"
        else:
            requested = defaults.get("matrix", "Q5_K")
            rule_source = "defaults.matrix"

        if tensor.group in groups:
            requested = groups[tensor.group]
            rule_source = f"groups.{tensor.group}"

        for idx, rule in enumerate(rules):
            if "rank" in rule and not _match_rank(rule.get("rank"), tensor):
                continue
            if "group" in rule and rule["group"] != tensor.group:
                continue
            if "match" in rule and not _match_pattern(str(rule["match"]), tensor):
                continue
            if rule.get("layers"):
                if tensor.layer is None:
                    continue
                allowed_layers = parse_layer_spec(str(rule["layers"]), block_count)
                if allowed_layers is not None and tensor.layer not in allowed_layers:
                    continue
            requested = str(rule["type"])
            rule_source = f"rule[{idx}]"

        prof_fb = profile.get("fallback")
        if prof_fb:
            fb_chain = list(prof_fb)
            for tail in ("Q8_0", "F16", "F32"):
                if tail not in fb_chain:
                    fb_chain.append(tail)
        else:
            fb_chain = list(DEFAULT_FALLBACK_BY_TYPE.get(requested, DEFAULT_FALLBACK_CHAIN))

    if requested == "keep":
        requested = tensor.dtype if tensor.dtype in RAW_TYPES else "F32"

    # Vectors (1D / bias) cannot safely be quantized to K/IQ/legacy block types
    if is_vec and requested not in RAW_TYPES:
        dst = "F32"
        reason = f"1D/bias tensor kept as F32 (requested {requested})"
        return dst, requested, reason, rule_source

    if tensor.can_use_dtype(requested):
        return requested, requested, "", rule_source

    if not allow_fallback:
        _, blk, _ = (
            TYPE_CATALOG[requested].code,
            TYPE_CATALOG[requested].block_size,
            TYPE_CATALOG[requested].block_bytes,
        )
        raise ValueError(
            f"{tensor.name}: width {tensor.width} is not divisible by {blk} for {requested}"
        )

    req_blk = TYPE_CATALOG[requested].block_size
    for cand in fb_chain:
        if cand in TYPE_CATALOG and tensor.can_use_dtype(cand):
            reason = (
                f"width {tensor.width} not divisible by {req_blk} for {requested}, "
                f"fell back to {cand}"
            )
            return cand, requested, reason, rule_source

    return (
        "F32",
        requested,
        f"width {tensor.width} incompatible with {requested}, fell back to F32",
        rule_source,
    )


def infer_file_type(profile: dict[str, Any], entries: list[tuple[Tensor, str, int]]) -> int:
    """Return GGUF general.file_type integer for the planned conversion."""
    explicit = profile.get("file_type", profile.get("general_file_type", "auto"))
    if isinstance(explicit, int):
        return explicit

    # Weight each target dtype by total output bytes across >=2D non-norm tensors
    byte_weights: Counter[str] = Counter()
    for t, dst, _ in entries:
        if t.rank >= 2 and t.group != "norms":
            byte_weights[dst] += t.size(dst)

    if not byte_weights:
        return 0  # ALL_F32

    dominant = byte_weights.most_common(1)[0][0]
    return AUTO_FILE_TYPE.get(dominant, 17)


def discover_profiles(search_dirs: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    """Find all valid profile JSON files across given directories (deduplicated)."""
    seen: set[Path] = set()
    found: list[tuple[Path, dict[str, Any]]] = []
    skip_names = {"verification.json", "converter_settings.json", "config.json"}
    for d in search_dirs:
        if not d or not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            if p.name in skip_names:
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            try:
                data = load_profile(rp)
                seen.add(rp)
                found.append((rp, data))
            except Exception:
                continue
    return found


def make_empty_custom_profile(
    name: str = "custom-profile",
    groups: dict[str, str] | None = None,
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base_groups = {
        "embeddings": "Q6_K",
        "output": "Q6_K",
        "attention": "Q5_K",
        "ffn_gate_up": "Q5_K",
        "ffn_down": "Q8_0",
        "moe_experts": "Q5_K",
        "moe_shared": "Q5_K",
        "moe_router": "F32",
        "norms": "F32",
        "other": "Q5_K",
    }
    if groups:
        base_groups.update(groups)
    return {
        "version": 2,
        "name": name,
        "description": "Custom mixed-precision GGUF profile created in Strata Forge.",
        "defaults": {
            "matrix": base_groups.get("attention", "Q5_K"),
            "vector": base_groups.get("norms", "F32"),
        },
        "groups": base_groups,
        "rules": list(rules or []),
        "fallback": list(DEFAULT_FALLBACK_CHAIN),
        "file_type": "auto",
    }
