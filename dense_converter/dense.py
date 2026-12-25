"""Backwards-compatible CLI shim for dense.py, delegating to the universal gguf_forge package.

Preserves original dense.py CLI flags, symbol exports, and strict Qwen3/v1 profile validation
so existing scripts and test_dense.py continue working unchanged, while also supporting
universal GGUF / HF models and v2 profiles via gguf_forge.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import re
import struct
import sys
from collections import Counter
from pathlib import Path

HERE = (
    Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gguf_forge.backend import Backend, default_lib  # noqa: E402
from gguf_forge.engine import convert, inspect_source, plan_conversion, verify_file  # noqa: E402
from gguf_forge.gguf_io import build_header, model_info_from_gguf_meta, read_gguf as _read_gguf_full  # noqa: E402
from gguf_forge.gguf_io import validate_ranges  # noqa: E402
from gguf_forge.hf_io import QWEN3_ROLES as ROLES  # noqa: E402
from gguf_forge.hf_io import read_hf as _read_hf_full, resolve_hf_source  # noqa: E402
from gguf_forge.profiles import is_v1_profile, load_profile  # noqa: E402
from gguf_forge.types import (  # noqa: E402
    FORMATS,
    LIMIT,
    RAW_TYPES as RAW,
    TYPES,
    Tensor,
    align,
    exact,
    gguf_field as field,
    gguf_value as value,
    load_json as load,
    pack,
    pack_string as string,
    read_num as num,
    read_string,
    require,
    sha256_file as sha,
)

PROFILE = HERE / "qwen3-dense-v1.json"


def read_gguf(path: Path):
    meta, ts, _alignment = _read_gguf_full(path)
    return meta, ts


def read_hf(folder: Path):
    meta, ts, _warnings = _read_hf_full(folder, strict_qwen3=True)
    return meta, ts


def safetensors(folder: Path):
    from gguf_forge.hf_io import _scan_safetensors_raw

    raw_entries, _ = _scan_safetensors_raw(folder)
    ts = []
    for key, dims, dtype, path, abs_off, byte_len in raw_entries:
        t = Tensor(role_name(key), dims, dtype, path, abs_off)
        require(t.dtype in RAW and len(t.dims) in (1, 2) and byte_len == t.size(), f"Bad safetensors type or size: {key}")
        ts.append(t)
    validate_ranges(ts)
    return ts


def role_name(key: str) -> str:
    direct = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    if key in direct:
        return direct[key]
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", key)
    require(m and m[2] in ROLES, f"Not a standard dense Qwen3 tensor: {key}")
    return f"blk.{m[1]}.{ROLES[m[2]]}.weight"


def expected(meta, profile):
    """Legacy Qwen3 layout validator kept for test_dense.py compatibility."""
    def get(key):
        return value(meta["qwen3." + key])

    require(
        value(meta["general.architecture"]) == profile["architecture"] == "qwen3",
        "Expected dense Qwen3",
    )
    require(
        "tokenizer.ggml.tokens" in meta and "tokenizer.ggml.merges" in meta,
        "Missing tokenizer",
    )
    require(
        not any("expert" in k or k.startswith(("prism.", "agention.")) for k in meta),
        "Unsupported MoE or transformed model",
    )
    n, d, h, kv, m = [
        get(k)
        for k in (
            "block_count",
            "embedding_length",
            "attention.head_count",
            "attention.head_count_kv",
            "feed_forward_length",
        )
    ]
    require(
        all(type(x) is int and x > 0 for x in (n, d, h, kv, m))
        and n <= 1000
        and h % kv == 0,
        "Invalid architecture",
    )
    k = (
        value(meta["qwen3.attention.key_length"])
        if "qwen3.attention.key_length" in meta
        else d // h
    )
    v = (
        value(meta["qwen3.attention.value_length"])
        if "qwen3.attention.value_length" in meta
        else k
    )
    vocab = struct.unpack_from("<Q", meta["tokenizer.ggml.tokens"], 8)[0]
    layout = {
        "token_embd.weight": (d, vocab),
        "output_norm.weight": (d,),
        "output.weight": (d, vocab),
    }
    for i in range(n):
        for role, shape in {
            "attn_q": (d, h * k),
            "attn_k": (d, kv * k),
            "attn_v": (d, kv * v),
            "attn_output": (h * v, d),
            "attn_norm": (d,),
            "attn_q_norm": (k,),
            "attn_k_norm": (k,),
            "ffn_gate": (d, m),
            "ffn_up": (d, m),
            "ffn_down": (m, d),
            "ffn_norm": (d,),
        }.items():
            layout[f"blk.{i}.{role}.weight"] = shape
    require(
        set(profile["types"]) == {key.split(".")[-2] for key in layout},
        "Incomplete or unknown profile role",
    )
    return layout


def plan(meta, ts, profile, verify=False):
    if is_v1_profile(profile) and profile.get("architecture") == "qwen3":
        # Strict validation when using legacy qwen3 v1 profile directly
        layout = expected(meta, profile)
        names = {t.name for t in ts}
        missing = set(layout) - names - {"output.weight"}
        extra = names - set(layout)
        require(
            not extra and not missing and len(names) == len(ts),
            f"Invalid tensor set. Extra: {sorted(extra)[:3]}, missing: {sorted(missing)[:3]}",
        )
        for t in ts:
            require(
                layout[t.name] == t.dims,
                f"Bad dimensions: {t.name} {t.dims} vs {layout[t.name]}",
            )
    info = model_info_from_gguf_meta(Path("input.gguf"), "gguf", meta, ts)
    p = plan_conversion(meta, ts, info, profile, allow_fallback=not is_v1_profile(profile), verify=verify)
    return [(e.tensor, e.dst_dtype, e.offset) for e in p.entries], p.data_bytes


def header(meta, rows, profile):
    ft = profile.get("general_file_type", profile.get("file_type", 16))
    return build_header(meta, rows, int(ft) if isinstance(ft, int) else 16, alignment=32)


def validate_file(path: Path, profile: dict):
    res = verify_file(path, profile=profile, mode="profile", print_text=False)
    require(res.ok, "; ".join(res.errors) or "Verification failed")
    meta, ts = read_gguf(path)
    rows, _ = plan(meta, ts, profile, True)
    return rows


def main(argv=None):
    cli = argparse.ArgumentParser(
        description="Strata Forge compatible CLI shim (dense.py). Supports universal GGUF/HF/Safetensors models and legacy qwen3-dense-v1."
    )
    cli.add_argument("source", type=Path, help="Local HF folder or GGUF file")
    cli.add_argument("output", nargs="?", type=Path, help="New .gguf file (default: next to source)")
    cli.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    cli.add_argument("--lib", type=Path, default=default_lib(), help="llama.cpp ggml-base DLL or .so")
    cli.add_argument("--profile", type=Path, default=PROFILE)
    cli.add_argument("--imatrix", type=Path, default=None, help="Optional llama.cpp imatrix file")
    cli.add_argument("--expect-sha256", help="Require this output SHA-256")
    cli.add_argument("--conflict", choices=("error", "overwrite", "rename"), default="error")
    cli.add_argument("--verify-mode", choices=("auto", "structure", "manifest", "profile"), default="profile")
    cli.add_argument("--json-events", action="store_true", help="Emit JSONL events on stdout")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Validate input and predict size without writing")
    modes.add_argument("--verify", action="store_true", help="Check a converted file against the profile and hash")
    a = cli.parse_args(argv)

    require(
        sys.byteorder == "little" and struct.calcsize("P") == 8,
        "64-bit little-endian host required",
    )
    require(1 <= a.threads <= 32, "Expected 1..32 workers")
    src = a.source.resolve(strict=True)
    profile = load_profile(a.profile)
    strict_v1 = is_v1_profile(profile) and profile.get("architecture") == "qwen3"

    on_event = (lambda ev: print(json.dumps(ev, ensure_ascii=False), flush=True)) if a.json_events else None
    print_text = not a.json_events

    if a.verify:
        require(not a.output, "--verify only accepts a source")
        res = verify_file(
            src,
            profile=profile,
            expect_sha256=a.expect_sha256,
            mode=a.verify_mode,
            allow_fallback=not strict_v1,
            on_event=on_event,
            print_text=print_text,
        )
        require(res.ok, "; ".join(res.errors) or "Verification failed")
        return

    if a.plan:
        if src.is_file() and src.suffix.lower() == ".safetensors":
            src = resolve_hf_source(src)
        if src.is_dir():
            meta, ts, extra_w = _read_hf_full(src, strict_qwen3=strict_v1)
            info = model_info_from_gguf_meta(src, "hf_folder", meta, ts, extra_warnings=extra_w)
        else:
            meta, ts, align_v = _read_gguf_full(src)
            info = model_info_from_gguf_meta(src, "gguf", meta, ts, alignment=align_v)
        p = plan_conversion(meta, ts, info, profile, allow_fallback=not strict_v1)
        stem = src.name if src.is_dir() else src.stem
        dst = (a.output or src.with_name(stem + "-dense.gguf")).absolute()
        if on_event:
            on_event({"event": "inspect", "model": info.to_dict()})
            on_event({"event": "plan", "output": str(dst), **p.to_dict(include_tensors=True)})
        else:
            print(p.profile_name, len(ts), "tensors", p.counts, flush=True)
            print(f"Output: {dst} ({p.total_bytes:,} bytes, {p.total_bytes / 2**30:.3f} GiB)", flush=True)
        return

    convert(
        src,
        a.output,
        profile,
        lib_path=a.lib,
        threads=a.threads,
        expect_sha256=a.expect_sha256,
        imatrix_path=a.imatrix,
        conflict=a.conflict,
        allow_fallback=not strict_v1,
        strict_qwen3=strict_v1,
        on_event=on_event,
        print_text=print_text,
    )


def interactive():
    if (
        os.name != "nt"
        or not getattr(sys, "frozen", False)
        or not sys.stdin
        or not sys.stdin.isatty()
        or not sys.stdout.isatty()
    ):
        return False
    ids = (C.c_ulong * 2)()
    return C.windll.kernel32.GetConsoleProcessList(ids, 2) == 1


if __name__ == "__main__":
    pause = interactive()
    try:
        if pause and len(sys.argv) == 1:
            print("Strata Forge | Universal Model Converter (GGUF & Safetensors)")
            print("Перетащите папку модели, её safetensors или исходный GGUF в это окно.")
            path = input("Путь к модели > ").strip().strip('"')
            if not path:
                sys.exit(0)
            main([path])
        else:
            main()
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        AttributeError,
        struct.error,
        OverflowError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if pause:
            input("Нажмите Enter, чтобы закрыть окно.")
