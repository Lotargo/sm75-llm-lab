"""Core conversion, planning, inspection, verification, and JSONL event engine."""

from __future__ import annotations

import array
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from .backend import Backend, IMatrixData, default_lib, load_imatrix
from .gguf_io import (
    build_header,
    model_info_from_gguf_meta,
    read_gguf,
    sort_tensors_canonical,
)
from .hf_io import detect_llama_bridge, inspect_hf_soft, read_hf, resolve_hf_source
from .profiles import infer_file_type, is_v1_profile, resolve_tensor_dtype
from .types import (
    RAW_TYPES,
    TYPE_CATALOG,
    TYPES,
    ConversionPlan,
    ModelInfo,
    PlanEntry,
    Tensor,
    VerifyResult,
    align,
    exact,
    load_json,
    require,
    sha256_file,
)

EventCallback = Callable[[dict[str, Any]], None]


def _emit(cb: EventCallback | None, payload: dict[str, Any]) -> None:
    if cb is not None:
        cb(payload)


def inspect_source(
    source_path: Path,
) -> tuple[ModelInfo, dict[str, bytes] | None, list[Tensor] | None]:
    """Inspect any GGUF file, HF model directory, or .safetensors shard."""
    src = Path(source_path).resolve(strict=True)
    if src.is_file() and src.suffix.lower() == ".gguf":
        meta, ts, alignment = read_gguf(src)
        info = model_info_from_gguf_meta(src, "gguf", meta, ts, alignment=alignment)
        return info, meta, ts

    if src.is_file() and src.suffix.lower() == ".safetensors":
        folder = resolve_hf_source(src)
        info, meta, ts = inspect_hf_soft(folder)
        info.source_kind = "safetensors"
        return info, meta, ts

    if src.is_dir():
        return inspect_hf_soft(src)

    raise ValueError(f"Unsupported input: {src.name} (expected GGUF file, HF folder, or .safetensors)")


def plan_conversion(
    meta: dict[str, bytes],
    ts: list[Tensor],
    model_info: ModelInfo,
    profile: dict[str, Any],
    *,
    allow_fallback: bool = True,
    verify: bool = False,
    imatrix: IMatrixData | None = None,
) -> ConversionPlan:
    """Compute a complete tensor-by-tensor conversion plan without touching disk."""
    ordered = sort_tensors_canonical(ts)
    alignment = model_info.alignment or 32
    block_count = model_info.block_count

    offset = 0
    entries: list[PlanEntry] = []
    fallbacks: list[PlanEntry] = []
    plan_warnings: list[str] = list(model_info.warnings)
    missing_im_types: set[str] = set()

    for t in ordered:
        dst, req, fb_reason, rule_src = resolve_tensor_dtype(
            t, profile, block_count, allow_fallback=allow_fallback
        )
        if verify:
            require(
                t.dtype == dst,
                f"{t.name}: got {t.dtype}, expected {dst}",
            )
        else:
            require(
                t.dtype in RAW_TYPES,
                f"{t.name}: got {t.dtype}, expected unquantized weights (BF16/F16/F32). Re-quantization is not supported.",
            )
            info = TYPE_CATALOG[dst]
            if info.requires_imatrix and imatrix is None:
                missing_im_types.add(dst)

        dst_bytes = t.size(dst)
        entry = PlanEntry(
            tensor=t,
            dst_dtype=dst,
            offset=offset,
            dst_bytes=dst_bytes,
            requested_dtype=req,
            fallback_reason=fb_reason,
            rule_source=rule_src,
        )
        entries.append(entry)
        if fb_reason:
            fallbacks.append(entry)
        offset += align(dst_bytes, alignment)

    if missing_im_types:
        plan_warnings.append(
            "imatrix_required:" + ",".join(sorted(missing_im_types))
        )

    rows = [(e.tensor, e.dst_dtype, e.offset) for e in entries]
    file_type = infer_file_type(profile, rows)
    head = build_header(meta, rows, file_type, alignment=alignment)
    counts = dict(Counter(e.dst_dtype for e in entries))

    return ConversionPlan(
        model=model_info,
        profile_name=str(profile.get("name", "custom")),
        file_type=file_type,
        entries=entries,
        header_bytes=len(head),
        data_bytes=offset,
        total_bytes=len(head) + offset,
        counts=counts,
        fallbacks=fallbacks,
        warnings=plan_warnings,
        alignment=alignment,
    )


def _permute_qk_head_rows(raw: bytes, head_dim: int, row_bytes: int) -> bytes:
    """Apply Llama/Mistral interleaved -> NeoX permutation on one attention head."""
    half = head_dim // 2
    out = bytearray(len(raw))
    mv = memoryview(raw)
    pos = 0
    for j in range(half):
        r0 = j * row_bytes
        r1 = (half + j) * row_bytes
        out[pos : pos + row_bytes] = mv[r0 : r0 + row_bytes]
        pos += row_bytes
        out[pos : pos + row_bytes] = mv[r1 : r1 + row_bytes]
        pos += row_bytes
    return bytes(out)


def _apply_add_scalar_fp32(backend: Backend, src_dtype: str, raw: bytes, n_elems: int, scalar: float) -> bytes:
    """Convert raw vector to FP32 and add a constant scalar (e.g. +1.0 for Gemma2/3 RMSNorm)."""
    fp32_bytes = backend.encode(src_dtype, "F32", n_elems, 1, raw)
    arr = array.array("f")
    arr.frombytes(fp32_bytes)
    for i in range(len(arr)):
        arr[i] += scalar
    return arr.tobytes()


def _iter_tensor_chunks(
    t: Tensor,
    chunk_rows: int,
    imatrix: IMatrixData | None,
):
    """Yield (src_dtype, row_count, raw_bytes, imatrix_bytes_or_None) chunks for a tensor."""
    row_bytes = t.width * TYPES[t.dtype][2]

    # Case 1: Stacked 3D MoE experts from multiple slices
    if t.slices:
        n_experts = t.dims[2] if len(t.dims) >= 3 else 1
        rows_per_slice = t.rows // max(1, len(t.slices))
        for s_idx, (sp, soff, sblen) in enumerate(t.slices):
            im = imatrix.get_for_tensor(t.name, t.width, s_idx) if imatrix else None
            remaining = rows_per_slice
            with sp.open("rb") as f:
                f.seek(soff)
                while remaining > 0:
                    count = min(remaining, chunk_rows)
                    raw = exact(f, count * row_bytes)
                    yield t.dtype, count, raw, im
                    remaining -= count
        return

    # Case 2: Llama/Mistral Q/K head-row permutation
    if t.row_perm_heads > 0 and t.rank == 2:
        n_heads = t.row_perm_heads
        head_dim = t.rows // n_heads
        require(
            t.rows % n_heads == 0 and head_dim % 2 == 0,
            f"{t.name}: invalid head count {n_heads} for {t.rows} rows",
        )
        im = imatrix.get_for_tensor(t.name, t.width, 0) if imatrix else None
        head_bytes = head_dim * row_bytes
        with t.path.open("rb") as f:
            f.seek(t.offset)
            for _ in range(n_heads):
                raw_head = exact(f, head_bytes)
                perm_head = _permute_qk_head_rows(raw_head, head_dim, row_bytes)
                yield t.dtype, head_dim, perm_head, im
        return

    # Case 3: Standard contiguous 1D / 2D / 3D tensor
    if t.rank == 3:
        # Process per expert slice so per-expert imatrix (if present) aligns cleanly
        n_experts = t.dims[2]
        rows_per_exp = t.dims[1]
        with t.path.open("rb") as f:
            f.seek(t.offset)
            for e_idx in range(n_experts):
                im = imatrix.get_for_tensor(t.name, t.width, e_idx) if imatrix else None
                remaining = rows_per_exp
                while remaining > 0:
                    count = min(remaining, chunk_rows)
                    raw = exact(f, count * row_bytes)
                    yield t.dtype, count, raw, im
                    remaining -= count
        return

    im = imatrix.get_for_tensor(t.name, t.width, 0) if imatrix else None
    remaining = t.rows
    with t.path.open("rb") as f:
        f.seek(t.offset)
        while remaining > 0:
            count = min(remaining, chunk_rows)
            raw = exact(f, count * row_bytes)
            yield t.dtype, count, raw, im
            remaining -= count


def _convert_to_file(
    path: Path,
    head: bytes,
    entries: list[PlanEntry],
    backend: Backend,
    threads: int,
    alignment: int = 32,
    imatrix: IMatrixData | None = None,
    on_event: EventCallback | None = None,
    print_text: bool = True,
) -> None:
    start = time.monotonic()
    total_bytes = len(head) + sum(align(e.dst_bytes, alignment) for e in entries)
    total_tensors = len(entries)

    backend.prepare_types({e.dst_dtype for e in entries})
    _emit(
        on_event,
        {
            "event": "start",
            "total_tensors": total_tensors,
            "total_bytes": total_bytes,
        },
    )

    with path.open("xb") as out, ThreadPoolExecutor(threads) as pool:
        out.write(head)
        written = len(head)
        for i, entry in enumerate(entries, 1):
            t = entry.tensor
            dst = entry.dst_dtype
            require(written == len(head) + entry.offset, f"Unaligned output before {t.name}")
            chunk = max(1, 262144 // t.width)
            pending: deque = deque()

            def _submit(src_dt: str, cnt: int, raw_data: bytes, im_bytes: bytes | None):
                if t.add_scalar != 0.0:
                    shifted = _apply_add_scalar_fp32(
                        backend, src_dt, raw_data, cnt * t.width, t.add_scalar
                    )
                    return pool.submit(backend.encode, "F32", dst, t.width, cnt, shifted, im_bytes)
                return pool.submit(backend.encode, src_dt, dst, t.width, cnt, raw_data, im_bytes)

            for src_dt, count, raw, im_bytes in _iter_tensor_chunks(t, chunk, imatrix):
                pending.append(_submit(src_dt, count, raw, im_bytes))
                if len(pending) >= 2 * threads:
                    result = pending.popleft().result()
                    out.write(result)
                    written += len(result)

            while pending:
                result = pending.popleft().result()
                out.write(result)
                written += len(result)

            require(
                written == len(head) + entry.offset + entry.dst_bytes,
                f"Wrong length for {t.name}",
            )
            pad = align(written, alignment) - written
            if pad:
                out.write(bytes(pad))
                written += pad

            elapsed = time.monotonic() - start
            _emit(
                on_event,
                {
                    "event": "progress",
                    "index": i,
                    "total": total_tensors,
                    "tensor": t.name,
                    "dtype": dst,
                    "bytes_done": written,
                    "bytes_total": total_bytes,
                    "elapsed": round(elapsed, 2),
                },
            )
            if print_text and (i == 2 or i % 11 == 0 or i == total_tensors):
                print(
                    f"{i}/{total_tensors}  {t.name}  {dst}  {elapsed:.1f}s",
                    flush=True,
                )
        out.flush()
        os.fsync(out.fileno())


def _publish(temp: Path, dst: Path, overwrite: bool = False) -> None:
    if overwrite:
        os.replace(temp, dst)
        return
    if os.name == "nt":
        temp.rename(dst)
    else:
        os.link(temp, dst)


def resolve_output_path(
    dst: Path,
    conflict: str = "error",
) -> Path:
    """Resolve output path according to conflict policy ('error' | 'overwrite' | 'rename')."""
    if conflict == "rename":
        cand = dst
        idx = 2
        while cand.exists() or cand.with_suffix(".json").exists():
            cand = dst.with_name(f"{dst.stem}-{idx}{dst.suffix}")
            idx += 1
        return cand
    return dst


def convert(
    source: Path,
    output: Path | None,
    profile: dict[str, Any],
    *,
    lib_path: Path | None = None,
    threads: int = 6,
    expect_sha256: str | None = None,
    imatrix_path: Path | None = None,
    conflict: str = "error",
    allow_fallback: bool = True,
    strict_qwen3: bool = False,
    on_event: EventCallback | None = None,
    print_text: bool = True,
) -> dict[str, Any]:
    """Run full streaming conversion, post-validation, SHA-256 hashing, and manifest write."""
    require(1 <= threads <= 32, "Expected 1..32 workers")
    if expect_sha256:
        require(bool(re.fullmatch(r"[a-fA-F0-9]{64}", expect_sha256)), "Invalid SHA-256")

    src_in = Path(source).resolve(strict=True)
    src = resolve_hf_source(src_in) if src_in.is_file() and src_in.suffix.lower() == ".safetensors" else src_in

    start = time.monotonic()

    if src.is_dir():
        meta, ts, extra_w = read_hf(src, strict_qwen3=strict_qwen3)
        model_info = model_info_from_gguf_meta(src, "hf_folder", meta, ts, alignment=32, extra_warnings=extra_w)
    else:
        meta, ts, alignment = read_gguf(src)
        model_info = model_info_from_gguf_meta(src, "gguf", meta, ts, alignment=alignment)

    imatrix = load_imatrix(imatrix_path) if imatrix_path else None
    plan = plan_conversion(
        meta,
        ts,
        model_info,
        profile,
        allow_fallback=allow_fallback,
        imatrix=imatrix,
    )

    # Check hard imatrix requirements before doing any disk work
    for e in plan.entries:
        if TYPE_CATALOG[e.dst_dtype].requires_imatrix and imatrix is None:
            raise ValueError(
                f"Target type {e.dst_dtype} (for {e.tensor.name}) requires an importance matrix (--imatrix)."
            )

    stem = src.name if src.is_dir() else src.stem
    prof_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", plan.profile_name).strip("-") or "custom"
    default_suffix = "-dense.gguf" if strict_qwen3 else f"-{prof_slug}.gguf"
    dst_raw = (output or src.with_name(stem + default_suffix)).absolute()
    require(dst_raw.suffix.lower() == ".gguf", "Use a .gguf target")
    require(dst_raw.resolve() != src, "Source and destination are identical")

    dst = resolve_output_path(dst_raw, conflict=conflict)
    report = dst.with_suffix(".json")
    overwrite = conflict == "overwrite"
    if not overwrite:
        for path in (dst, report):
            require(
                not path.exists() and not path.is_symlink(),
                f"Already exists: {path}",
            )

    rows = [(e.tensor, e.dst_dtype, e.offset) for e in plan.entries]
    head = build_header(meta, rows, plan.file_type, alignment=plan.alignment)
    total = len(head) + plan.data_bytes

    _emit(
        on_event,
        {
            "event": "plan",
            "output": str(dst),
            **plan.to_dict(include_tensors=False),
        },
    )
    if print_text:
        print(plan.profile_name, len(ts), "tensors", plan.counts, flush=True)
        print(
            f"Output: {dst} ({total:,} bytes, {total / 2**30:.3f} GiB)",
            flush=True,
        )

    actual_lib = Path(lib_path) if lib_path else default_lib()
    backend = Backend(actual_lib)

    dst.parent.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(dst.parent).free >= total + 1024**2,
        "Insufficient free space",
    )

    # Snapshot source files to detect mid-conversion modification
    sources: set[Path] = set()
    for t in ts:
        if t.slices:
            sources.update(sp for sp, _, _ in t.slices)
        else:
            sources.add(t.path)
    if src.is_dir():
        sources.update(
            f
            for f in src.iterdir()
            if f.name
            in (
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "tokenizer.model",
                "chat_template.jinja",
                "generation_config.json",
            )
        )

    def _stamp() -> dict[str, tuple[int, int]]:
        return {
            f.name: (f.stat().st_size, f.stat().st_mtime_ns)
            for f in sorted(sources)
        }

    before = _stamp()

    with tempfile.TemporaryDirectory(prefix=".strata-forge-", dir=dst.parent) as tmp:
        target = Path(tmp) / "converted.gguf"
        _convert_to_file(
            target,
            head,
            plan.entries,
            backend,
            threads,
            alignment=plan.alignment,
            imatrix=imatrix,
            on_event=on_event,
            print_text=print_text,
        )
        require(_stamp() == before, "Source was modified during conversion")

        # Structural verification of output before publishing
        v_meta, v_ts, v_align = read_gguf(target)
        v_info = model_info_from_gguf_meta(target, "gguf", v_meta, v_ts, alignment=v_align)
        v_plan = plan_conversion(
            v_meta, v_ts, v_info, profile, allow_fallback=allow_fallback, verify=True
        )
        v_rows = [(e.tensor, e.dst_dtype, e.offset) for e in v_plan.entries]
        v_head = build_header(v_meta, v_rows, v_plan.file_type, alignment=v_align)
        require(target.stat().st_size == len(v_head) + v_plan.data_bytes, "Unexpected GGUF size")
        with target.open("rb") as f:
            require(exact(f, len(head)) == head, "Metadata changed during write")

        _emit(on_event, {"event": "hashing", "path": str(target)})
        digest = sha256_file(target)
        _emit(on_event, {"event": "hash", "sha256": digest})
        if print_text:
            print("SHA-256", digest, flush=True)
        if expect_sha256:
            require(digest == expect_sha256.lower(), "SHA-256 mismatch")

        elapsed = round(time.monotonic() - start, 2)
        record = {
            "profile": profile,
            "architecture": model_info.architecture,
            "file_type": plan.file_type,
            "input": src.name,
            "inputs_bytes": {k: v[0] for k, v in before.items()},
            "library_sha256": sha256_file(actual_lib),
            "imatrix": imatrix_path.name if imatrix_path else None,
            "threads": threads,
            "output": dst.name,
            "bytes": total,
            "sha256": digest,
            "counts": plan.counts,
            "fallbacks": [
                {
                    "name": e.tensor.name,
                    "requested": e.requested_dtype,
                    "actual": e.dst_dtype,
                    "reason": e.fallback_reason,
                }
                for e in plan.fallbacks
            ],
            "seconds": elapsed,
            "tensors": [
                {
                    "name": e.tensor.name,
                    "in": e.tensor.dtype,
                    "out": e.dst_dtype,
                    "ggml_dims": list(e.tensor.dims),
                    "bytes": e.dst_bytes,
                }
                for e in plan.entries
            ],
        }
        side = Path(tmp) / "manifest.json"
        side.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _publish(side, report, overwrite=overwrite)
        try:
            _publish(target, dst, overwrite=overwrite)
        except BaseException:
            if not overwrite:
                report.unlink(missing_ok=True)
            raise

    _emit(
        on_event,
        {
            "event": "done",
            "output": str(dst),
            "manifest": str(report),
            "sha256": digest,
            "bytes": total,
            "seconds": elapsed,
            "counts": plan.counts,
        },
    )
    if print_text:
        print(f"OK in {elapsed} s. Manifest: {report}", flush=True)
    return record


def verify_file(
    path: Path,
    *,
    profile: dict[str, Any] | None = None,
    manifest_path: Path | None = None,
    expect_sha256: str | None = None,
    mode: str = "auto",
    allow_fallback: bool = True,
    on_event: EventCallback | None = None,
    print_text: bool = True,
) -> VerifyResult:
    """Verify a GGUF file in 'auto', 'structure', 'manifest', or 'profile' mode."""
    p = Path(path).resolve(strict=True)
    if expect_sha256:
        require(bool(re.fullmatch(r"[a-fA-F0-9]{64}", expect_sha256)), "Invalid SHA-256")

    # Resolve auto mode
    auto_manifest = manifest_path or p.with_suffix(".json")
    manifest_data: dict[str, Any] | None = None
    if auto_manifest and auto_manifest.is_file():
        try:
            cand = load_json(auto_manifest)
            if isinstance(cand, dict) and isinstance(cand.get("tensors"), list) and "bytes" in cand:
                manifest_data = cand
        except Exception:
            manifest_data = None

    eff_mode = mode
    if eff_mode == "auto":
        if manifest_data is not None:
            eff_mode = "manifest"
        elif profile is not None:
            eff_mode = "profile"
        else:
            eff_mode = "structure"

    errors: list[str] = []
    warnings: list[str] = []
    arch = ""
    counts: dict[str, int] = {}
    tensor_count = 0
    actual_sha = ""
    prof_name = str(profile.get("name", "")) if profile else ""

    try:
        meta, ts, alignment = read_gguf(p)
        info = model_info_from_gguf_meta(p, "gguf", meta, ts, alignment=alignment)
        arch = info.architecture
        tensor_count = len(ts)
        counts = dict(Counter(t.dtype for t in ts))

        # Verify exact file size matches last tensor aligned end
        max_end = max(align(t.offset + t.size(), alignment) for t in ts)
        actual_size = p.stat().st_size
        if actual_size != max_end:
            errors.append(
                f"File size mismatch: actual {actual_size:,} bytes vs expected {max_end:,} bytes"
            )

        if eff_mode == "manifest":
            if manifest_data is None:
                errors.append(f"Manifest not found or invalid: {auto_manifest}")
            else:
                if manifest_data.get("bytes") and manifest_data["bytes"] != actual_size:
                    errors.append(
                        f"Manifest size mismatch: file {actual_size:,} vs manifest {manifest_data['bytes']:,}"
                    )
                if manifest_data.get("profile") and isinstance(manifest_data["profile"], dict):
                    prof_name = str(manifest_data["profile"].get("name", ""))
                by_name = {t.name: t for t in ts}
                m_tensors = manifest_data.get("tensors") or []
                if len(m_tensors) != len(ts):
                    errors.append(
                        f"Tensor count mismatch: file {len(ts)} vs manifest {len(m_tensors)}"
                    )
                for item in m_tensors:
                    tname = item["name"]
                    if tname not in by_name:
                        errors.append(f"Missing tensor from manifest: {tname}")
                        if len(errors) >= 10:
                            break
                        continue
                    t = by_name[tname]
                    if t.dtype != item["out"]:
                        errors.append(f"{tname}: dtype {t.dtype} vs manifest {item['out']}")
                    if list(t.dims) != list(item["ggml_dims"]):
                        errors.append(f"{tname}: dims {list(t.dims)} vs manifest {item['ggml_dims']}")
                    if t.size() != item["bytes"]:
                        errors.append(f"{tname}: bytes {t.size()} vs manifest {item['bytes']}")
                    if len(errors) >= 10:
                        break
                if not expect_sha256 and isinstance(manifest_data.get("sha256"), str):
                    expect_sha256 = manifest_data["sha256"]

        elif eff_mode == "profile":
            require(profile is not None, "Profile mode requires a profile JSON")
            v_plan = plan_conversion(
                meta, ts, info, profile, allow_fallback=allow_fallback, verify=True
            )
            v_rows = [(e.tensor, e.dst_dtype, e.offset) for e in v_plan.entries]
            v_head = build_header(meta, v_rows, v_plan.file_type, alignment=alignment)
            if actual_size != len(v_head) + v_plan.data_bytes:
                errors.append("Unexpected GGUF size for profile")
            with p.open("rb") as f:
                if exact(f, len(v_head)) != v_head:
                    errors.append("Header or tensor offsets do not match profile")

        _emit(on_event, {"event": "hashing", "path": str(p)})
        actual_sha = sha256_file(p)
        _emit(on_event, {"event": "hash", "sha256": actual_sha})
        if print_text:
            print(prof_name or eff_mode, counts, flush=True)
            print("SHA-256", actual_sha, flush=True)

        if expect_sha256 and actual_sha != expect_sha256.lower():
            errors.append(
                f"SHA-256 mismatch: expected {expect_sha256.lower()[:16]}..., got {actual_sha[:16]}..."
            )
    except Exception as exc:
        errors.append(str(exc))

    ok = len(errors) == 0
    res = VerifyResult(
        ok=ok,
        mode=eff_mode,
        path=p,
        architecture=arch,
        tensor_count=tensor_count,
        counts=counts,
        sha256=actual_sha,
        expected_sha256=(expect_sha256 or "").lower(),
        manifest_path=auto_manifest if (eff_mode == "manifest" and manifest_data is not None) else None,
        profile_name=prof_name,
        errors=errors,
        warnings=warnings,
    )
    _emit(on_event, {"event": "verify", **res.to_dict()})
    if print_text:
        if ok:
            print("OK", flush=True)
        else:
            for e in errors:
                print(f"ERROR: {e}", flush=True)
    return res


def run_llama_bridge(
    hf_folder: Path,
    out_gguf: Path,
    outtype: str = "bf16",
    on_line: Callable[[str], None] | None = None,
) -> Path:
    """Invoke llama.cpp convert_hf_to_gguf.py to produce an unquantized intermediate GGUF."""
    bridge = detect_llama_bridge()
    require(bridge.available and bridge.python_path and bridge.script_path, f"Bridge unavailable: {bridge.reason}")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if bridge.gguf_py_dir:
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(bridge.gguf_py_dir) + (os.pathsep + prev if prev else "")

    cmd = [
        str(bridge.python_path),
        str(bridge.script_path),
        str(hf_folder),
        "--outfile",
        str(out_gguf),
        "--outtype",
        outtype,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if on_line:
            on_line(line.rstrip())
    code = proc.wait()
    require(code == 0, f"convert_hf_to_gguf.py failed with exit code {code}")
    return out_gguf
