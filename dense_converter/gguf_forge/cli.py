"""Strata Forge command-line interface (universal LLM GGUF + Diffusion ConvRot Safetensors)."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from .backend import default_lib, load_imatrix
from .engine import convert, inspect_source, plan_conversion, run_llama_bridge, verify_file
from .profiles import load_profile
from .safetensors_quant import (
    DIFFUSION_FORMATS,
    convert_diffusion_safetensors,
    detect_torch_python,
    inspect_diffusion_safetensors,
    plan_diffusion_safetensors,
    verify_safetensors_file,
)
from .types import require


def _base_dir() -> Path:
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    return here.parent if here.name == "gguf_forge" else here


def default_profile_path() -> Path:
    base = _base_dir()
    for cand in (
        base / "profiles" / "gyro-s-v1.json",
        base / "qwen3-dense-v1.json",
    ):
        if cand.is_file():
            return cand
    return base / "qwen3-dense-v1.json"


def _jsonl_emitter(event: dict[str, Any]) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


def _is_standalone_safetensors(path: Path) -> bool:
    """True when path is a standalone diffusion/encoder .safetensors (no HF config.json next to it)."""
    if not (path.is_file() and path.suffix.lower() == ".safetensors"):
        return False
    return not (path.parent / "config.json").is_file()


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    cli = argparse.ArgumentParser(
        prog="strata-forge",
        description="Strata Forge: universal LLM (GGUF) & diffusion (ComfyUI ConvRot safetensors) converter.",
    )
    cli.add_argument("source", type=Path, help="Local HF folder, .safetensors file, or .gguf file")
    cli.add_argument("output", nargs="?", type=Path, help="Output .gguf or .safetensors path")
    cli.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    cli.add_argument("--lib", type=Path, default=default_lib(), help="Path to ggml-base DLL or .so")
    cli.add_argument("--profile", type=Path, default=None, help="Quantization profile JSON (v1 or v2, GGUF mode)")
    cli.add_argument("--imatrix", type=Path, default=None, help="Optional llama.cpp imatrix (.imatrix / .dat)")
    cli.add_argument("--expect-sha256", help="Require this output SHA-256")
    cli.add_argument(
        "--conflict",
        choices=("error", "overwrite", "rename"),
        default="error",
        help="Behavior when destination file exists (default: error)",
    )
    cli.add_argument(
        "--verify-mode",
        choices=("auto", "structure", "manifest", "profile"),
        default="auto",
        help="Verification mode when --verify is set",
    )
    cli.add_argument(
        "--json-events",
        action="store_true",
        help="Emit machine-readable JSON Lines events on stdout",
    )
    cli.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable automatic dtype fallback when tensor width is not divisible by block size",
    )

    # Diffusion safetensors options
    cli.add_argument(
        "--safetensors-format",
        choices=DIFFUSION_FORMATS,
        default=None,
        help="Target format for diffusion/encoder .safetensors (default: int8_convrot for standalone .safetensors)",
    )
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Device for ConvRot safetensors")
    cli.add_argument("--bake-lora", type=Path, default=None, help="Optional ComfyUI LoRA .safetensors to bake before ConvRot")
    cli.add_argument("--lora-strength", type=float, default=1.0, help="LoRA merge strength (default: 1.0)")
    cli.add_argument("--quantize-clip-vae", action="store_true", help="Also quantize CLIP/VAE in full SDXL checkpoints")
    cli.add_argument("--quantize-all-2d", action="store_true", help="Quantize all 2D UNet weights (including emb_layers/proj)")

    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--inspect", action="store_true", help="Inspect source model and print summary")
    modes.add_argument("--plan", action="store_true", help="Validate input and predict output size without writing")
    modes.add_argument("--verify", action="store_true", help="Verify an existing GGUF or .safetensors file")
    modes.add_argument(
        "--bridge-convert",
        action="store_true",
        help="Convert unsupported HF folder to intermediate BF16 GGUF via llama.cpp convert_hf_to_gguf.py",
    )

    a = cli.parse_args(argv)
    require(
        sys.byteorder == "little" and struct.calcsize("P") == 8,
        "64-bit little-endian host required",
    )

    on_event = _jsonl_emitter if a.json_events else None
    print_text = not a.json_events

    try:
        src_resolved = a.source.resolve(strict=True)
        is_diff_st = bool(a.safetensors_format) or _is_standalone_safetensors(src_resolved)

        if a.bridge_convert:
            out = (a.output or src_resolved.with_name(src_resolved.name + "-bf16.gguf")).absolute()

            def _on_line(line: str) -> None:
                if on_event:
                    on_event({"event": "log", "text": line})
                else:
                    print(line, flush=True)

            run_llama_bridge(src_resolved, out, outtype="bf16", on_line=_on_line)
            if on_event:
                on_event({"event": "done", "output": str(out)})
            else:
                print(f"OK: {out}", flush=True)
            return 0

        if a.inspect:
            if is_diff_st:
                d_info, _h, _m = inspect_diffusion_safetensors(src_resolved)
                payload = d_info.to_dict()
            else:
                info, _meta, _ts = inspect_source(src_resolved)
                payload = info.to_dict()
            if on_event:
                on_event({"event": "inspect", "model": payload})
            else:
                print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
            return 0

        if a.verify:
            if src_resolved.suffix.lower() == ".safetensors":
                res_st = verify_safetensors_file(
                    src_resolved,
                    expect_sha256=a.expect_sha256,
                    on_event=on_event,
                    print_text=print_text,
                )
                return 0 if res_st["ok"] else 1
            prof = load_profile(a.profile) if a.profile else None
            res = verify_file(
                src_resolved,
                profile=prof,
                expect_sha256=a.expect_sha256,
                mode=a.verify_mode,
                allow_fallback=not a.no_fallback,
                on_event=on_event,
                print_text=print_text,
            )
            return 0 if res.ok else 1

        # Diffusion safetensors mode (plan or convert)
        if is_diff_st:
            fmt = a.safetensors_format or "int8_convrot"
            if a.plan:
                d_info, h, _m = inspect_diffusion_safetensors(src_resolved)
                d_plan = plan_diffusion_safetensors(
                    d_info,
                    h,
                    fmt,
                    quantize_clip_vae=a.quantize_clip_vae,
                    quantize_all_2d=a.quantize_all_2d,
                )
                if on_event:
                    on_event({"event": "inspect", "model": d_info.to_dict()})
                    on_event(
                        {
                            "event": "plan",
                            "format": fmt,
                            "total_bytes": d_plan.total_bytes,
                            "source_bytes": d_info.source_bytes,
                            "quantized_count": d_plan.quantized_count,
                            "kept_count": d_plan.kept_count,
                            "counts": d_plan.counts,
                        }
                    )
                else:
                    print(
                        f"{d_info.arch_label} -> {fmt} | {len(d_plan.entries)} tensors ({d_plan.quantized_count} quantized) {d_plan.counts}",
                        flush=True,
                    )
                    print(
                        f"Output: {d_plan.total_bytes:,} bytes ({d_plan.total_bytes / 2**30:.3f} GiB)",
                        flush=True,
                    )
                return 0

            # Actual conversion requires torch: delegate to detected torch Python if missing here
            try:
                import torch  # noqa: F401
                import safetensors  # noqa: F401
            except ImportError:
                torch_py, _has_ck = detect_torch_python()
                require(
                    torch_py is not None,
                    "Diffusion safetensors quantization requires a Python environment with torch + safetensors.",
                )
                env = os.environ.copy()
                pkg_root = _base_dir()
                if not (pkg_root / "gguf_forge").is_dir():
                    cand = pkg_root / "dense_converter"
                    if (cand / "gguf_forge").is_dir():
                        pkg_root = cand
                prev = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = str(pkg_root) + (os.pathsep + prev if prev else "")
                env["PYTHONUTF8"] = "1"
                fwd_args = argv if argv is not None else sys.argv[1:]
                proc = subprocess.run([str(torch_py), "-m", "gguf_forge.cli", *fwd_args], env=env)
                return proc.returncode

            convert_diffusion_safetensors(
                src_resolved,
                a.output,
                fmt,
                device=a.device,
                quantize_clip_vae=a.quantize_clip_vae,
                quantize_all_2d=a.quantize_all_2d,
                bake_lora=a.bake_lora,
                lora_strength=a.lora_strength,
                conflict=a.conflict,
                on_event=on_event,
                print_text=print_text,
            )
            return 0

        # Standard LLM GGUF mode
        prof_path = a.profile or default_profile_path()
        profile = load_profile(prof_path)

        if a.plan:
            info, meta, ts = inspect_source(src_resolved)
            require(
                meta is not None and ts is not None,
                info.bridge_reason or "Source requires llama.cpp bridge conversion first",
            )
            imatrix = load_imatrix(a.imatrix) if a.imatrix else None
            plan = plan_conversion(
                meta,
                ts,
                info,
                profile,
                allow_fallback=not a.no_fallback,
                imatrix=imatrix,
            )
            stem = src_resolved.name if src_resolved.is_dir() else src_resolved.stem
            dst = (a.output or src_resolved.with_name(f"{stem}-{plan.profile_name}.gguf")).absolute()
            if on_event:
                on_event({"event": "inspect", "model": info.to_dict()})
                on_event({"event": "plan", "output": str(dst), **plan.to_dict(include_tensors=True)})
            else:
                print(plan.profile_name, len(plan.entries), "tensors", plan.counts, flush=True)
                print(
                    f"Output: {dst} ({plan.total_bytes:,} bytes, {plan.total_bytes / 2**30:.3f} GiB)",
                    flush=True,
                )
                if plan.fallbacks:
                    print(f"Fallbacks ({len(plan.fallbacks)}):", flush=True)
                    for fb in plan.fallbacks[:10]:
                        print(f"  {fb.tensor.name}: {fb.fallback_reason}", flush=True)
            return 0

        convert(
            src_resolved,
            a.output,
            profile,
            lib_path=a.lib,
            threads=a.threads,
            expect_sha256=a.expect_sha256,
            imatrix_path=a.imatrix,
            conflict=a.conflict,
            allow_fallback=not a.no_fallback,
            on_event=on_event,
            print_text=print_text,
        )
        return 0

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
        if on_event:
            on_event({"event": "error", "message": str(exc)})
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def _interactive() -> bool:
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


def entrypoint() -> None:
    pause = _interactive()
    code = 0
    try:
        if pause and len(sys.argv) == 1:
            print("Strata Forge | Universal LLM (GGUF) & Diffusion (ConvRot Safetensors) Converter")
            print("Drag and drop a model folder, .safetensors checkpoint, or source .gguf here.")
            path = input("Model path > ").strip().strip('"')
            if not path:
                sys.exit(0)
            code = main([path])
        else:
            code = main()
    finally:
        if pause:
            input("Press Enter to close.")
    sys.exit(code)


if __name__ == "__main__":
    entrypoint()
