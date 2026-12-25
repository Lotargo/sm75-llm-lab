"""GGML C library wrapper (ggml-base.dll / libggml-base.so) and imatrix loader."""

from __future__ import annotations

import array
import ctypes as C
import os
import struct
import sys
import threading
from pathlib import Path

from .gguf_io import read_gguf
from .types import RAW_TYPES, TYPE_CATALOG, TYPES, exact, read_num, require


def lib_filename() -> str:
    return "ggml-base.dll" if os.name == "nt" else "libggml-base.so"


def find_ggml_libs(extra_dirs: list[Path] | None = None) -> list[Path]:
    """Return existing ggml-base library candidates in priority order."""
    name = lib_filename()
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    pkg_parent = here.parent if here.name == "gguf_forge" else here
    repo_root = pkg_parent.parent if pkg_parent.name == "dense_converter" else pkg_parent

    dirs: list[Path] = []
    if extra_dirs:
        dirs.extend(extra_dirs)
    dirs.extend(
        [
            pkg_parent,
            repo_root / "work" / "dense-portable",
            repo_root / "work" / "dense-ggml" / "bin",
            repo_root / "work" / "llama" / "bin",
            repo_root / "strata-studio",
        ]
    )
    env_lib = os.environ.get("DENSE_GGML") or os.environ.get("GGML_BASE_LIB")
    candidates: list[Path] = []
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            candidates.append(p.resolve())
    seen: set[Path] = {c for c in candidates}
    for d in dirs:
        if not d:
            continue
        p = d / name
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(rp)
    return candidates


def default_lib(extra_dirs: list[Path] | None = None) -> Path:
    found = find_ggml_libs(extra_dirs)
    if found:
        return found[0]
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    pkg_parent = here.parent if here.name == "gguf_forge" else here
    return pkg_parent / lib_filename()


class Backend:
    """Thread-safe wrapper around llama.cpp ggml-base quantization routines."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        require(self.path.is_file(), f"GGML library not found: {self.path}")
        self.lib = C.CDLL(str(self.path))
        p = C.c_void_p
        n = C.c_int64

        self.quant = self.lib.ggml_quantize_chunk
        self.quant.argtypes = [C.c_int, p, p, n, n, n, p]
        self.quant.restype = C.c_size_t

        self.check = self.lib.ggml_validate_row_data
        self.check.argtypes = [C.c_int, p, C.c_size_t]
        self.check.restype = C.c_bool

        self.width = self.lib.ggml_row_size
        self.width.argtypes = [C.c_int, n]
        self.width.restype = C.c_size_t

        self._init_fn = getattr(self.lib, "ggml_quantize_init", None)
        if self._init_fn is not None:
            self._init_fn.argtypes = [C.c_int]
            self._init_fn.restype = None

        for kind in ("bf16", "fp16"):
            f_to = getattr(self.lib, f"ggml_{kind}_to_fp32_row")
            f_to.argtypes = [p, p, n]
            f_to.restype = None
            f_from = getattr(self.lib, f"ggml_fp32_to_{kind}_row", None)
            if f_from is not None:
                f_from.argtypes = [p, p, n]
                f_from.restype = None

        # Verify core types match our catalog
        for name in ("F32", "F16", "BF16", "Q5_K", "Q6_K", "Q8_0"):
            code, block, size = TYPES[name]
            require(
                self.width(code, block) == size,
                f"Incompatible GGML library for {name}",
            )

        self._init_lock = threading.Lock()
        self._initialized_codes: set[int] = set()

    def supports_type(self, dtype: str) -> bool:
        info = TYPE_CATALOG.get(dtype)
        if info is None or not info.can_quantize:
            return False
        try:
            return self.width(info.code, info.block_size) == info.block_bytes
        except Exception:
            return False

    def prepare_types(self, dtypes: set[str]) -> None:
        """Initialize GGML lookup tables for all target dtypes before worker threads start."""
        with self._init_lock:
            for dt in dtypes:
                info = TYPE_CATALOG.get(dt)
                require(info is not None, f"Unknown GGML type: {dt}")
                require(
                    self.width(info.code, info.block_size) == info.block_bytes,
                    f"GGML library does not support {dt} with expected block size",
                )
                if not info.is_raw and self._init_fn is not None and info.code not in self._initialized_codes:
                    self._init_fn(info.code)
                    self._initialized_codes.add(info.code)

    def encode(
        self,
        src: str,
        dst: str,
        w: int,
        rows: int,
        raw: bytes,
        imatrix: bytes | None = None,
    ) -> bytes:
        n = w * rows
        require(self.check(TYPES[src][0], raw, len(raw)), "NaN or invalid source data")

        # Fast-path copy when source and destination float format match
        if src == dst and src in RAW_TYPES:
            return raw

        x: bytes | C.Array = raw
        if src != "F32":
            buf = C.create_string_buffer(4 * n)
            convert = (
                self.lib.ggml_bf16_to_fp32_row
                if src == "BF16"
                else self.lib.ggml_fp16_to_fp32_row
            )
            convert(raw, buf, n)
            x = buf

        if dst == "F32":
            return x if isinstance(x, bytes) else x.raw

        if dst in ("F16", "BF16"):
            out = C.create_string_buffer(2 * n)
            fn_name = "ggml_fp32_to_bf16_row" if dst == "BF16" else "ggml_fp32_to_fp16_row"
            conv = getattr(self.lib, fn_name, None)
            require(conv is not None, f"GGML library lacks {fn_name}")
            conv(x, out, n)
            require(self.check(TYPES[dst][0], out, len(out)), f"Invalid {dst} output")
            return out.raw

        code, block, size = TYPES[dst]
        if self._init_fn is not None and code not in self._initialized_codes:
            with self._init_lock:
                if code not in self._initialized_codes:
                    self._init_fn(code)
                    self._initialized_codes.add(code)

        out = C.create_string_buffer(n // block * size)
        im_ptr = imatrix if imatrix is not None else None
        actual = self.quant(code, x, out, 0, rows, w, im_ptr)
        require(
            actual == len(out) and self.check(code, out, actual),
            f"Invalid {dst} block",
        )
        return out.raw


def test_ggml_lib(path: Path) -> tuple[bool, str, list[str]]:
    """Probe a ggml-base library and return (ok, message, supported_types)."""
    try:
        b = Backend(path)
        supported = [dt for dt in TYPE_CATALOG if b.supports_type(dt)]
        return True, f"OK ({len(supported)} types)", supported
    except Exception as exc:
        return False, str(exc), []


class IMatrixData:
    """Loaded llama.cpp importance matrix (supports both GGUF .imatrix and legacy .dat)."""

    def __init__(self, path: Path, entries: dict[str, tuple[int, bytes]]):
        self.path = path
        # tensor_name -> (num_slices, raw_float32_bytes)
        self.entries = entries

    @property
    def tensor_count(self) -> int:
        return len(self.entries)

    def get_for_tensor(self, name: str, width: int, slice_idx: int = 0) -> bytes | None:
        item = self.entries.get(name)
        if item is None:
            return None
        n_slices, raw = item
        stride = width * 4
        if len(raw) == stride:
            return raw
        if n_slices > 1 and len(raw) == n_slices * stride and 0 <= slice_idx < n_slices:
            start = slice_idx * stride
            return raw[start : start + stride]
        return None


def load_imatrix(path: Path) -> IMatrixData:
    """Load an importance matrix from GGUF (.imatrix / .gguf) or legacy binary (.dat)."""
    p = Path(path).resolve()
    require(p.is_file(), f"imatrix file not found: {p}")
    with p.open("rb") as f:
        head = f.read(4)

    if head == b"GGUF":
        return _load_imatrix_gguf(p)
    return _load_imatrix_legacy(p)


def _load_imatrix_gguf(path: Path) -> IMatrixData:
    _meta, ts, _align = read_gguf(path)
    sums: dict[str, tuple[tuple[int, ...], bytes]] = {}
    counts: dict[str, tuple[tuple[int, ...], bytes]] = {}
    with path.open("rb") as f:
        for t in ts:
            if t.dtype != "F32":
                continue
            if t.name.endswith(".in_sum2"):
                base = t.name[: -len(".in_sum2")]
                f.seek(t.offset)
                sums[base] = (t.dims, exact(f, t.size()))
            elif t.name.endswith(".counts"):
                base = t.name[: -len(".counts")]
                f.seek(t.offset)
                counts[base] = (t.dims, exact(f, t.size()))

    entries: dict[str, tuple[int, bytes]] = {}
    for name, (_sdims, sraw) in sums.items():
        if name not in counts:
            continue
        _cdims, craw = counts[name]
        s_arr = array.array("f")
        s_arr.frombytes(sraw)
        c_arr = array.array("f")
        c_arr.frombytes(craw)
        ncounts = len(c_arr)
        nsums = len(s_arr)
        if ncounts <= 0 or nsums <= 0 or nsums % ncounts != 0:
            continue
        ne0 = nsums // ncounts
        out = array.array("f", [0.0]) * nsums
        for j in range(ncounts):
            cnt = c_arr[j]
            base_off = j * ne0
            if cnt > 0.0:
                inv = 1.0 / cnt
                for i in range(ne0):
                    out[base_off + i] = s_arr[base_off + i] * inv
            else:
                for i in range(ne0):
                    out[base_off + i] = 1.0
        entries[name] = (ncounts, out.tobytes())

    require(len(entries) > 0, f"No valid imatrix entries found in GGUF: {path.name}")
    return IMatrixData(path, entries)


def _load_imatrix_legacy(path: Path) -> IMatrixData:
    entries: dict[str, tuple[int, bytes]] = {}
    with path.open("rb") as f:
        n_entries = read_num(f, "i")
        require(0 < n_entries <= 200_000, f"Invalid legacy imatrix entry count: {n_entries}")
        for _ in range(n_entries):
            name_len = read_num(f, "i")
            require(0 < name_len <= 4096, "Invalid imatrix tensor name length")
            name = exact(f, name_len).decode("utf-8")
            ncall = read_num(f, "i")
            nval = read_num(f, "i")
            require(0 < nval <= 10_000_000, f"Invalid imatrix value count for {name}")
            raw = exact(f, nval * 4)
            arr = array.array("f")
            arr.frombytes(raw)
            if ncall > 0:
                inv = 1.0 / float(ncall)
                for i in range(nval):
                    arr[i] *= inv
            else:
                for i in range(nval):
                    arr[i] = 1.0
            entries[name] = (1, arr.tobytes())

    require(len(entries) > 0, f"No entries in legacy imatrix: {path.name}")
    return IMatrixData(path, entries)
