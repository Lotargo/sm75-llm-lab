"""Strict ComfyUI-style model library scanner for Strata Studio.

Scans only dedicated category subdirectories inside the user-selected models
root folder. Loose files dropped directly into the root are ignored so every
asset maps cleanly to its dropdown selector inside the UI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from core.i18n import tr

CATEGORY_NAMES = (
    "checkpoints",
    "packs",
    "tokenizers",
    "dense_overlays",
    "embeddings",
    "ple",
    "mtp",
    "dflash2",
    "profiles",
    "vision",
)

CATEGORY_DESCRIPTIONS = {
    "checkpoints": "Основные GGUF / trunk модели (--native)",
    "packs": "Подпапки Strata pack (index.txt / dense.bin)",
    "tokenizers": "Подпапки токенизаторов (tokenizer.json / vocab.json)",
    "dense_overlays": "Оверлеи плотных весов (--native-dense-gguf)",
    "embeddings": "Отдельные GGUF эмбеддингов (--embd-gguf)",
    "ple": "Вторые шарды с таблицей PLE (--ple-gguf)",
    "mtp": "Подпапки драфтеров MTP (--mtp)",
    "dflash2": "Паки драфтера DFlash2 (*.pack)",
    "profiles": "Профили маршрутизации экспертов (*.bin)",
    "vision": "Файлы vision mmproj*.gguf (--vision)",
}


def clean_model_id(name: str) -> str:
    base = re.sub(r"-\d{5}-of-\d{5}$", "", name, flags=re.IGNORECASE)
    base = re.sub(r"\.gguf$", "", base, flags=re.IGNORECASE)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", base).strip("-.").lower()
    return slug or "strata-local"


def is_pack_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "index.txt").is_file()
        or (path / "native_experts.txt").is_file()
        or (path / "dense.bin").is_file()
    )


def is_tokenizer_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "tokenizer.json").is_file() or (path / "vocab.json").is_file()
    )


def is_mtp_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return any(p.is_file() for p in path.iterdir())
    except OSError:
        return False


@dataclass
class ModelLibrary:
    root: Path
    items: dict[str, list[Path]] = field(default_factory=dict)
    missing_dirs: list[str] = field(default_factory=list)
    ignored_root_files: list[str] = field(default_factory=list)

    def get(self, category: str) -> list[Path]:
        return self.items.get(category, [])

    def summary_text(self) -> str:
        parts = []
        for cat in CATEGORY_NAMES:
            cnt = len(self.get(cat))
            if cnt:
                parts.append(f"{cat}: {cnt}")
        if parts:
            return " · ".join(parts)
        return tr("lib.empty_summary")


def ensure_library_dirs(root: str | Path) -> list[Path]:
    base = Path(root).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for cat in CATEGORY_NAMES:
        d = base / cat
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            created.append(d)
    return created


def scan_library(root: str | Path) -> ModelLibrary:
    base = Path(root).expanduser().resolve()
    lib = ModelLibrary(root=base, items={cat: [] for cat in CATEGORY_NAMES})
    if not base.is_dir():
        lib.missing_dirs = list(CATEGORY_NAMES)
        return lib

    # Note loose files directly inside root without loading them
    try:
        for entry in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file():
                low = entry.suffix.lower()
                if low in (".gguf", ".safetensors", ".bin", ".pt"):
                    lib.ignored_root_files.append(entry.name)
    except OSError:
        pass

    file_exts = {
        "checkpoints": (".gguf",),
        "dense_overlays": (".gguf",),
        "embeddings": (".gguf",),
        "ple": (".gguf",),
        "dflash2": (".pack",),
        "profiles": (".bin",),
        "vision": (".gguf",),
    }

    dir_checks = {
        "packs": is_pack_dir,
        "tokenizers": is_tokenizer_dir,
        "mtp": is_mtp_dir,
    }

    for cat in CATEGORY_NAMES:
        d = base / cat
        if not d.is_dir():
            lib.missing_dirs.append(cat)
            continue
        found: list[Path] = []
        try:
            entries = sorted(d.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            entries = []
        if cat in file_exts:
            exts = file_exts[cat]
            for entry in entries:
                if entry.is_file() and entry.suffix.lower() in exts:
                    found.append(entry)
        elif cat in dir_checks:
            pred = dir_checks[cat]
            for entry in entries:
                if pred(entry):
                    found.append(entry)
        lib.items[cat] = found

    return lib


def to_stored_path(raw_path: str, models_dir: str) -> str:
    """Convert path inside models_dir to a portable POSIX relative path."""
    raw = (raw_path or "").strip()
    if not raw or not (models_dir or "").strip():
        return raw
    try:
        p = Path(raw)
        root = Path(models_dir).expanduser().resolve()
        if not p.is_absolute():
            return raw.replace("\\", "/")
        rel = p.resolve().relative_to(root)
        return rel.as_posix()
    except (ValueError, OSError):
        return raw


def resolve_stored_path(stored: str, models_dir: str) -> str:
    """Resolve a stored relative path against models_dir (or keep absolute)."""
    val = (stored or "").strip()
    if not val:
        return ""
    p = Path(val)
    if p.is_absolute():
        return str(p)
    if (models_dir or "").strip():
        return str((Path(models_dir).expanduser() / p))
    return val
