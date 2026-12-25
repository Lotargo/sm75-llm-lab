"""Top-level CLI launcher for Strata Forge (used directly and as PyInstaller entrypoint)."""

from __future__ import annotations

import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)

from gguf_forge.cli import entrypoint

if __name__ == "__main__":
    entrypoint()
