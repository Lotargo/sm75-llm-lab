"""Subprocess entry point running Strata serve.server inside the portable exe."""

from __future__ import annotations

import sys
from pathlib import Path

from core.config import bundled_terminal_dir


def run_serve_worker(argv: list[str]) -> int:
    term_dir = bundled_terminal_dir()
    if term_dir is None:
        print(
            "Ошибка: не найдены модули Strata serve (vendor/strata-terminal/serve/server.py).",
            file=sys.stderr,
            flush=True,
        )
        return 2

    for p in (term_dir / "tools", term_dir):
        p_str = str(p)
        if p.is_dir() and p_str not in sys.path:
            sys.path.insert(0, p_str)

    # Ensure relative imports and Windows console UTF-8 safety
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    from serve import server as strata_server

    saved_argv = sys.argv
    try:
        sys.argv = ["serve.server"] + argv
        strata_server.main()
        return 0
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    finally:
        sys.argv = saved_argv
