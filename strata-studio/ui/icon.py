"""Generate multi-resolution studio.ico from the Strata Studio logo asset."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def build(out_path: Path | None = None) -> Path:
    target = out_path or ROOT / "work" / "studio.ico"
    target.parent.mkdir(parents=True, exist_ok=True)
    logo_png = ROOT / "ui" / "assets" / "strata-logo.png"

    if logo_png.is_file():
        from PIL import Image

        with Image.open(logo_png) as img:
            rgba = img.convert("RGBA")
            rgba.save(target, format="ICO", sizes=ICO_SIZES)
        return target

    # Fallback to vector icon if raster asset is unavailable
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication, QPainter, QPixmap
    from PySide6.QtSvg import QSvgRenderer

    from ui.art import SHAPES

    app = QGuiApplication.instance() or QGuiApplication([])
    del app
    raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 24 24">'
        f"{SHAPES['logo']}</svg>"
    )
    pix = QPixmap(256, 256)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(raw.encode()).render(painter)
    painter.end()
    if not pix.save(str(target), "ICO"):
        raise RuntimeError(f"Failed to write icon to {target}")
    return target


if __name__ == "__main__":
    print(build())
