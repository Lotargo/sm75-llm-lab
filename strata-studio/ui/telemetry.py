"""Shared Basalt-style high-density telemetry widgets for Strata Studio and Strata Forge.

Pure QPainter vector rendering (zero heavy bitmaps, minimal VRAM footprint) driven
by the active Strata theme palette from ui.art.
"""
# Yes, I know this design looks like Basalt. So what?!

from __future__ import annotations

import math
from typing import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ui.art import font_families, heat_ramp, palette

_NICE_STEPS = (
    10,
    20,
    50,
    100,
    120,
    150,
    160,
    200,
    250,
    300,
    400,
    500,
    600,
    800,
    1000,
    1200,
    1500,
    2000,
    3000,
    4000,
    5000,
    8000,
    10000,
    16000,
    20000,
    32000,
    50000,
)


def nice_ceiling(value: float, floor: float = 40.0) -> float:
    target = max(floor, value * 1.15)
    for step in _NICE_STEPS:
        if step >= target:
            return float(step)
    return float(math.ceil(target / 10000.0) * 10000)


def fmt_tick(v: float) -> str:
    if v >= 1_000_000:
        x = v / 1_000_000.0
        return f"{x:.0f}M" if x >= 10 or abs(x - round(x)) < 0.05 else f"{x:.1f}M"
    if v >= 1000:
        x = v / 1000.0
        return f"{x:.0f}k" if abs(x - round(x)) < 0.05 else f"{x:.1f}k"
    return str(int(round(v)))


def fmt_compact(n: float | int | None) -> str:
    if n is None:
        return "-"
    v = float(n)
    if v >= 1_000_000:
        return f"{v / 1_000_000.0:.1f}M"
    if v >= 100_000:
        return f"{int(round(v / 1000.0))}K"
    if v >= 1000:
        return f"{v / 1000.0:.1f}k"
    return str(int(round(v)))


def fmt_spaced_int(n: int | float | None) -> str:
    if n is None:
        return "-"
    return f"{int(round(n)):,}".replace(",", " ")


def fmt_dur(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return "-"
    if seconds < 1.0:
        return f"{seconds:.2f} s"
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    mins = seconds / 60.0
    if mins < 60.0:
        return f"{int(round(mins))} min"
    return f"{mins / 60.0:.1f} h"


def heat_color(t: float, theme_name: str = "minimal") -> QColor:
    """Piecewise-linear interpolation along the active theme's 6-stop heat ramp."""
    t = max(0.0, min(1.0, float(t)))
    stops = heat_ramp(theme_name)
    for idx in range(1, len(stops)):
        pos_b, col_b = stops[idx]
        if t <= pos_b:
            pos_a, col_a = stops[idx - 1]
            span = max(1e-6, pos_b - pos_a)
            f = (t - pos_a) / span
            return QColor(
                int(round(col_a[0] + (col_b[0] - col_a[0]) * f)),
                int(round(col_a[1] + (col_b[1] - col_a[1]) * f)),
                int(round(col_a[2] + (col_b[2] - col_a[2]) * f)),
            )
    col = stops[-1][1]
    return QColor(col[0], col[1], col[2])


def _mono_font(px: int, bold: bool = False) -> QFont:
    _, mono = font_families()
    f = QFont(mono)
    f.setPixelSize(px)
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


class SparklineWidget(QWidget):
    """Basalt-style area sparkline with single nice-step top tick, baseline, and hover crosshair."""

    def __init__(
        self,
        *,
        theme_name: str = "minimal",
        color_role: str = "hero_hot",
        capacity: int = 60,
        floor_max: float = 40.0,
        show_tick: bool = True,
        show_baseline_ticks: bool = False,
        unit: str = "tok/s",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._theme = theme_name
        self._color_role = color_role
        self._capacity = max(8, capacity)
        self._floor_max = floor_max
        self._show_tick = show_tick
        self._show_baseline_ticks = show_baseline_ticks
        self._unit = unit
        self._values: list[float | None] = [None] * self._capacity
        self._shown_hint: float = 0.0
        self._hover_idx: int | None = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(42 if not show_tick else 72)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        self.update()

    def set_unit(self, unit: str) -> None:
        self._unit = unit
        self.update()

    def set_series(self, values: Sequence[float | None], shown_hint: float = 0.0) -> None:
        padded: list[float | None] = [
            float(v) if (v is not None and math.isfinite(float(v))) else None
            for v in list(values)[-self._capacity :]
        ]
        while len(padded) < self._capacity:
            padded.insert(0, None)
        self._values = padded
        self._shown_hint = max(0.0, float(shown_hint or 0.0))
        self.update()

    def push(self, value: float | None, shown_hint: float = 0.0) -> None:
        v = float(value) if (value is not None and math.isfinite(float(value))) else None
        self._values.append(v)
        if len(self._values) > self._capacity:
            self._values = self._values[-self._capacity :]
        if shown_hint > 0:
            self._shown_hint = float(shown_hint)
        self.update()

    def clear(self) -> None:
        self._values = [None] * self._capacity
        self._shown_hint = 0.0
        self._hover_idx = None
        self.update()

    def current_max(self) -> float:
        finite = [v for v in self._values if v is not None]
        peak = max([self._shown_hint, *finite]) if finite else self._shown_hint
        return nice_ceiling(peak, floor=self._floor_max)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        right_pad = 36.0 if self._show_tick else 2.0
        plot_w = max(1.0, self.width() - right_pad - 2.0)
        rel = (event.position().x() - 1.0) / plot_w
        if 0.0 <= rel <= 1.0:
            idx = int(round(rel * (self._capacity - 1)))
            self._hover_idx = max(0, min(self._capacity - 1, idx))
        else:
            self._hover_idx = None
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover_idx = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = palette(self._theme)

        w = float(self.width())
        h = float(self.height())
        right_pad = 36.0 if self._show_tick else 2.0
        top_pad = 14.0 if self._hover_idx is not None else 4.0
        bot_pad = 8.0 if self._show_baseline_ticks else 2.0
        plot_x = 1.0
        plot_w = max(8.0, w - right_pad - plot_x)
        plot_y = top_pad
        plot_h = max(8.0, h - top_pad - bot_pad)
        base_y = plot_y + plot_h

        # Hairline baseline
        base_col = QColor(t["line"])
        p.setPen(QPen(base_col, 1.0))
        p.drawLine(QPointF(plot_x, base_y), QPointF(plot_x + plot_w, base_y))

        # Optional subtle bottom ticks (like Basalt's 60s slot strip)
        if self._show_baseline_ticks:
            tick_col = QColor(t["line_strong"])
            tick_col.setAlpha(135)
            p.setPen(QPen(tick_col, 1.0))
            step = max(1, self._capacity // 30)
            for i in range(0, self._capacity, step):
                tx = plot_x + (i / max(1, self._capacity - 1)) * plot_w
                val = self._values[i]
                th = 4.5 if (val is not None and val > 0) else 2.0
                p.drawLine(QPointF(tx, base_y + 2.0), QPointF(tx, base_y + 2.0 + th))

        y_max = self.current_max()
        line_col = QColor(t.get(self._color_role, t["hero_hot"]))

        # Build contiguous polyline segments
        segments: list[list[QPointF]] = []
        cur: list[QPointF] = []
        n = len(self._values)
        for i, val in enumerate(self._values):
            if val is None:
                if cur:
                    segments.append(cur)
                    cur = []
                continue
            x = plot_x + (i / max(1, n - 1)) * plot_w
            frac = max(0.0, min(1.0, val / max(1e-6, y_max)))
            y = base_y - frac * (plot_h - 2.0) - 1.0
            cur.append(QPointF(x, y))
        if cur:
            segments.append(cur)

        for seg in segments:
            if len(seg) == 1:
                pt = seg[0]
                seg = [pt, QPointF(pt.x() + 0.8, pt.y())]

            # Soft vertical area gradient fill
            area_path = QPainterPath()
            area_path.moveTo(seg[0].x(), base_y)
            for pt in seg:
                area_path.lineTo(pt)
            area_path.lineTo(seg[-1].x(), base_y)
            area_path.closeSubpath()

            grad = QLinearGradient(0, plot_y, 0, base_y)
            is_secondary = self._color_role == "chart_secondary"
            c_top = QColor(line_col)
            c_top.setAlpha((22 if is_secondary else 68) if t["is_dark"] == "1" else (18 if is_secondary else 48))
            c_bot = QColor(line_col)
            c_bot.setAlpha(3 if is_secondary else 6)
            grad.setColorAt(0.0, c_top)
            grad.setColorAt(1.0, c_bot)
            p.fillPath(area_path, grad)

            # Crisp stroke
            line_path = QPainterPath(seg[0])
            for pt in seg[1:]:
                line_path.lineTo(pt)
            pen = QPen(line_col, 1.55)
            pen.setJoinStyle(Qt.RoundJoin)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawPath(line_path)

        # Single top-right axis tick
        if self._show_tick:
            p.setFont(_mono_font(10))
            p.setPen(QColor(t["muted"]))
            tick_rect = QRectF(plot_x + plot_w + 4.0, plot_y - 2.0, right_pad - 5.0, 14.0)
            p.drawText(tick_rect, Qt.AlignRight | Qt.AlignTop, fmt_tick(y_max))

        # Hover crosshair & readout
        if self._hover_idx is not None and 0 <= self._hover_idx < n:
            hi = self._hover_idx
            hx = plot_x + (hi / max(1, n - 1)) * plot_w
            hv = self._values[hi]
            guide_col = QColor(t["muted"])
            guide_col.setAlpha(150)
            p.setPen(QPen(guide_col, 1.0))
            p.drawLine(QPointF(hx, plot_y), QPointF(hx, base_y))

            ago = n - 1 - hi
            if hv is not None:
                frac = max(0.0, min(1.0, hv / max(1e-6, y_max)))
                hy = base_y - frac * (plot_h - 2.0) - 1.0
                p.setBrush(line_col)
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPointF(hx, hy), 3.2, 3.2)
                lbl = f"{hv:.1f} {self._unit}" if hv < 1000 else f"{fmt_spaced_int(hv)} {self._unit}"
                if ago > 0:
                    lbl += f" · -{ago}s"
            else:
                lbl = f"-{ago}s" if ago > 0 else "-"

            p.setFont(_mono_font(10))
            p.setPen(QColor(t["bright"]))
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(lbl) + 6
            tx = hx + 6.0 if (hx + tw + 8.0 < plot_x + plot_w) else max(plot_x, hx - tw - 4.0)
            p.drawText(QRectF(tx, 0.0, tw, 13.0), Qt.AlignLeft | Qt.AlignVCenter, lbl)

        p.end()


class HexMapWidget(QWidget):
    """Basalt-style hexagonal honeycomb activity / quantization map.

    Each cell holds (tier, heat, tooltip):
      tier 0 = primary/VRAM (filled soft neutral base)
      tier 1 = secondary/peer (tinted peer color)
      tier 2 = RAM/low-priority (hollow charcoal outline)
      tier 3 = warn/fallback (warm warning accent)
      heat   = 0.0..1.0 mapped along the active theme's heat ramp
    """

    def __init__(
        self,
        *,
        theme_name: str = "minimal",
        cols: int = 18,
        rows: int = 8,
        compact: bool = False,
        align_left: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._theme = theme_name
        self._cols = max(2, cols)
        self._rows = max(1, rows)
        self._compact = compact
        self._align_left = align_left
        total = self._cols * self._rows
        self._tiers: list[int] = [0] * total
        self._heats: list[float] = [0.0] * total
        self._tips: list[str] = [""] * total
        self._centers: list[tuple[float, float, float]] = []
        self._hover_cell: int = -1
        self.setMouseTracking(not compact)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(26 if compact else 92)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        self.update()

    def set_grid(
        self,
        cols: int,
        rows: int,
        tiers: Sequence[int],
        heats: Sequence[float],
        tips: Sequence[str] | None = None,
    ) -> None:
        self._cols = max(2, int(cols))
        self._rows = max(1, int(rows))
        total = self._cols * self._rows
        self._tiers = [int(tiers[i]) if i < len(tiers) else 2 for i in range(total)]
        self._heats = [max(0.0, min(1.0, float(heats[i]))) if i < len(heats) else 0.0 for i in range(total)]
        self._tips = [str(tips[i]) if (tips is not None and i < len(tips)) else "" for i in range(total)]
        self.update()

    def set_idle_pattern(self, vram_ratio: float = 0.72) -> None:
        total = self._cols * self._rows
        tiers: list[int] = []
        heats: list[float] = []
        vram_cut = int(round(total * max(0.0, min(1.0, vram_ratio))))
        for i in range(total):
            tiers.append(0 if i < vram_cut else 2)
            heats.append(0.0)
        self._tiers = tiers
        self._heats = heats
        self._tips = [""] * total
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._compact or not self._centers:
            return
        mx, my = event.position().x(), event.position().y()
        best = -1
        best_d2 = 1e12
        for idx, (cx, cy, rad) in enumerate(self._centers):
            d2 = (mx - cx) ** 2 + (my - cy) ** 2
            if d2 <= (rad * 0.95) ** 2 and d2 < best_d2:
                best = idx
                best_d2 = d2
        if best != self._hover_cell:
            self._hover_cell = best
            if best >= 0 and best < len(self._tips) and self._tips[best]:
                QToolTip.showText(event.globalPosition().toPoint(), self._tips[best], self)
            else:
                QToolTip.hideText()
            self.update()

    def leaveEvent(self, event) -> None:
        if self._hover_cell != -1:
            self._hover_cell = -1
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = palette(self._theme)

        w = float(self.width())
        h = float(self.height())
        if w < 12 or h < 10:
            p.end()
            return

        cols = self._cols
        rows = self._rows
        sqrt3 = math.sqrt(3.0)
        gap = 1.4 if self._compact else 2.2

        # Pointy-top hex geometry fitted tightly into (w, h)
        # Total width = (cols + 0.5) * (sqrt3 * R + gap)
        # Total height = (1.5 * rows + 0.5) * R + rows * gap * 0.85
        r_w = (w - 4.0) / ((cols + 0.5) * sqrt3 + cols * (gap / 5.0))
        r_h = (h - 4.0) / (1.5 * rows + 0.5)
        R = max(2.2, min(r_w, r_h))
        dx = sqrt3 * R
        dy = 1.5 * R
        r_draw = max(1.6, R - gap * 0.55)

        total_w = cols * dx + (dx * 0.5 if rows > 1 else 0.0)
        total_h = (rows - 1) * dy + 2.0 * R
        ox = (2.0 if self._align_left else max(2.0, (w - total_w) * 0.5)) + dx * 0.5
        oy = max(2.0, (h - total_h) * 0.5) + R

        c_vram = QColor(t["tier_vram"])
        c_peer = QColor(t["tier_peer"])
        c_ram_fill = QColor(t["subsurface"])
        c_ram_stroke = QColor(t["tier_ram"])
        c_warn = QColor(t["tier_warn"])
        is_dark = t["is_dark"] == "1"

        self._centers = []
        total = cols * rows
        for idx in range(total):
            r = idx // cols
            c = idx % cols
            cx = ox + c * dx + (dx * 0.5 if (r & 1) else 0.0)
            cy = oy + r * dy
            self._centers.append((cx, cy, r_draw))

            poly = QPolygonF()
            for k in range(6):
                ang = math.pi / 3.0 * k - math.pi / 2.0
                poly.append(QPointF(cx + math.cos(ang) * r_draw, cy + math.sin(ang) * r_draw))

            tier = self._tiers[idx] if idx < len(self._tiers) else 2
            heat = self._heats[idx] if idx < len(self._heats) else 0.0

            if heat > 0.04:
                fill_col = heat_color(0.18 + 0.82 * heat, self._theme)
                if not is_dark:
                    fill_col.setAlpha(int(120 + 135 * heat))
                else:
                    fill_col.setAlpha(int(155 + 100 * heat))
                stroke_col = QColor(fill_col).lighter(128) if heat > 0.72 else Qt.transparent
                pen = QPen(stroke_col, 0.9) if stroke_col != Qt.transparent else Qt.NoPen
                p.setBrush(QBrush(fill_col))
                p.setPen(pen)
            else:
                if tier == 0:
                    col = QColor(c_vram)
                    col.setAlpha(58 if is_dark else 85)
                    p.setBrush(QBrush(col))
                    p.setPen(Qt.NoPen)
                elif tier == 1:
                    col = QColor(c_peer)
                    col.setAlpha(90 if is_dark else 110)
                    p.setBrush(QBrush(col))
                    p.setPen(Qt.NoPen)
                elif tier == 3:
                    col = QColor(c_warn)
                    col.setAlpha(125)
                    p.setBrush(QBrush(col))
                    p.setPen(Qt.NoPen)
                else:
                    p.setBrush(QBrush(c_ram_fill))
                    p.setPen(QPen(c_ram_stroke, 0.85))

            p.drawPolygon(poly)

            if idx == self._hover_cell:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(t["bright"]), 1.3))
                p.drawPolygon(poly)

        p.end()


class HexSwatchWidget(QWidget):
    """Crisp 9x10px hexagon legend swatch (filled or hollow outlined), independent of font glyphs."""

    def __init__(
        self,
        *,
        theme_name: str = "minimal",
        color_role: str = "tier_vram",
        hollow: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._theme = theme_name
        self._color_role = color_role
        self._hollow = hollow
        self.setFixedSize(10, 11)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = palette(self._theme)
        cx, cy, r = self.width() * 0.5, self.height() * 0.5, 4.4
        poly = QPolygonF()
        for k in range(6):
            ang = math.pi / 3.0 * k - math.pi / 2.0
            poly.append(QPointF(cx + math.cos(ang) * r, cy + math.sin(ang) * r))
        col = QColor(t.get(self._color_role, self._color_role))
        if self._hollow:
            p.setBrush(QBrush(QColor(t["subsurface"])))
            p.setPen(QPen(col, 1.15))
        else:
            p.setBrush(QBrush(col))
            p.setPen(Qt.NoPen)
        p.drawPolygon(poly)
        p.end()


class SegmentedBarWidget(QWidget):
    """Basalt-style 6px rounded horizontal stacked bar (.sbar)."""

    def __init__(self, *, theme_name: str = "minimal", height_px: int = 6, parent: QWidget | None = None):
        super().__init__(parent)
        self._theme = theme_name
        self._segments: list[tuple[float, str, str]] = []  # (fraction, color_hex_or_role, tooltip)
        self.setFixedHeight(max(4, height_px))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        self.update()

    def set_segments(self, segments: Sequence[tuple[float, str, str]]) -> None:
        self._segments = [(max(0.0, float(f)), str(c), str(tip)) for f, c, tip in segments if f > 0]
        tips = [tip for _, _, tip in self._segments if tip]
        if tips:
            self.setToolTip(" · ".join(tips))
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = palette(self._theme)
        w = float(self.width())
        h = float(self.height())
        rad = h * 0.5

        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), rad, rad)
        p.setClipPath(clip)
        p.fillRect(QRectF(0, 0, w, h), QColor(t["progress_bg"]))

        x = 0.0
        total = sum(f for f, _, _ in self._segments)
        scale = 1.0 if total <= 1.0 else (1.0 / total)
        for frac, col_spec, _ in self._segments:
            seg_w = frac * scale * w
            if seg_w < 1.0:
                continue
            hex_col = t.get(col_spec, col_spec)
            p.fillRect(QRectF(x, 0, seg_w, h), QColor(hex_col))
            x += seg_w
        p.end()


class MiniHistogramWidget(QWidget):
    """Basalt-style vertical mini bar histogram (.pos) for draft acceptance or layer profile."""

    def __init__(self, *, theme_name: str = "minimal", bars: int = 10, parent: QWidget | None = None):
        super().__init__(parent)
        self._theme = theme_name
        self._bars = max(4, bars)
        self._values: list[float] = [0.0] * self._bars
        self._highlight_last = False
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        self.update()

    def set_values(self, values: Sequence[float], highlight_last: bool = False) -> None:
        vals = [max(0.0, min(1.0, float(v))) for v in values]
        if not vals:
            vals = [0.0] * self._bars
        self._values = vals
        self._highlight_last = highlight_last
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = palette(self._theme)
        w = float(self.width())
        h = float(self.height())
        n = max(1, len(self._values))
        gap = 3.0 if n <= 16 else 1.5
        bar_w = max(2.0, (w - gap * (n - 1)) / n)
        base_col = QColor(t["secondary"])
        base_col.setAlpha(185)
        hot_col = QColor(t["hero_hot"])
        empty_col = QColor(t["progress_bg"])

        for i, v in enumerate(self._values):
            x = i * (bar_w + gap)
            bh = max(2.0, v * (h - 2.0)) if v > 0 else 2.0
            y = h - bh
            if v <= 0:
                col = empty_col
            elif self._highlight_last and i == n - 1:
                col = hot_col
            else:
                col = base_col
            path = QPainterPath()
            r = min(2.0, bar_w * 0.4)
            path.addRoundedRect(QRectF(x, y, bar_w, bh), r, r)
            p.fillPath(path, col)
        p.end()


class MetricKVList(QWidget):
    """Dense Basalt .kv.sm key-value list: left muted sans label, right tabular-mono value."""

    def __init__(self, keys: Sequence[tuple[str, str]], parent: QWidget | None = None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self._key_labels: dict[str, QLabel] = {}
        self._val_labels: dict[str, QLabel] = {}
        for row_id, label_text in keys:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            kl = QLabel(label_text)
            kl.setObjectName("kvKey")
            kl.setTextFormat(Qt.PlainText)
            vl = QLabel("-")
            vl.setObjectName("kvVal")
            vl.setTextFormat(Qt.PlainText)
            vl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(kl, 1)
            row.addWidget(vl, 0)
            lay.addLayout(row)
            self._key_labels[row_id] = kl
            self._val_labels[row_id] = vl

    def set_label(self, row_id: str, text: str) -> None:
        lbl = self._key_labels.get(row_id)
        if lbl is not None:
            lbl.setText(text)

    def set_value(self, row_id: str, text: str, style: str = "kvVal") -> None:
        lbl = self._val_labels.get(row_id)
        if lbl is None:
            return
        if lbl.text() != text:
            lbl.setText(text)
        if lbl.objectName() != style:
            lbl.setObjectName(style)
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)


class ConsoleFooterBar(QFrame):
    """Basalt-style single-line footer with ultra-thin top progress rail, live ticker, and totals."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("consoleFooter")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(2)
        self.progress.setStyleSheet("QProgressBar { min-height: 2px; max-height: 2px; border-radius: 0px; }")
        outer.addWidget(self.progress)

        row_wrap = QWidget()
        row = QHBoxLayout(row_wrap)
        row.setContentsMargins(16, 5, 16, 5)
        row.setSpacing(12)

        self.ticker = QLabel("")
        self.ticker.setObjectName("footerTicker")
        self.ticker.setTextFormat(Qt.PlainText)
        self.ticker.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.ticker, 1)

        self.totals = QLabel("")
        self.totals.setObjectName("footerTotals")
        self.totals.setTextFormat(Qt.PlainText)
        self.totals.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.totals, 0)

        self.extra_layout = QHBoxLayout()
        self.extra_layout.setContentsMargins(0, 0, 0, 0)
        self.extra_layout.setSpacing(6)
        row.addLayout(self.extra_layout, 0)

        outer.addWidget(row_wrap)

    def set_ticker(self, text: str) -> None:
        if self.ticker.text() != text:
            self.ticker.setText(text)

    def set_totals(self, text: str) -> None:
        if self.totals.text() != text:
            self.totals.setText(text)
