"""Strata Studio: portable desktop GUI & API hub for Strata."""

from __future__ import annotations

import sys

if __name__ == "__main__" and sys.argv[1:2] == ["--serve-worker"]:
    from core.serve_worker import run_serve_worker

    sys.exit(run_serve_worker(sys.argv[2:]))

import math
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

import psutil
from PySide6.QtCore import QPointF, QProcess, QRect, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QGuiApplication,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.config import (
    DEFAULT_UI_THEME,
    LaunchConfig,
    app_root,
    build_serve_config,
    build_server_cli_args,
    bundled_terminal_dir,
    default_engine_exe,
    default_models_dir,
    format_command_preview,
    list_profiles,
    load_json,
    load_last_state,
    load_ui_language,
    load_ui_theme,
    profiles_dir,
    resolve_engine_exe,
    resolve_models_dir,
    save_json,
    save_last_state,
    save_profile,
    save_ui_language,
    save_ui_theme,
    validate_config,
)
from core.i18n import (
    LANGUAGE_LABELS,
    VALID_UI_LANGUAGES,
    category_description,
    set_lang,
    theme_label,
    theme_short,
    theme_tip,
    tr,
)
from core.models import (
    CATEGORY_NAMES,
    ModelLibrary,
    clean_model_id,
    ensure_library_dirs,
    scan_library,
    to_stored_path,
)
from core.snippets import (
    SNIPPET_BUILDERS,
    base_root_url,
    effective_model_id,
    openai_base_url,
    write_opencode_config,
)
from core.telemetry_poller import fetch_server_snapshot, probe_local_hardware
from ui.art import (
    THEME_ORDER,
    build_stylesheet,
    clear_theme_pixmap_cache,
    font_families,
    icon,
    load_fonts,
    logo_icon,
    logo_pixmap,
    magi_asset_pixmap,
    palette,
    set_windows_titlebar_theme,
    theme_asset_pixmap,
)
from ui.studio_console import StudioConsoleView
from ui.telemetry import ConsoleFooterBar


def box(host=None, row: bool = False, gap: int = 10, pad: int = 0):
    b = (QHBoxLayout if row else QVBoxLayout)(host)
    b.setContentsMargins(pad, pad, pad, pad)
    b.setSpacing(gap)
    return b


def label(text: str = "", style: str = "", wrap: bool = False) -> QLabel:
    a = QLabel(text)
    a.setTextFormat(Qt.PlainText)
    a.setObjectName(style)
    a.setWordWrap(wrap)
    return a


def frame(kind: str = "card") -> QFrame:
    f = QFrame()
    f.setObjectName(kind)
    return f


class HardwarePlate(QFrame):
    """QFrame that renders a 3D Blender Cycles orthographic hardware plate in MAGI / EVA-01 themes."""

    def __init__(self, kind: str, plate_asset: str):
        super().__init__()
        self.setObjectName(kind)
        self._folder = ""
        self._plate_asset = plate_asset
        self._glow_color: QColor | None = None
        self._glow_level = 0.0

    def set_hardware_plate(self, folder: str, asset: str = "") -> None:
        self._folder = folder
        if asset:
            self._plate_asset = asset
        self.update()

    def set_glow(self, color: QColor | None, level: float = 0.0) -> None:
        self._glow_color = color
        self._glow_level = max(0.0, min(1.0, level))
        self.update()

    def paintEvent(self, event):
        if self._folder:
            pix = theme_asset_pixmap(self._folder, self._plate_asset)
            if not pix.isNull():
                p = QPainter(self)
                p.setRenderHint(QPainter.SmoothPixmapTransform, True)
                p.drawPixmap(self.rect(), pix)
                # Subtle live energy shimmer along the bottom bevel in EVA-01 mode
                if self._glow_color is not None and self._glow_level > 0.01:
                    r = self.rect()
                    alpha = int(38 + 95 * self._glow_level)
                    c = QColor(self._glow_color)
                    c.setAlpha(alpha)
                    grad = QLinearGradient(0, r.bottom() - 2, r.width(), r.bottom() - 2)
                    grad.setColorAt(0.0, QColor(c.red(), c.green(), c.blue(), 0))
                    grad.setColorAt(0.28, c)
                    grad.setColorAt(0.72, c)
                    grad.setColorAt(1.0, QColor(c.red(), c.green(), c.blue(), 0))
                    p.fillRect(QRect(6, r.bottom() - 2, max(0, r.width() - 12), 2), grad)
                p.end()
                return
        super().paintEvent(event)


class EvaVisorWidget(QWidget):
    """Decorative EVA-01 visor insert with live glowing/flickering eyes and sync waveform."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._phase = 0.0
        self._glow = 0.75
        self._flicker = 1.0
        self._compact = False
        self._running = False
        self.setFixedHeight(32)
        self.setFixedWidth(324)
        self.setVisible(False)
        self.setToolTip(tr("visor.eva01_tip"))

    def set_compact(self, compact: bool) -> None:
        if self._compact == compact:
            return
        self._compact = compact
        self.setFixedWidth(164 if compact else 324)
        self.update()

    def set_running(self, running: bool) -> None:
        self._running = running
        self.update()

    def set_animation(self, phase: float, glow: float, flicker: float) -> None:
        self._phase = phase
        self._glow = glow
        self._flicker = flicker
        if self.isVisible():
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)

        w, h = self.width(), self.height()
        visor_w = w if self._compact else 164
        visor_rect = QRectF(1, 1, visor_w - 2, h - 2)

        # 1. Recessed EVA-01 eyes visor bay
        p.fillRect(visor_rect, QColor(7, 5, 11))
        pix = theme_asset_pixmap("eva01", "eva01-visor.png")
        if not pix.isNull():
            p.drawPixmap(visor_rect.toRect(), pix)

        # Live pulsing & flickering bio-green ocular glow over both eyes
        eye_intensity = max(0.25, min(1.0, (0.45 + 0.55 * self._glow) * self._flicker))
        eye_color = QColor(255, 58, 86) if self._running else QColor(114, 255, 54)
        p.setCompositionMode(QPainter.CompositionMode_Screen)
        for ex_ratio in (0.435, 0.568):
            cx = visor_rect.left() + visor_rect.width() * ex_ratio
            cy = visor_rect.top() + visor_rect.height() * 0.52
            rad = 15.0 + 11.0 * eye_intensity
            rg = QRadialGradient(QPointF(cx, cy), rad)
            c0 = QColor(eye_color)
            c0.setAlpha(int(135 * eye_intensity))
            c1 = QColor(eye_color)
            c1.setAlpha(0)
            rg.setColorAt(0.0, c0)
            rg.setColorAt(1.0, c1)
            p.setBrush(rg)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(cx, cy), rad, rad * 0.65)

        # Animated horizontal optical flare beam across the visor
        fy = visor_rect.top() + visor_rect.height() * 0.51
        fg = QLinearGradient(visor_rect.left(), fy, visor_rect.right(), fy)
        fc = QColor(eye_color)
        fc.setAlpha(int(110 * eye_intensity))
        fg.setColorAt(0.0, QColor(fc.red(), fc.green(), fc.blue(), 0))
        fg.setColorAt(0.5, fc)
        fg.setColorAt(1.0, QColor(fc.red(), fc.green(), fc.blue(), 0))
        p.fillRect(QRectF(visor_rect.left(), fy - 1.0, visor_rect.width(), 2.0), fg)

        # Subtle moving CRT scanline sweep
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        scan_y = visor_rect.top() + ((self._phase * 14.0) % max(1.0, visor_rect.height()))
        p.fillRect(
            QRectF(visor_rect.left() + 1, scan_y, visor_rect.width() - 2, 1.5),
            QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(48 * self._flicker)),
        )

        # Armored purple + glowing green border frame around visor
        border_col = QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(125 + 110 * eye_intensity))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#5C37A3"), 1.0))
        p.drawRoundedRect(visor_rect, 3, 3)
        # Corner accent ticks
        p.setPen(QPen(border_col, 1.5))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top() + 7), QPointF(visor_rect.left(), visor_rect.top()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top()), QPointF(visor_rect.left() + 9, visor_rect.top()))
        p.drawLine(QPointF(visor_rect.right() - 9, visor_rect.bottom()), QPointF(visor_rect.right(), visor_rect.bottom()))
        p.drawLine(QPointF(visor_rect.right(), visor_rect.bottom() - 7), QPointF(visor_rect.right(), visor_rect.bottom()))

        # 2. Live Sync Oscilloscope Telemetry Panel (hidden in narrow compact mode)
        if not self._compact:
            wave_rect = QRectF(visor_w + 6, 1, w - visor_w - 7, h - 2)
            p.fillRect(wave_rect, QColor(9, 6, 16, 232))
            p.setPen(QPen(QColor("#3E276B"), 1.0))
            p.drawRoundedRect(wave_rect, 3, 3)

            # Subtle grid baseline
            mid_y = wave_rect.center().y() + 4.0
            p.setPen(QPen(QColor(107, 255, 46, 35), 1.0, Qt.DotLine))
            p.drawLine(QPointF(wave_rect.left() + 6, mid_y), QPointF(wave_rect.right() - 6, mid_y))

            # Animated EVA-01 harmonic sync wave with luminous glow pass
            path = QPainterPath()
            x0 = wave_rect.left() + 6.0
            span_x = wave_rect.width() - 12.0
            steps = 36
            for i in range(steps + 1):
                u = i / steps
                xx = x0 + u * span_x
                env = math.sin(u * math.pi)
                amp = (6.8 if self._running else 5.2) * env * (0.78 + 0.22 * self._flicker)
                yy = mid_y - amp * (
                    0.65 * math.sin(u * 14.0 - self._phase * 2.6)
                    + 0.35 * math.sin(u * 29.0 + self._phase * 1.9)
                )
                if i == 0:
                    path.moveTo(xx, yy)
                else:
                    path.lineTo(xx, yy)

            glow_pen = QPen(
                QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(70 * eye_intensity)),
                4.2,
            )
            p.setPen(glow_pen)
            p.drawPath(path)
            core_pen = QPen(
                QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(205 + 50 * eye_intensity)),
                1.4,
            )
            p.setPen(core_pen)
            p.drawPath(path)

            # Top tiny label row: UNIT-01 + live flickering LED dot
            _, mono = font_families()
            p.setFont(QFont(mono, 7, QFont.Bold))
            p.setPen(QColor("#FF9229"))
            p.drawText(QRectF(wave_rect.left() + 6, wave_rect.top() + 2, 62, 11), Qt.AlignLeft | Qt.AlignVCenter, "UNIT-01")
            sync_val = 99.2 + 0.6 * self._glow
            p.setPen(QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(185 + 70 * eye_intensity)))
            p.drawText(
                QRectF(wave_rect.left() + 64, wave_rect.top() + 2, wave_rect.width() - 78, 11),
                Qt.AlignRight | Qt.AlignVCenter,
                f"SYNC {sync_val:.1f}%",
            )
            # Flickering status LED dot
            led_c = QColor(eye_color)
            led_c.setAlpha(int(120 + 135 * eye_intensity))
            p.setBrush(led_c)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(wave_rect.right() - 8, wave_rect.top() + 7.5), 2.5, 2.5)

        p.end()


class Eva02HudWidget(QWidget):
    """Decorative EVA-02 quad-eye visor insert with live 12-segment combat power gauge."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._phase = 0.0
        self._glow = 0.75
        self._flicker = 1.0
        self._compact = False
        self._running = False
        self.setFixedHeight(32)
        self.setFixedWidth(336)
        self.setVisible(False)
        self.setToolTip(tr("visor.eva02_tip"))

    def set_compact(self, compact: bool) -> None:
        if self._compact == compact:
            return
        self._compact = compact
        self.setFixedWidth(164 if compact else 336)
        self.update()

    def set_running(self, running: bool) -> None:
        self._running = running
        self.update()

    def set_animation(self, phase: float, glow: float, flicker: float) -> None:
        self._phase = phase
        self._glow = glow
        self._flicker = flicker
        if self.isVisible():
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)

        w, h = self.width(), self.height()
        visor_w = w if self._compact else 164
        visor_rect = QRectF(1, 1, visor_w - 2, h - 2)

        # 1. Recessed EVA-02 4-eye gunmetal visor bay
        p.fillRect(visor_rect, QColor(11, 13, 18))
        pix = theme_asset_pixmap("eva02", "eva02-quad-visor.png")
        if not pix.isNull():
            p.drawPixmap(visor_rect.toRect(), pix)

        # Live pulsing & flickering Canon Optical Emerald-Teal / Beast-Scarlet glow on all 4 eyes
        eye_intensity = max(0.25, min(1.0, (0.45 + 0.55 * self._glow) * self._flicker))
        optic_teal = QColor(28, 232, 181)
        beast_red = QColor(255, 52, 46)
        primary_col = beast_red if self._running else optic_teal

        p.setCompositionMode(QPainter.CompositionMode_Screen)
        quad_eyes = (
            (0.285, 0.37, 0.0),
            (0.305, 0.72, 0.9),
            (0.470, 0.23, 0.4),
            (0.485, 0.61, 1.3),
        )
        for ex_r, ey_r, phase_off in quad_eyes:
            cx = visor_rect.left() + visor_rect.width() * ex_r
            cy = visor_rect.top() + visor_rect.height() * ey_r
            local_pulse = 0.78 + 0.22 * math.sin(self._phase * 2.2 + phase_off)
            lvl = eye_intensity * local_pulse
            rad = 9.0 + 7.5 * lvl
            rg = QRadialGradient(QPointF(cx, cy), rad)
            c0 = QColor(primary_col)
            c0.setAlpha(int(145 * lvl))
            c1 = QColor(primary_col)
            c1.setAlpha(0)
            rg.setColorAt(0.0, c0)
            rg.setColorAt(1.0, c1)
            p.setBrush(rg)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(cx, cy), rad, rad * 0.62)

        # Horizontal optical emerald-teal scanner beam sweeping left-to-right across the quad optics
        scan_x = visor_rect.left() + ((self._phase * 28.0) % max(1.0, visor_rect.width()))
        sg = QLinearGradient(scan_x - 8, 0, scan_x + 8, 0)
        sc = QColor(primary_col.red(), primary_col.green(), primary_col.blue(), int(82 * self._flicker))
        sg.setColorAt(0.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
        sg.setColorAt(0.5, sc)
        sg.setColorAt(1.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
        p.fillRect(QRectF(scan_x - 8, visor_rect.top() + 1, 16, visor_rect.height() - 2), sg)

        # Canon EV-06 scarlet red frame + EV-08 orange & stark white targeting brackets
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#B82028"), 1.0))
        p.drawRoundedRect(visor_rect, 3, 3)

        brk_col = QColor(primary_col.red(), primary_col.green(), primary_col.blue(), int(165 + 88 * eye_intensity))
        p.setPen(QPen(brk_col, 1.5))
        # Top-left & bottom-left brackets (optical emerald-teal / beast red)
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top() + 7), QPointF(visor_rect.left(), visor_rect.top()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top()), QPointF(visor_rect.left() + 8, visor_rect.top()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.bottom() - 7), QPointF(visor_rect.left(), visor_rect.bottom()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.bottom()), QPointF(visor_rect.left() + 8, visor_rect.bottom()))
        # Top-right & bottom-right brackets (crisp stark white accent)
        p.setPen(QPen(QColor(245, 247, 250, int(150 + 95 * eye_intensity)), 1.4))
        p.drawLine(QPointF(visor_rect.right() - 8, visor_rect.top()), QPointF(visor_rect.right(), visor_rect.top()))
        p.drawLine(QPointF(visor_rect.right(), visor_rect.top()), QPointF(visor_rect.right(), visor_rect.top() + 7))
        p.drawLine(QPointF(visor_rect.right() - 8, visor_rect.bottom()), QPointF(visor_rect.right(), visor_rect.bottom()))
        p.drawLine(QPointF(visor_rect.right(), visor_rect.bottom() - 7), QPointF(visor_rect.right(), visor_rect.bottom()))

        # 2. Live 12-Segment Combat Power & Targeting Gauge (distinct from EVA-01 oscilloscope)
        if not self._compact:
            gauge_rect = QRectF(visor_w + 6, 1, w - visor_w - 7, h - 2)
            p.fillRect(gauge_rect, QColor(12, 15, 22, 236))
            p.setPen(QPen(QColor("#8A1E26"), 1.0))
            p.drawRoundedRect(gauge_rect, 3, 3)

            # Top telemetry row: rotating optical crosshair + UNIT-02 + live mode/output readout
            _, mono = font_families()
            p.setFont(QFont(mono, 7, QFont.Bold))
            cx_pip = gauge_rect.left() + 9.0
            cy_pip = gauge_rect.top() + 7.5
            p.setPen(QPen(primary_col, 1.2))
            p.drawEllipse(QPointF(cx_pip, cy_pip), 3.2, 3.2)
            ang = self._phase * 1.4
            dx, dy = math.cos(ang) * 4.4, math.sin(ang) * 4.4
            p.drawLine(QPointF(cx_pip - dx, cy_pip - dy), QPointF(cx_pip + dx, cy_pip + dy))

            p.setPen(QColor("#F5F7FA"))
            p.drawText(
                QRectF(gauge_rect.left() + 16, gauge_rect.top() + 2, 56, 11),
                Qt.AlignLeft | Qt.AlignVCenter,
                "UNIT-02",
            )
            if self._running:
                mode_txt = "BEAST // ON"
                mode_col = beast_red
            else:
                atk_val = 96.2 + 3.4 * self._glow
                mode_txt = f"ATK {atk_val:.1f}%"
                mode_col = QColor("#F78A18")
            p.setPen(QColor(mode_col.red(), mode_col.green(), mode_col.blue(), int(195 + 60 * eye_intensity)))
            p.drawText(
                QRectF(gauge_rect.left() + 70, gauge_rect.top() + 2, gauge_rect.width() - 76, 11),
                Qt.AlignRight | Qt.AlignVCenter,
                mode_txt,
            )

            # 12 angled canon aerospace LED bar segments: Stark White -> EV-08 Orange -> EV-06 Red -> Optical Teal
            seg_count = 12
            pad_x = 7.0
            gap = 2.5
            avail_w = gauge_rect.width() - pad_x * 2 - gap * (seg_count - 1)
            seg_w = max(4.0, avail_w / seg_count)
            seg_y = gauge_rect.top() + 16.5
            seg_h = 10.0

            base_active = 10.2 if self._running else 8.4
            active_f = base_active + 1.8 * self._glow + 0.55 * math.sin(self._phase * 5.2)
            active_n = max(5, min(seg_count, int(round(active_f))))

            for i in range(seg_count):
                sx = gauge_rect.left() + pad_x + i * (seg_w + gap)
                skew = 2.0
                poly = QPainterPath()
                poly.moveTo(sx + skew, seg_y)
                poly.lineTo(sx + seg_w + skew, seg_y)
                poly.lineTo(sx + seg_w, seg_y + seg_h)
                poly.lineTo(sx, seg_y + seg_h)
                poly.closeSubpath()

                if i < active_n:
                    if self._running:
                        seg_col = QColor("#E82C36") if i >= 6 else QColor("#F78A18")
                    else:
                        if i == active_n - 1:
                            seg_col = QColor("#1CE8B5")
                        elif i >= 7:
                            seg_col = QColor("#D8262E")
                        elif i >= 3:
                            seg_col = QColor("#F78A18")
                        else:
                            seg_col = QColor("#F2F5FA")
                    seg_alpha = int((175 + 80 * eye_intensity) if i == active_n - 1 else (200 + 55 * self._flicker))
                    seg_col.setAlpha(max(100, min(255, seg_alpha)))
                    p.fillPath(poly, seg_col)
                else:
                    p.fillPath(poly, QColor(34, 39, 52, 165))

        p.end()


def set_prop(w: QWidget, k: str, v) -> None:
    w.setProperty(k, v)
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def kill_process_tree(pid: int, timeout_s: float = 4.0) -> None:
    if pid <= 0:
        return
    try:
        root = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    children = []
    try:
        children = root.children(recursive=True)
    except psutil.Error:
        pass
    targets = children + [root]
    for proc in targets:
        try:
            proc.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(targets, timeout=timeout_s)
    for proc in alive:
        try:
            proc.kill()
        except psutil.Error:
            pass
    if alive and sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=5,
            )
        except Exception:
            pass


class OptionsDialog(QDialog):
    def __init__(self, parent: "StrataStudio"):
        super().__init__(parent)
        self._studio = parent
        self._initial_theme = parent.theme_name
        self._initial_lang = parent.lang
        self._theme = parent.theme_name
        self._lang = parent.lang
        self._icon_btns: list[tuple[QPushButton, str]] = []
        self._arrows: list[QLabel] = []
        t = palette(self._theme)
        self.setWindowIcon(logo_icon(self._theme))
        self.resize(660, 585)
        self.setMinimumSize(600, 560)

        root = box(self, gap=12, pad=22)

        hdr = box(row=True, gap=10)
        self.logo_lbl = label()
        self.logo_lbl.setPixmap(logo_pixmap(28, self._theme))
        hdr.addWidget(self.logo_lbl)
        self._hdr_lbl = label("", "h")
        hdr.addWidget(self._hdr_lbl)
        hdr.addStretch(1)
        self._badge_lbl = label("", "metaChip")
        hdr.addWidget(self._badge_lbl)
        root.addLayout(hdr)
        root.addWidget(frame("rule"))

        # Language selection with live preview
        self._lang_title = label("", "h2")
        root.addWidget(self._lang_title)
        self.lang_combo = QComboBox()
        for code in VALID_UI_LANGUAGES:
            self.lang_combo.addItem(LANGUAGE_LABELS.get(code, code), code)
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(self._lang)))
        self._attach_arrow(self.lang_combo, t)
        self.lang_combo.currentIndexChanged.connect(self._on_lang_preview)
        root.addWidget(self.lang_combo)
        self._lang_hint = label("", "hint", True)
        root.addWidget(self._lang_hint)

        # Theme selection with live preview
        self._theme_title = label("", "h2")
        root.addWidget(self._theme_title)
        self.theme_combo = QComboBox()
        for key in THEME_ORDER:
            self.theme_combo.addItem(theme_label(key, self._lang), key)
        cur_idx = self.theme_combo.findData(self._theme)
        self.theme_combo.setCurrentIndex(max(0, cur_idx))
        self._attach_arrow(self.theme_combo, t)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_preview)
        root.addWidget(self.theme_combo)
        self._theme_hint = label("", "hint", True)
        root.addWidget(self._theme_hint)

        self._models_title = label("", "h2")
        root.addWidget(self._models_title)
        self.models_dir = QLineEdit(parent.cfg.models_dir)
        models_row, self._models_pick_btn = self._path_row(
            self.models_dir, self.pick_models, "", True, t
        )
        root.addLayout(models_row)
        self._models_hint = label("", "hint", True)
        root.addWidget(self._models_hint)

        self._engine_title = label("", "h2")
        root.addWidget(self._engine_title)
        self.engine = QLineEdit(parent.cfg.engine_exe)
        eng_row, self._engine_pick_btn = self._path_row(
            self.engine, self.pick_engine, "", False, t
        )
        root.addLayout(eng_row)

        info = frame("subcard")
        il = box(info, gap=6, pad=12)
        self._lbl_serve = label("", "hint", True)
        self._lbl_prof = label("", "hint", True)
        self._lbl_serve.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self._lbl_prof.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        il.addWidget(self._lbl_serve)
        il.addWidget(self._lbl_prof)
        root.addWidget(info)

        root.addStretch(1)
        actions = box(row=True, gap=8)
        self._reset_b = QPushButton("")
        self._reset_b.setObjectName("ghost")
        self._reset_b.setCursor(Qt.PointingHandCursor)
        self._reset_b.clicked.connect(self.reset_engine)
        actions.addWidget(self._reset_b)
        actions.addStretch(1)

        self._cancel_b = QPushButton("")
        self._cancel_b.setCursor(Qt.PointingHandCursor)
        self._cancel_b.clicked.connect(self.reject)
        actions.addWidget(self._cancel_b)

        self._save_b = QPushButton("")
        self._save_b.setObjectName("primary")
        self._save_b.setCursor(Qt.PointingHandCursor)
        self._save_b.clicked.connect(self.accept)
        actions.addWidget(self._save_b)
        root.addLayout(actions)

        self._retranslate()

    def _attach_arrow(self, combo: QComboBox, t: dict[str, str]) -> None:
        arrow = QLabel(combo)
        arrow.setPixmap(icon("down", t["icon_muted"], 14).pixmap(14, 14))
        arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow.setFixedSize(16, 16)
        self._arrows.append(arrow)
        orig_resize = combo.resizeEvent

        def _on_resize(ev):
            arrow.move(combo.width() - 24, (combo.height() - arrow.height()) // 2)
            orig_resize(ev)

        combo.resizeEvent = _on_resize

    def _retranslate(self) -> None:
        lang = self._lang
        self.setWindowTitle(tr("options.title", lang))
        self._hdr_lbl.setText(tr("options.header", lang))
        self._badge_lbl.setText(tr("options.portable_badge", lang))
        self._lang_title.setText(tr("options.language_title", lang))
        self._lang_hint.setText(tr("options.language_hint", lang))
        self._theme_title.setText(tr("options.theme_title", lang))
        self._theme_hint.setText(tr("options.theme_hint", lang))
        self.theme_combo.blockSignals(True)
        for i, key in enumerate(THEME_ORDER):
            self.theme_combo.setItemText(i, theme_label(key, lang))
        self.theme_combo.blockSignals(False)
        self._models_title.setText(tr("options.models_title", lang))
        self.models_dir.setPlaceholderText(
            tr("options.models_placeholder", lang, path=default_models_dir())
        )
        mp_tip = tr("options.models_pick_tip", lang)
        self._models_pick_btn.setToolTip(mp_tip)
        self._models_pick_btn.setAccessibleName(mp_tip)
        self._models_hint.setText(tr("options.models_hint", lang, cats=", ".join(CATEGORY_NAMES)))
        self._engine_title.setText(tr("options.engine_title", lang))
        self.engine.setPlaceholderText(tr("options.engine_placeholder", lang, path=default_engine_exe()))
        ep_tip = tr("options.engine_pick_tip", lang)
        self._engine_pick_btn.setToolTip(ep_tip)
        self._engine_pick_btn.setAccessibleName(ep_tip)
        term = bundled_terminal_dir()
        term_text = str(term) if term else tr("options.not_found", lang)
        self._lbl_serve.setText(tr("options.serve_info", lang, path=term_text))
        self._lbl_prof.setText(tr("options.profiles_info", lang, path=profiles_dir()))
        self._reset_b.setText(tr("options.reset_engine", lang))
        self._cancel_b.setText(tr("options.cancel", lang))
        self._save_b.setText(tr("options.save", lang))

    def selected_theme(self) -> str:
        val = str(self.theme_combo.currentData() or DEFAULT_UI_THEME)
        return val if val in THEME_ORDER else DEFAULT_UI_THEME

    def selected_language(self) -> str:
        val = str(self.lang_combo.currentData() or "en")
        return val if val in VALID_UI_LANGUAGES else "en"

    def _on_lang_preview(self) -> None:
        self._lang = self.selected_language()
        self._studio._apply_language(self._lang, persist=False)
        self._retranslate()

    def _on_theme_preview(self) -> None:
        self._theme = self.selected_theme()
        self._studio._apply_theme(self._theme, persist=False)
        t = palette(self._theme)
        self.setWindowIcon(logo_icon(self._theme))
        self.logo_lbl.setPixmap(logo_pixmap(28, self._theme))
        chev = icon("down", t["icon_muted"], 14).pixmap(14, 14)
        for arr in self._arrows:
            arr.setPixmap(chev)
        for b, pic in self._icon_btns:
            b.setIcon(icon(pic, t["icon"], 17))
        set_windows_titlebar_theme(self, t["is_dark"] == "1")

    def _path_row(self, field: QLineEdit, on_pick, tip: str, pick_dir: bool, t: dict[str, str]):
        row = box(row=True, gap=8)
        row.addWidget(field, 1)
        pic = "folder" if pick_dir else "file"
        pick = QPushButton("")
        pick.setObjectName("iconBtn")
        pick.setIcon(icon(pic, t["icon"], 17))
        pick.setIconSize(QSize(17, 17))
        pick.setToolTip(tip)
        pick.setAccessibleName(tip)
        pick.setFixedSize(36, 34)
        pick.setCursor(Qt.PointingHandCursor)
        pick.clicked.connect(on_pick)
        self._icon_btns.append((pick, pic))
        row.addWidget(pick)
        return row, pick

    def showEvent(self, event):
        super().showEvent(event)
        set_windows_titlebar_theme(self, palette(self._theme)["is_dark"] == "1")

    def reject(self):
        if self._studio.lang != self._initial_lang:
            self._studio._apply_language(self._initial_lang, persist=False)
        if self._studio.theme_name != self._initial_theme:
            self._studio._apply_theme(self._initial_theme, persist=False)
        super().reject()

    def pick_models(self):
        start = self.models_dir.text().strip() or str(default_models_dir())
        path = QFileDialog.getExistingDirectory(
            self, tr("options.pick_models_dialog", self._lang), start
        )
        if path:
            try:
                if Path(path).resolve() == default_models_dir().resolve():
                    self.models_dir.setText("")
                else:
                    self.models_dir.setText(path)
            except OSError:
                self.models_dir.setText(path)

    def pick_engine(self):
        start = self.engine.text().strip() or str(default_engine_exe().parent)
        path = QFileDialog.getOpenFileName(
            self,
            tr("options.pick_engine_dialog", self._lang),
            start,
            tr("options.exe_filter", self._lang),
        )[0]
        if path:
            self.engine.setText(path)

    def reset_engine(self):
        self.engine.setText("")

    def accept(self):
        md = self.models_dir.text().strip()
        if md and not Path(md).is_dir():
            QMessageBox.warning(
                self,
                tr("options.title", self._lang),
                tr("options.warn_models_missing", self._lang, path=md),
            )
            return
        eng = self.engine.text().strip()
        if eng and not Path(eng).is_file():
            QMessageBox.warning(
                self,
                tr("options.title", self._lang),
                tr("options.warn_engine_missing", self._lang, path=eng),
            )
            return
        super().accept()


class StrataStudio(QWidget):
    health_signal = Signal(bool, str)
    telemetry_signal = Signal(dict)

    def __init__(self):
        super().__init__()
        self.setObjectName("main")
        self.setWindowTitle("Strata Studio")
        self.setWindowIcon(logo_icon())
        self.resize(1260, 780)
        self.setMinimumSize(960, 660)

        self.theme_name: str = load_ui_theme()
        self.lang: str = set_lang(load_ui_language())
        self.cfg = load_last_state()
        self._last_foot_msg: tuple[str, dict] | str = ("foot.ready", {})
        self._i18n_texts: list[tuple[object, str]] = []
        self._i18n_tips: list[tuple[object, str]] = []
        self._i18n_placeholders: list[tuple[object, str]] = []
        self._i18n_specials: list[tuple[object, str]] = []
        self._i18n_suffixes: list[tuple[object, str]] = []
        self._cat_labels: dict[str, tuple[QLabel, QLabel, QComboBox, str]] = {}
        self.library: ModelLibrary | None = None
        self.proc: QProcess | None = None
        self.active_cfg_path: Path | None = None
        self.active_log_path: Path | None = None
        self.active_url: str = ""
        self.server_state: str = "stopped"
        self.active_snippet: str = "opencode"
        self._health_busy = False
        self._telemetry_busy = False
        self._telemetry_tick = 0
        self._syncing = False
        self._stopping = False
        self._last_auto_model_id = ""
        self._log_lines = 0
        self._warn_lines = 0

        # Registry of widgets whose icons must recolor on Dark <-> Light theme switch
        self._themed_buttons: list[tuple[QPushButton, str, str, int]] = []
        self._combo_arrows: list[QLabel] = []
        self._endpoint_btns: dict[str, tuple[QPushButton, str]] = {}

        self.health_timer = QTimer(self)
        self.health_timer.setInterval(1200)
        self.health_timer.timeout.connect(self._poll_health)
        self.health_signal.connect(self._on_health)

        self.telemetry_timer = QTimer(self)
        self.telemetry_timer.setInterval(2600)
        self.telemetry_timer.timeout.connect(self._poll_telemetry)
        self.telemetry_signal.connect(self._on_telemetry)

        # Live glow & flicker animation engine (runs only in EVA-01/EVA-02 themes)
        self._eva_phase = 0.0
        self._eva_glow = 0.78
        self._eva_flicker = 1.0
        self._eva_run_glow: QGraphicsDropShadowEffect | None = None
        self._eva_logo_glow: QGraphicsDropShadowEffect | None = None
        self._eva_status_glow: QGraphicsDropShadowEffect | None = None
        self._eva_timer = QTimer(self)
        self._eva_timer.setInterval(50)
        self._eva_timer.timeout.connect(self._eva_tick)

        self._build_ui()
        self._setup_shortcuts()
        self._apply_theme(self.theme_name, persist=False)
        self._retranslate_ui()
        self._rescan_library(keep_selection=True)
        self._load_into_ui(self.cfg)
        self._refresh_profiles()
        self._refresh_snippets()
        self._refresh_cmd_preview()
        self._update_engine_status_hint()
        self._update_session_chip()
        self.console_view.set_stopped_state(self.cfg.max_context)
        self.telemetry_timer.start()
        QTimer.singleShot(250, self._poll_telemetry)

    def _reg_text(self, w, key: str):
        self._i18n_texts.append((w, key))
        return w

    def _reg_tip(self, w, key: str):
        self._i18n_tips.append((w, key))
        return w

    def _reg_ph(self, w, key: str):
        self._i18n_placeholders.append((w, key))
        return w

    def _reg_special(self, w, key: str):
        self._i18n_specials.append((w, key))
        return w

    def _reg_suffix(self, w, key: str):
        self._i18n_suffixes.append((w, key))
        return w

    def _set_foot_key(self, key: str, **kwargs) -> None:
        self._last_foot_msg = (key, kwargs)
        msg = tr(key, self.lang, **kwargs)
        self.foot_status.setText(msg)
        self.console_footer.set_ticker(msg)

    def _apply_language(self, lang: str, persist: bool = True) -> None:
        self.lang = set_lang(lang)
        self._retranslate_ui()
        if persist:
            try:
                save_ui_language(self.lang)
            except Exception:
                pass

    def _retranslate_ui(self) -> None:
        lang = self.lang
        for w, key in self._i18n_texts:
            w.setText(tr(key, lang))
        for w, key in self._i18n_tips:
            w.setToolTip(tr(key, lang))
        for w, key in self._i18n_placeholders:
            w.setPlaceholderText(tr(key, lang))
        for w, key in self._i18n_specials:
            w.setSpecialValueText(tr(key, lang))
        for w, key in self._i18n_suffixes:
            w.setSuffix(tr(key, lang))

        # Category field labels & tooltips
        for cat, (lbl, tag, combo, folder_label) in self._cat_labels.items():
            desc = category_description(cat, lang)
            lbl.setText(tr(f"model.{cat}", lang))
            lbl.setToolTip(f"{folder_label}: {desc}")
            tag.setToolTip(desc)
            combo.setToolTip(f"{folder_label}: {desc}")
            if combo.count() > 0 and str(combo.itemData(0) or "") == "":
                combo.setItemText(0, tr("combo.auto_tok" if cat == "tokenizers" else "combo.none", lang))

        # Top-bar navigation tabs (Console, Model, Parameters, API)
        tab_keys = (
            ("nav.console", "nav.console_tip"),
            ("tab.model", "tab.model_tip"),
            ("tab.params", "tab.params_tip"),
            ("nav.connect", "tab.connect_tip"),
        )
        for idx, (tkey, tipkey) in enumerate(tab_keys):
            if idx < len(self.tab_buttons):
                self.tab_buttons[idx].setText(tr(tkey, lang))
                self.tab_buttons[idx].setToolTip(tr(tipkey, lang))

        # Endpoint button tooltips
        for _key, (b, caption) in self._endpoint_btns.items():
            b.setToolTip(tr("connect.ep_tip", lang, caption=caption))

        # Theme button label & tooltip
        self._update_theme_button()

        # Status pill, run button, footer status
        self._update_status_pill()
        running = self.server_state in ("loading", "running")
        self.run_btn.setText(tr("foot.stop" if running else "foot.start", lang))
        if isinstance(self._last_foot_msg, tuple):
            fkey, fkw = self._last_foot_msg
            msg = tr(fkey, lang, **fkw)
        else:
            msg = self._last_foot_msg
        self.foot_status.setText(msg)
        self.console_footer.set_ticker(msg)

        # Profile first placeholder item
        if self.profile_combo.count() > 0 and not self.profile_combo.itemData(0):
            self.profile_combo.setItemText(0, tr("profile.current_session", lang))

        # Library tray notices & summary
        if self.library is not None:
            summary = self.library.summary_text()
            self.tray_sub.setText(summary)
            self.tray_sub.setToolTip(summary)
            notes = []
            if self.library.missing_dirs:
                notes.append(tr("tray.notice_missing_dirs", lang, dirs=", ".join(self.library.missing_dirs)))
            if self.library.ignored_root_files:
                sample = ", ".join(self.library.ignored_root_files[:4])
                more = f" (+{len(self.library.ignored_root_files) - 4})" if len(self.library.ignored_root_files) > 4 else ""
                notes.append(
                    tr(
                        "tray.notice_ignored_files",
                        lang,
                        count=len(self.library.ignored_root_files),
                        sample=sample,
                        more=more,
                    )
                )
            notice_text = " · ".join(notes)
            self.library_notice.setText(notice_text)
        else:
            self.tray_title.setText(tr("tray.empty_title", lang))
            self.tray_sub.setText(tr("tray.categories_hint", lang, cats=", ".join(CATEGORY_NAMES)))
            self.library_notice.setText(tr("tray.notice_no_dir", lang))

        self.console_view.retranslate(lang)
        self._update_engine_status_hint()
        self._update_log_counters()
        self._refresh_snippets()
        self._refresh_cmd_preview()

    def _update_theme_button(self) -> None:
        t = palette(self.theme_name)
        is_hw = self.theme_name in ("magi", "eva01", "eva02")
        is_minimal = self.theme_name == "minimal"
        ico_map = {
            "dark": "moon",
            "light": "sun",
            "magi": "hex",
            "eva01": "spark",
            "eva02": "crosshair",
            "minimal": "chip",
        }
        t_ico = ico_map.get(self.theme_name, "chip")
        self.theme_btn.setText(f" {theme_short(self.theme_name, self.lang)}")
        self.theme_btn.setIcon(icon(t_ico, t["accent"] if (is_hw or is_minimal) else t["icon"], 15))
        self.theme_btn.setToolTip(theme_tip(self.theme_name, self.lang))

    def _update_status_pill(self) -> None:
        pill_map = {
            "stopped": "Стоп" if self.lang == "ru" else "Idle",
            "loading": "Загрузка…" if self.lang == "ru" else "Loading…",
            "running": f"Live :{self.cfg.port}",
            "error": "Ошибка" if self.lang == "ru" else "Error",
        }
        self.status_pill.setText(pill_map.get(self.server_state, self.server_state))

    # ------------------------------------------------------------------ Helpers
    def _btn(
        self,
        title: str,
        action,
        pic: str = "",
        style: str = "",
        icon_role: str = "icon",
        checkable: bool = False,
        icon_size: int = 16,
        tip: str = "",
    ) -> QPushButton:
        b = QPushButton(title)
        if style:
            b.setObjectName(style)
        b.setCheckable(checkable)
        if pic:
            t = palette(self.theme_name)
            b.setIcon(icon(pic, t[icon_role], icon_size))
            b.setIconSize(QSize(icon_size, icon_size))
            self._themed_buttons.append((b, pic, icon_role, icon_size))
        if tip:
            b.setToolTip(tip)
        if action:
            b.clicked.connect(action)
        b.setCursor(Qt.PointingHandCursor)
        return b

    def _attach_combo_arrow(self, combo: QComboBox) -> None:
        t = palette(self.theme_name)
        arrow = QLabel(combo)
        arrow.setPixmap(icon("down", t["icon_muted"], 14).pixmap(14, 14))
        arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow.setFixedSize(16, 16)
        self._combo_arrows.append(arrow)
        orig_resize = combo.resizeEvent

        def _on_resize(ev):
            arrow.move(combo.width() - 24, (combo.height() - arrow.height()) // 2)
            orig_resize(ev)

        combo.resizeEvent = _on_resize

    def showEvent(self, event):
        super().showEvent(event)
        set_windows_titlebar_theme(self, palette(self.theme_name)["is_dark"] == "1")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 1010
        if hasattr(self, "eva_visor"):
            self.eva_visor.set_compact(compact)
        if hasattr(self, "eva02_hud"):
            self.eva02_hud.set_compact(compact)
        if self.theme_name in ("eva01", "eva02") and hasattr(self, "main_layout"):
            side_pad = 36 if self.width() >= 1040 else 16
            self.main_layout.setContentsMargins(side_pad, 12, side_pad, 12)

    def paintEvent(self, event):
        if self.theme_name == "minimal":
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#0D0E11"))
            p.end()
            return
        if self.theme_name == "magi":
            bg = magi_asset_pixmap("magi-backdrop.png")
            if not bg.isNull():
                p = QPainter(self)
                p.setRenderHint(QPainter.SmoothPixmapTransform, True)
                scaled = bg.scaled(self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                x = (self.width() - scaled.width()) // 2
                y = (self.height() - scaled.height()) // 2
                p.drawPixmap(x, y, scaled)
                p.end()
                return
        elif self.theme_name == "eva01":
            bg = theme_asset_pixmap("eva01", "eva01-backdrop.png")
            p = QPainter(self)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.fillRect(self.rect(), QColor("#08060E"))
            if not bg.isNull():
                scaled = bg.scaled(self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                x = (self.width() - scaled.width()) // 2
                y = (self.height() - scaled.height()) // 2
                p.drawPixmap(x, y, scaled)

            # Live pulsing & flickering bio-green + royal-purple ambient glow on hangar flanks
            lvl = max(0.25, min(1.0, (0.42 + 0.58 * self._eva_glow) * self._eva_flicker))
            running = self.server_state in ("loading", "running")
            accent = QColor(255, 56, 86) if running else QColor(107, 255, 46)

            for side_x in (0.0, float(self.width())):
                rg = QRadialGradient(QPointF(side_x, self.height() * 0.48), self.width() * 0.24)
                c_edge = QColor(accent)
                c_edge.setAlpha(int(48 * lvl))
                c_mid = QColor(118, 56, 212, int(36 * lvl))
                rg.setColorAt(0.0, c_edge)
                rg.setColorAt(0.45, c_mid)
                rg.setColorAt(1.0, QColor(0, 0, 0, 0))
                p.fillRect(self.rect(), rg)

            # Subtle animated phosphor CRT flicker line sweeping slowly down the console
            sweep_y = int((self._eva_phase * 26.0) % max(1, self.height()))
            sg = QLinearGradient(0, sweep_y - 10, 0, sweep_y + 10)
            sc = QColor(accent.red(), accent.green(), accent.blue(), int(22 * lvl))
            sg.setColorAt(0.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
            sg.setColorAt(0.5, sc)
            sg.setColorAt(1.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
            p.fillRect(0, sweep_y - 10, self.width(), 20, sg)
            p.end()
            return
        elif self.theme_name == "eva02":
            bg = theme_asset_pixmap("eva02", "eva02-backdrop.png")
            p = QPainter(self)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.fillRect(self.rect(), QColor("#0B0D12"))
            if not bg.isNull():
                scaled = bg.scaled(self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                x = (self.width() - scaled.width()) // 2
                y = (self.height() - scaled.height()) // 2
                p.drawPixmap(x, y, scaled)

            # Canon asymmetric EVA-02 flank glow: EV-08 orange left shoulder pylon, optical teal + EV-06 scarlet right head
            lvl = max(0.25, min(1.0, (0.42 + 0.58 * self._eva_glow) * self._eva_flicker))
            running = self.server_state in ("loading", "running")
            left_col = QColor(232, 44, 54) if running else QColor(247, 138, 24)
            right_col = QColor(232, 44, 54) if running else QColor(28, 232, 181)

            rg_l = QRadialGradient(QPointF(0.0, self.height() * 0.42), self.width() * 0.24)
            rg_l.setColorAt(0.0, QColor(left_col.red(), left_col.green(), left_col.blue(), int(46 * lvl)))
            rg_l.setColorAt(0.48, QColor(216, 38, 46, int(24 * lvl)))
            rg_l.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.fillRect(self.rect(), rg_l)

            rg_r = QRadialGradient(QPointF(float(self.width()), self.height() * 0.36), self.width() * 0.24)
            rg_r.setColorAt(0.0, QColor(right_col.red(), right_col.green(), right_col.blue(), int(44 * lvl)))
            rg_r.setColorAt(0.46, QColor(216, 38, 46, int(24 * lvl)))
            rg_r.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.fillRect(self.rect(), rg_r)

            # Subtle tactical emerald-teal / Beast-red scanline sweep
            sweep_y = int((self._eva_phase * 28.0) % max(1, self.height()))
            sg = QLinearGradient(0, sweep_y - 9, 0, sweep_y + 9)
            sc = QColor(right_col.red(), right_col.green(), right_col.blue(), int(20 * lvl))
            sg.setColorAt(0.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
            sg.setColorAt(0.5, sc)
            sg.setColorAt(1.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
            p.fillRect(0, sweep_y - 9, self.width(), 18, sg)
            p.end()
            return
        super().paintEvent(event)

    def _set_eva_effects_enabled(self, enabled: bool) -> None:
        if enabled:
            if self._eva_run_glow is None:
                self._eva_run_glow = QGraphicsDropShadowEffect(self.run_btn)
                self._eva_run_glow.setOffset(0, 0)
                self.run_btn.setGraphicsEffect(self._eva_run_glow)
            if self._eva_logo_glow is None:
                self._eva_logo_glow = QGraphicsDropShadowEffect(self.brand_mark)
                self._eva_logo_glow.setOffset(0, 0)
                self.brand_mark.setGraphicsEffect(self._eva_logo_glow)
            if self._eva_status_glow is None:
                self._eva_status_glow = QGraphicsDropShadowEffect(self.status_pill)
                self._eva_status_glow.setOffset(0, 0)
                self.status_pill.setGraphicsEffect(self._eva_status_glow)
            self._eva_sync_glow_frame()
            if not self._eva_timer.isActive():
                self._eva_timer.start()
        else:
            self._eva_timer.stop()
            for w in (self.run_btn, self.brand_mark, self.status_pill):
                w.setGraphicsEffect(None)
            self._eva_run_glow = None
            self._eva_logo_glow = None
            self._eva_status_glow = None
            for plate in (self.header_rail, self.tray, self.foot):
                plate.set_glow(None, 0.0)

    def _eva_tick(self, step: float = 0.14) -> None:
        if self.theme_name not in ("eva01", "eva02"):
            self._eva_timer.stop()
            return
        self._eva_phase += step
        # Smooth organic breathing sine wave + irregular EVA electrical micro-flicker
        breath = 0.5 + 0.5 * math.sin(self._eva_phase * 1.35)
        harmonic = math.sin(self._eva_phase * 7.3) * math.sin(self._eva_phase * 19.1)
        if harmonic > 0.78:
            flicker = 0.58  # crisp momentary electrical dip
        elif harmonic < -0.84:
            flicker = 1.15  # brief luminescent surge
        else:
            flicker = 0.94 + 0.06 * math.sin(self._eva_phase * 11.7)
        self._eva_glow = breath
        self._eva_flicker = max(0.50, min(1.15, flicker))
        self._eva_sync_glow_frame()

    def _eva_sync_glow_frame(self) -> None:
        lvl = max(0.22, min(1.0, (0.42 + 0.58 * self._eva_glow) * self._eva_flicker))
        running = self.server_state in ("loading", "running")

        if self.theme_name == "eva02":
            eva_orange = QColor(247, 138, 24)
            eva_red = QColor(216, 38, 46)
            optic_teal = QColor(28, 232, 181)
            run_col = eva_red if running else eva_orange
            logo_col = eva_red if running else eva_orange
            status_col = optic_teal if running else eva_red
            header_col = optic_teal
            tray_col = eva_red
        else:
            bio_green = QColor(107, 255, 46)
            berserk_red = QColor(255, 52, 82)
            run_col = berserk_red if running else bio_green
            logo_col = bio_green
            status_col = bio_green if running else QColor(145, 88, 255)
            header_col = bio_green
            tray_col = QColor(135, 76, 240)

        if self._eva_run_glow is not None:
            c = QColor(run_col)
            c.setAlpha(int(125 + 115 * lvl))
            self._eva_run_glow.setColor(c)
            self._eva_run_glow.setBlurRadius(13.0 + 14.0 * lvl)

        if self._eva_logo_glow is not None:
            c = QColor(logo_col)
            c.setAlpha(int(105 + 115 * lvl))
            self._eva_logo_glow.setColor(c)
            self._eva_logo_glow.setBlurRadius(10.0 + 11.0 * lvl)

        if self._eva_status_glow is not None:
            c = QColor(status_col)
            c.setAlpha(int(85 + 95 * lvl))
            self._eva_status_glow.setColor(c)
            self._eva_status_glow.setBlurRadius(8.0 + 9.0 * lvl)

        self.header_rail.set_glow(header_col, lvl)
        self.tray.set_glow(tray_col, lvl * 0.85)
        self.foot.set_glow(run_col, lvl)
        if self.theme_name == "eva02":
            self.eva02_hud.set_running(running)
            self.eva02_hud.set_animation(self._eva_phase, self._eva_glow, self._eva_flicker)
        else:
            self.eva_visor.set_running(running)
            self.eva_visor.set_animation(self._eva_phase, self._eva_glow, self._eva_flicker)
        self.update()

    def _setup_shortcuts(self) -> None:
        for idx in range(4):
            sc = QShortcut(QKeySequence(f"Ctrl+{idx + 1}"), self)
            sc.activated.connect(lambda i=idx: self._switch_tab(i))
        sc_save = QShortcut(QKeySequence("Ctrl+S"), self)
        sc_save.activated.connect(self._save_profile)
        sc_refresh = QShortcut(QKeySequence("F5"), self)
        sc_refresh.activated.connect(lambda: self._rescan_library(keep_selection=True))

    def _apply_theme(self, theme_name: str, persist: bool = True) -> None:
        self.theme_name = theme_name if theme_name in THEME_ORDER else DEFAULT_UI_THEME
        t = palette(self.theme_name)
        is_magi = self.theme_name == "magi"
        is_eva01 = self.theme_name == "eva01"
        is_eva02 = self.theme_name == "eva02"
        is_minimal = self.theme_name == "minimal"
        is_hw = is_magi or is_eva01 or is_eva02
        if is_minimal:
            # Release cached backdrops / 3D textures immediately and tighten Qt's pixmap cache
            clear_theme_pixmap_cache(low_vram=True)
        else:
            from PySide6.QtGui import QPixmapCache
            QPixmapCache.setCacheLimit(10240)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(self.theme_name))
        set_windows_titlebar_theme(self, t["is_dark"] == "1")

        # Update logo, window icon & brand mark for active theme
        self.setWindowIcon(logo_icon(self.theme_name))
        self.brand_mark.setPixmap(logo_pixmap(24 if not is_hw else 28, self.theme_name))
        if is_magi:
            self.brand_primary.setText("STRATA")
            self.brand_slash.setText("//")
            self.brand_sub.setText("MAGI")
            self.main_layout.setSpacing(0)
            self.main_layout.setContentsMargins(10, 6, 10, 6)
            self.header_bar_layout.setContentsMargins(16, 6, 16, 6)
            self.tray_layout.setContentsMargins(14, 8, 14, 8)
            self.header_rail.set_hardware_plate("magi", "magi-rail.png")
            self.tray.set_hardware_plate("magi", "magi-bar.png")
            self.foot.set_hardware_plate("magi", "magi-bar.png")
        elif is_eva01:
            self.brand_primary.setText("STRATA")
            self.brand_slash.setText("//")
            self.brand_sub.setText("EVA-01")
            side_pad = 26 if self.width() >= 1040 else 10
            self.main_layout.setSpacing(0)
            self.main_layout.setContentsMargins(side_pad, 6, side_pad, 6)
            self.header_bar_layout.setContentsMargins(16, 6, 16, 6)
            self.tray_layout.setContentsMargins(14, 8, 14, 8)
            self.header_rail.set_hardware_plate("eva01", "eva01-rail.png")
            self.tray.set_hardware_plate("eva01", "eva01-bar.png")
            self.foot.set_hardware_plate("eva01", "eva01-bar.png")
        elif is_eva02:
            self.brand_primary.setText("STRATA")
            self.brand_slash.setText("//")
            self.brand_sub.setText("EVA-02")
            side_pad = 26 if self.width() >= 1040 else 10
            self.main_layout.setSpacing(0)
            self.main_layout.setContentsMargins(side_pad, 6, side_pad, 6)
            self.header_bar_layout.setContentsMargins(16, 6, 16, 6)
            self.tray_layout.setContentsMargins(14, 8, 14, 8)
            self.header_rail.set_hardware_plate("eva02", "eva02-rail.png")
            self.tray.set_hardware_plate("eva02", "eva02-bar.png")
            self.foot.set_hardware_plate("eva02", "eva02-bar.png")
        elif is_minimal:
            self.brand_primary.setText("STRATA")
            self.brand_slash.setText("/")
            self.brand_sub.setText("MIN")
            self.main_layout.setSpacing(0)
            self.main_layout.setContentsMargins(0, 0, 0, 0)
            self.header_bar_layout.setContentsMargins(20, 8, 20, 8)
            self.tray_layout.setContentsMargins(12, 8, 12, 8)
            self.header_rail.set_hardware_plate("")
            self.tray.set_hardware_plate("")
            self.foot.set_hardware_plate("")
        else:
            self.brand_primary.setText("Strata")
            self.brand_slash.setText("/")
            self.brand_sub.setText("Studio")
            self.main_layout.setSpacing(0)
            self.main_layout.setContentsMargins(0, 0, 0, 0)
            self.header_bar_layout.setContentsMargins(20, 8, 20, 8)
            self.tray_layout.setContentsMargins(12, 8, 12, 8)
            self.header_rail.set_hardware_plate("")
            self.tray.set_hardware_plate("")
            self.foot.set_hardware_plate("")

        compact = self.width() < 1010
        self.eva_visor.setVisible(is_eva01)
        self.eva_visor.set_compact(compact)
        self.eva02_hud.setVisible(is_eva02)
        self.eva02_hud.set_compact(compact)
        self._set_eva_effects_enabled(is_eva01 or is_eva02)

        # Update console telemetry theme
        self.console_view.set_theme(self.theme_name)

        # Recolor all registered button icons
        for b, pic, role, sz in self._themed_buttons:
            b.setIcon(icon(pic, t[role], sz))

        # Recolor combo chevrons
        chev = icon("down", t["icon_muted"], 14).pixmap(14, 14)
        for arr in self._combo_arrows:
            arr.setPixmap(chev)

        # Recolor badge icons & theme switcher button
        self.tray_badge_icon.setPixmap(icon("folder", t["accent"], 19).pixmap(19, 19))
        self._update_theme_button()

        self._refresh_tab_icons()
        self._update_engine_status_hint()
        self._refresh_run_button_style()
        self.update()

        if persist:
            try:
                save_ui_theme(self.theme_name)
            except Exception:
                pass

    def _toggle_theme(self) -> None:
        idx = THEME_ORDER.index(self.theme_name) if self.theme_name in THEME_ORDER else 0
        next_theme = THEME_ORDER[(idx + 1) % len(THEME_ORDER)]
        self._apply_theme(next_theme, persist=True)

    def _refresh_tab_icons(self) -> None:
        # Top-bar navigation uses clean Basalt typography (no icon clutter)
        return

    def _refresh_run_button_style(self) -> None:
        running = self.server_state in ("loading", "running")
        is_hw = self.theme_name in ("magi", "eva01", "eva02")
        if is_hw:
            self.run_btn.setObjectName("stop" if running else "primary")
        else:
            self.run_btn.setObjectName("outlineStop" if running else "outlineCta")
        self.run_btn.style().unpolish(self.run_btn)
        self.run_btn.style().polish(self.run_btn)
        self._refresh_run_button_icon()

    def _refresh_run_button_icon(self) -> None:
        t = palette(self.theme_name)
        running = self.server_state in ("loading", "running")
        is_hw = self.theme_name in ("magi", "eva01", "eva02")
        if running:
            ico_color = "#FFF4EC" if is_hw else t["error"]
            self.run_btn.setIcon(icon("stop", ico_color, 13))
        else:
            self.run_btn.setIcon(icon("start", t["cta_ink"], 13))

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        main = box(self, gap=0, pad=0)
        self.main_layout = main

        # ==================== TOP BAR (Basalt 1:1 Shell) ====================
        self.header_rail = HardwarePlate("topBar", "magi-rail.png")
        bar = box(self.header_rail, row=True, gap=6, pad=0)
        bar.setContentsMargins(20, 8, 20, 8)
        self.header_bar_layout = bar

        self.brand_mark = label()
        self.brand_mark.setPixmap(logo_pixmap(24, self.theme_name))
        self.brand_mark.setFixedSize(26, 26)
        bar.addWidget(self.brand_mark)

        brand_row = box(row=True, gap=4)
        self.brand_primary = label("STRATA", "brand")
        self.brand_slash = label("/", "brandSlash")
        self.brand_sub = label("Studio", "brandSub")
        brand_row.addWidget(self.brand_primary)
        brand_row.addWidget(self.brand_slash)
        brand_row.addWidget(self.brand_sub)
        bar.addLayout(brand_row)
        bar.addSpacing(4)

        # Active model/profile pill (clicks to Model configuration)
        self.model_pill = QPushButton("strata-local")
        self.model_pill.setObjectName("modelPill")
        self.model_pill.setCursor(Qt.PointingHandCursor)
        set_prop(self.model_pill, "state", "stopped")
        self.model_pill.clicked.connect(lambda: self._switch_tab(1))
        bar.addWidget(self.model_pill)

        self.status_pill = label(tr("status.stopped", self.lang), "status")
        set_prop(self.status_pill, "state", "stopped")
        bar.addWidget(self.status_pill)

        self.eva_visor = EvaVisorWidget()
        self._reg_tip(self.eva_visor, "visor.eva01_tip")
        self.eva_visor.setToolTip(tr("visor.eva01_tip", self.lang))
        bar.addWidget(self.eva_visor, 0, Qt.AlignVCenter)
        self.eva02_hud = Eva02HudWidget()
        self._reg_tip(self.eva02_hud, "visor.eva02_tip")
        self.eva02_hud.setToolTip(tr("visor.eva02_tip", self.lang))
        bar.addWidget(self.eva02_hud, 0, Qt.AlignVCenter)

        bar.addStretch(1)

        # Top-level Navigation Links (Console | Model | Parameters | API)
        self.tab_buttons: list[QPushButton] = []
        self._tab_icon_names: list[str] = []
        tab_specs = [
            ("nav.console", "activity", "nav.console_tip"),
            ("tab.model", "layers", "tab.model_tip"),
            ("tab.params", "sliders", "tab.params_tip"),
            ("nav.connect", "code", "tab.connect_tip"),
        ]
        for idx, (tkey, ico, tipkey) in enumerate(tab_specs):
            b = QPushButton(tr(tkey, self.lang))
            b.setObjectName("navBtn")
            b.setCheckable(True)
            b.setToolTip(tr(tipkey, self.lang))
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda checked=False, i=idx: self._switch_tab(i))
            bar.addWidget(b)
            self.tab_buttons.append(b)
            self._tab_icon_names.append(ico)

        self.open_chat_btn = QPushButton(tr("nav.chat", self.lang))
        self.open_chat_btn.setObjectName("navBtn")
        self.open_chat_btn.setCursor(Qt.PointingHandCursor)
        self.open_chat_btn.setEnabled(False)
        self.open_chat_btn.clicked.connect(self._open_chat)
        self._reg_text(self.open_chat_btn, "nav.chat")
        self._reg_tip(self.open_chat_btn, "nav.chat_tip")
        bar.addWidget(self.open_chat_btn)

        sep = frame("vrule")
        sep.setFixedHeight(16)
        bar.addWidget(sep)

        self.run_btn = QPushButton(tr("foot.start", self.lang))
        self.run_btn.setObjectName("outlineCta")
        self.run_btn.setIconSize(QSize(13, 13))
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.clicked.connect(self._toggle_server)
        bar.addWidget(self.run_btn)

        self.engine_chip = QPushButton(tr("engine.checking", self.lang))
        self.engine_chip.setObjectName("engineChip")
        self.engine_chip.setCursor(Qt.PointingHandCursor)
        self.engine_chip.clicked.connect(self._open_options)
        bar.addWidget(self.engine_chip)

        self.theme_btn = QPushButton(f" {theme_short(self.theme_name, self.lang)}")
        self.theme_btn.setObjectName("themeBtn")
        self.theme_btn.setIconSize(QSize(14, 14))
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self._toggle_theme)
        bar.addWidget(self.theme_btn)

        settings_btn = self._btn(
            "",
            self._open_options,
            "settings",
            "ghost",
            icon_size=15,
            tip=tr("header.settings_tip", self.lang),
        )
        self._reg_tip(settings_btn, "header.settings_tip")
        bar.addWidget(settings_btn)
        main.addWidget(self.header_rail)

        # ==================== MAIN VIEW STACK ====================
        self.stack = QStackedWidget()
        self.log_tab_widget = self._build_log_tab()
        self.console_view = StudioConsoleView(
            self.log_tab_widget, theme_name=self.theme_name, lang=self.lang
        )
        self.stack.addWidget(self.console_view)        # 0: Console (1:1 Basalt telemetry)
        self.stack.addWidget(self._build_model_tab())  # 1: Model & profiles
        self.stack.addWidget(self._build_params_tab()) # 2: Parameters
        self.stack.addWidget(self._build_connect_tab())# 3: Connect & Code
        main.addWidget(self.stack, 1)

        # ==================== SINGLE-LINE CONSOLE FOOTER ====================
        self.foot = HardwarePlate("footDeck", "magi-bar.png")
        fl = box(self.foot, gap=0, pad=0)
        self.foot_layout = fl
        self.console_footer = ConsoleFooterBar()
        self.progress = self.console_footer.progress
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        # Hidden alias label kept for legacy callers / tests
        self.foot_status = label(tr("foot.ready", self.lang), "footerTicker")
        self.foot_status.setVisible(False)
        fl.addWidget(self.console_footer)
        main.addWidget(self.foot)

        self._switch_tab(0)

    def _scroll_wrap(self, inner: QWidget) -> QScrollArea:
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setWidget(inner)
        return sc

    def _add_cat_field(self, parent_lay: QVBoxLayout, cat: str, folder_label: str) -> None:
        head = box(row=True, gap=6)
        desc = category_description(cat, self.lang)
        lbl = label(tr(f"model.{cat}", self.lang), "fieldLabel")
        lbl.setToolTip(f"{folder_label}: {desc}")
        head.addWidget(lbl)
        head.addStretch(1)
        tag = label(folder_label, "folderTag")
        tag.setToolTip(desc)
        head.addWidget(tag)
        parent_lay.addLayout(head)

        combo = QComboBox()
        combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        combo.setToolTip(f"{folder_label}: {desc}")
        self._attach_combo_arrow(combo)
        combo.currentIndexChanged.connect(lambda _i, c=cat: self._on_category_changed(c))
        parent_lay.addWidget(combo)
        self.cat_combos[cat] = combo
        self._cat_labels[cat] = (lbl, tag, combo, folder_label)

    def _build_model_tab(self) -> QWidget:
        inner = QWidget()
        lay = box(inner, gap=12, pad=20)

        # Compact Models Library Strip (inside Model view)
        self.tray = HardwarePlate("tray", "magi-bar.png")
        tr_lay = box(self.tray, row=True, gap=12, pad=10)
        tr_lay.setContentsMargins(12, 8, 12, 8)
        self.tray_layout = tr_lay

        icon_box = frame("iconBadge")
        icon_box.setFixedSize(34, 34)
        ibl = box(icon_box, pad=0)
        ibl.setAlignment(Qt.AlignCenter)
        self.tray_badge_icon = label()
        ibl.addWidget(self.tray_badge_icon, 0, Qt.AlignCenter)
        tr_lay.addWidget(icon_box)

        names = box(gap=2)
        title_line = box(row=True, gap=8)
        self.tray_title = label(tr("tray.empty_title", self.lang), "h")
        self.tray_path = label("", "folderTag")
        self.tray_title.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.tray_path.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        title_line.addWidget(self.tray_title)
        title_line.addWidget(self.tray_path, 1)
        names.addLayout(title_line)

        self.tray_sub = label(
            tr("tray.categories_hint", self.lang, cats=", ".join(CATEGORY_NAMES)),
            "hint",
            True,
        )
        self.tray_sub.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        names.addWidget(self.tray_sub)
        tr_lay.addLayout(names, 1)

        btn_models = self._btn(
            tr("tray.btn_models", self.lang),
            self._pick_models_dir,
            "folder",
            tip=tr("tray.btn_models_tip", self.lang),
        )
        self._reg_text(btn_models, "tray.btn_models")
        self._reg_tip(btn_models, "tray.btn_models_tip")
        tr_lay.addWidget(btn_models)

        btn_refresh = self._btn(
            tr("tray.btn_refresh", self.lang),
            lambda: self._rescan_library(keep_selection=True),
            "refresh",
            tip=tr("tray.btn_refresh_tip", self.lang),
        )
        self._reg_text(btn_refresh, "tray.btn_refresh")
        self._reg_tip(btn_refresh, "tray.btn_refresh_tip")
        tr_lay.addWidget(btn_refresh)

        btn_open = self._btn(
            tr("tray.btn_open", self.lang),
            self._open_models_dir,
            "external",
            tip=tr("tray.btn_open_tip", self.lang),
        )
        self._reg_text(btn_open, "tray.btn_open")
        self._reg_tip(btn_open, "tray.btn_open_tip")
        tr_lay.addWidget(btn_open)
        lay.addWidget(self.tray)

        # Compact Profile Bar
        prow = box(row=True, gap=8)
        prow.addWidget(self._reg_text(label(tr("profile.label", self.lang), "profileLabel"), "profile.label"))
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(220)
        self._attach_combo_arrow(self.profile_combo)
        self.profile_combo.activated.connect(self._on_profile_selected)
        prow.addWidget(self.profile_combo)

        btn_save_prof = self._btn(
            tr("profile.save", self.lang),
            self._save_profile,
            "save",
            tip=tr("profile.save_tip", self.lang),
        )
        self._reg_text(btn_save_prof, "profile.save")
        self._reg_tip(btn_save_prof, "profile.save_tip")
        prow.addWidget(btn_save_prof)

        btn_new_prof = self._btn(
            tr("profile.new", self.lang),
            self._save_profile_as,
            "plus",
            tip=tr("profile.new_tip", self.lang),
        )
        self._reg_text(btn_new_prof, "profile.new")
        self._reg_tip(btn_new_prof, "profile.new_tip")
        prow.addWidget(btn_new_prof)

        self.delete_profile_btn = self._btn(
            "",
            self._delete_profile,
            "trash",
            "dangerIconBtn",
            icon_role="icon_muted",
            icon_size=15,
            tip=tr("profile.delete_tip", self.lang),
        )
        self._reg_tip(self.delete_profile_btn, "profile.delete_tip")
        self.delete_profile_btn.setFixedSize(34, 34)
        prow.addWidget(self.delete_profile_btn)
        prow.addStretch(1)

        self.session_chip = label("", "metaChip")
        prow.addWidget(self.session_chip)
        lay.addLayout(prow)
        lay.addWidget(frame("rule"))

        self.cat_combos: dict[str, QComboBox] = {}
        cols = box(row=True, gap=14)

        # Left column: Core model + Speculative drafting
        left_col = box(gap=10)

        core_card = frame("subcard")
        cl = box(core_card, gap=6, pad=13)
        cl.addWidget(self._reg_text(label("", "sectionTitle"), "model.core_section"))
        cl.addSpacing(2)
        self._add_cat_field(cl, "packs", "packs/")
        self._add_cat_field(cl, "checkpoints", "checkpoints/")
        self._add_cat_field(cl, "tokenizers", "tokenizers/")
        left_col.addWidget(core_card)

        draft_card = frame("subcard")
        dl = box(draft_card, gap=6, pad=13)
        dh = box(row=True, gap=8)
        dh.addWidget(self._reg_text(label("", "sectionTitle"), "model.draft_section"))
        dh.addStretch(1)
        self.draft_mode_btns: dict[str, QPushButton] = {}
        for key, title, title_key, tip_key in (
            ("off", tr("model.draft_off", self.lang), "model.draft_off", "model.draft_off_tip"),
            ("mtp", "MTP", "", "model.draft_mtp_tip"),
            ("dflash2", "DFlash2", "", "model.draft_df2_tip"),
        ):
            b = self._btn(
                title,
                lambda checked=False, k=key: self._set_draft_mode(k),
                style="modePill",
                checkable=True,
                tip=tr(tip_key, self.lang),
            )
            if title_key:
                self._reg_text(b, title_key)
            self._reg_tip(b, tip_key)
            dh.addWidget(b)
            self.draft_mode_btns[key] = b
        dl.addLayout(dh)
        dl.addSpacing(2)
        self._add_cat_field(dl, "mtp", "mtp/")
        self._add_cat_field(dl, "dflash2", "dflash2/")
        left_col.addWidget(draft_card)
        left_col.addStretch(1)

        # Right column: Overlays & Routing + Vision
        right_col = box(gap=10)

        ovl_card = frame("subcard")
        ol = box(ovl_card, gap=6, pad=13)
        ol.addWidget(self._reg_text(label("", "sectionTitle"), "model.ovl_section"))
        ol.addSpacing(2)
        self._add_cat_field(ol, "dense_overlays", "dense_overlays/")
        self._add_cat_field(ol, "embeddings", "embeddings/")
        self.embd_same_chk = QCheckBox("")
        self._reg_text(self.embd_same_chk, "model.embd_same")
        self._reg_tip(self.embd_same_chk, "model.embd_same_tip")
        self.embd_same_chk.toggled.connect(self._on_embd_same_toggled)
        ol.addWidget(self.embd_same_chk)
        self._add_cat_field(ol, "ple", "ple/")
        self._add_cat_field(ol, "profiles", "profiles/")
        right_col.addWidget(ovl_card)

        vis_card = frame("subcard")
        vl = box(vis_card, gap=6, pad=13)
        vl.addWidget(self._reg_text(label("", "sectionTitle"), "model.vision_section"))
        vl.addSpacing(2)
        self._add_cat_field(vl, "vision", "vision/")

        vis_row = box(row=True, gap=10)
        self.vision_gpu_chk = QCheckBox("")
        self._reg_text(self.vision_gpu_chk, "model.vision_gpu")
        self._reg_tip(self.vision_gpu_chk, "model.vision_gpu_tip")
        self.vision_gpu_chk.toggled.connect(self._on_field_changed)
        vis_row.addWidget(self.vision_gpu_chk)
        vis_row.addStretch(1)
        vis_row.addWidget(self._reg_text(label("", "fieldLabel"), "model.vision_tokens"))
        self.vision_max_tokens_spin = QSpinBox()
        self.vision_max_tokens_spin.setRange(0, 4096)
        self.vision_max_tokens_spin.setSingleStep(100)
        self._reg_special(self.vision_max_tokens_spin, "model.vision_tokens_auto")
        self._reg_tip(self.vision_max_tokens_spin, "model.vision_tokens_tip")
        self.vision_max_tokens_spin.setMinimumWidth(92)
        self.vision_max_tokens_spin.valueChanged.connect(self._on_field_changed)
        vis_row.addWidget(self.vision_max_tokens_spin)
        vl.addLayout(vis_row)
        right_col.addWidget(vis_card)
        right_col.addStretch(1)

        cols.addLayout(left_col, 1)
        cols.addLayout(right_col, 1)
        lay.addLayout(cols)

        # Notice / action row (shown only when missing subfolders or ignored root files exist)
        self.notice_row = QWidget()
        bot_row = box(self.notice_row, row=True, gap=10, pad=0)
        self.library_notice = label("", "notice", True)
        bot_row.addWidget(self.library_notice, 1)
        self.create_dirs_btn = self._btn("", self._create_missing_dirs, "plus")
        self._reg_text(self.create_dirs_btn, "tray.btn_create_dirs")
        self.create_dirs_btn.setVisible(False)
        bot_row.addWidget(self.create_dirs_btn)
        self.notice_row.setVisible(False)
        lay.addWidget(self.notice_row)

        lay.addStretch(1)
        return self._scroll_wrap(inner)

    def _build_params_tab(self) -> QWidget:
        inner = QWidget()
        lay = box(inner, gap=12, pad=14)

        cols = box(row=True, gap=12)

        # Left subcard: Context & Memory (top-aligned uniform grid)
        left_card = frame("subcard")
        left_wrap = box(left_card, gap=0, pad=14)
        left_wrap.addWidget(self._reg_text(label("", "sectionTitle"), "params.ctx_section"))
        left_wrap.addSpacing(8)

        lg = QGridLayout()
        lg.setHorizontalSpacing(12)
        lg.setVerticalSpacing(7)
        lg.setColumnStretch(1, 1)

        self.ctx_spin = QSpinBox()
        self.ctx_spin.setRange(2048, 262144)
        self.ctx_spin.setSingleStep(4096)
        self.ctx_spin.valueChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.max_context"), 0, 0)
        lg.addWidget(self.ctx_spin, 0, 1)

        self.kv_combo = QComboBox()
        self.kv_combo.addItems(["int8", "fp16", "fp8", "k8v4", "q4_0"])
        self._attach_combo_arrow(self.kv_combo)
        self.kv_combo.currentTextChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.kv_format"), 1, 0)
        lg.addWidget(self.kv_combo, 1, 1)

        self.kv_res_spin = QSpinBox()
        self.kv_res_spin.setRange(0, 262144)
        self.kv_res_spin.setSingleStep(4096)
        self._reg_special(self.kv_res_spin, "params.kv_resident_zero")
        self.kv_res_spin.valueChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.kv_resident"), 2, 0)
        lg.addWidget(self.kv_res_spin, 2, 1)

        self.kv_grow_chk = QCheckBox("")
        self._reg_text(self.kv_grow_chk, "params.kv_grow")
        self.kv_grow_chk.toggled.connect(self._on_field_changed)
        lg.addWidget(self.kv_grow_chk, 3, 0, 1, 2)

        self.prefill_spin = QSpinBox()
        self.prefill_spin.setRange(0, 16384)
        self.prefill_spin.setSingleStep(512)
        self._reg_special(self.prefill_spin, "params.prefill_zero")
        self.prefill_spin.valueChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.prefill"), 4, 0)
        lg.addWidget(self.prefill_spin, 4, 1)

        self.budget_spin = QDoubleSpinBox()
        self.budget_spin.setRange(0.0, 256.0)
        self.budget_spin.setSingleStep(0.5)
        self.budget_spin.setDecimals(2)
        self._reg_suffix(self.budget_spin, "params.unit_gib")
        self._reg_special(self.budget_spin, "params.auto")
        self.budget_spin.valueChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.ram_budget"), 5, 0)
        lg.addWidget(self.budget_spin, 5, 1)

        self.expert_spin = QSpinBox()
        self.expert_spin.setRange(0, 16384)
        self.expert_spin.setSingleStep(64)
        self._reg_special(self.expert_spin, "params.auto")
        self.expert_spin.valueChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.expert_slots"), 6, 0)
        lg.addWidget(self.expert_spin, 6, 1)

        self.ram_keep_spin = QDoubleSpinBox()
        self.ram_keep_spin.setRange(0.0, 128.0)
        self.ram_keep_spin.setSingleStep(0.5)
        self.ram_keep_spin.setDecimals(1)
        self._reg_suffix(self.ram_keep_spin, "params.unit_gib")
        self.ram_keep_spin.valueChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.ram_keep"), 7, 0)
        lg.addWidget(self.ram_keep_spin, 7, 1)

        self.vram_res_spin = QSpinBox()
        self.vram_res_spin.setRange(0, 16384)
        self.vram_res_spin.setSingleStep(64)
        self._reg_suffix(self.vram_res_spin, "params.unit_mib")
        self.vram_res_spin.valueChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.vram_reserve"), 8, 0)
        lg.addWidget(self.vram_res_spin, 8, 1)

        self.ple_io_combo = QComboBox()
        self.ple_io_combo.addItems(["direct", "mmap", "ram"])
        self._attach_combo_arrow(self.ple_io_combo)
        self.ple_io_combo.currentTextChanged.connect(self._on_field_changed)
        lg.addWidget(self._reg_text(label("", "muted"), "params.ple_io"), 9, 0)
        lg.addWidget(self.ple_io_combo, 9, 1)

        left_wrap.addLayout(lg)
        left_wrap.addStretch(1)
        cols.addWidget(left_card, 1)

        # Right subcard: Server, API & Speculation
        right_card = frame("subcard")
        right_wrap = box(right_card, gap=0, pad=14)
        right_wrap.addWidget(self._reg_text(label("", "sectionTitle"), "params.server_section"))
        right_wrap.addSpacing(8)

        rg = QGridLayout()
        rg.setHorizontalSpacing(12)
        rg.setVerticalSpacing(7)
        rg.setColumnStretch(1, 1)

        self.model_id_edit = QLineEdit()
        self.model_id_edit.setPlaceholderText("strata-local")
        self.model_id_edit.textChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.model_id"), 0, 0)
        rg.addWidget(self.model_id_edit, 0, 1)

        self.model_name_edit = QLineEdit()
        self._reg_ph(self.model_name_edit, "params.model_name_ph")
        self.model_name_edit.textChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.model_name"), 1, 0)
        rg.addWidget(self.model_name_edit, 1, 1)

        self.host_combo = QComboBox()
        self.host_combo.setEditable(True)
        self.host_combo.addItems(["127.0.0.1", "0.0.0.0"])
        self._attach_combo_arrow(self.host_combo)
        self.host_combo.currentTextChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.host"), 2, 0)
        rg.addWidget(self.host_combo, 2, 1)

        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.valueChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.port"), 3, 0)
        rg.addWidget(self.port_spin, 3, 1)

        self.apikey_edit = QLineEdit()
        self._reg_ph(self.apikey_edit, "params.api_key_ph")
        self.apikey_edit.textChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.api_key"), 4, 0)
        rg.addWidget(self.apikey_edit, 4, 1)

        self.mtp_chk = QCheckBox("MTP (--mtp)")
        self.mtp_chk.toggled.connect(self._on_draft_toggle)
        self.df2_chk = QCheckBox("DFlash2 (--draft dflash2)")
        self.df2_chk.toggled.connect(self._on_draft_toggle)
        draft_row = box(row=True, gap=14)
        draft_row.addWidget(self.mtp_chk)
        draft_row.addWidget(self.df2_chk)
        draft_row.addStretch(1)
        rg.addLayout(draft_row, 5, 0, 1, 2)

        self.spec_spin = QSpinBox()
        self.spec_spin.setRange(0, 12)
        self.spec_spin.valueChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.spec_window"), 6, 0)
        rg.addWidget(self.spec_spin, 6, 1)

        self.spec_p_spin = QDoubleSpinBox()
        self.spec_p_spin.setRange(0.0, 1.0)
        self.spec_p_spin.setSingleStep(0.05)
        self.spec_p_spin.setDecimals(2)
        self.spec_p_spin.valueChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.spec_min_p"), 7, 0)
        rg.addWidget(self.spec_p_spin, 7, 1)

        self.df2_conf_spin = QDoubleSpinBox()
        self.df2_conf_spin.setRange(0.0, 1.0)
        self.df2_conf_spin.setSingleStep(0.05)
        self.df2_conf_spin.setDecimals(2)
        self._reg_tip(self.df2_conf_spin, "params.df2_conf_tip")
        self.df2_conf_spin.valueChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.df2_conf"), 8, 0)
        rg.addWidget(self.df2_conf_spin, 8, 1)

        self.df2_native_chk = QCheckBox("")
        self._reg_text(self.df2_native_chk, "params.df2_native")
        self._reg_tip(self.df2_native_chk, "params.df2_native_tip")
        self.df2_native_chk.toggled.connect(self._on_field_changed)
        rg.addWidget(self.df2_native_chk, 9, 0, 1, 2)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(0, 64)
        self._reg_special(self.workers_spin, "params.auto")
        self.workers_spin.valueChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.cpu_threads"), 10, 0)
        rg.addWidget(self.workers_spin, 10, 1)

        self.idle_spin = QSpinBox()
        self.idle_spin.setRange(0, 86400)
        self.idle_spin.setSingleStep(60)
        self._reg_suffix(self.idle_spin, "params.unit_sec")
        self._reg_special(self.idle_spin, "params.off")
        self.idle_spin.valueChanged.connect(self._on_field_changed)
        rg.addWidget(self._reg_text(label("", "muted"), "params.idle_unload"), 11, 0)
        rg.addWidget(self.idle_spin, 11, 1)

        right_wrap.addLayout(rg)
        right_wrap.addStretch(1)
        cols.addWidget(right_card, 1)
        lay.addLayout(cols)

        # Behavior flags strip
        flags_card = frame("subcard")
        chk_row = box(flags_card, row=True, gap=18, pad=12)
        self.any_model_chk = QCheckBox("")
        self._reg_text(self.any_model_chk, "params.any_model")
        self.any_model_chk.toggled.connect(self._on_field_changed)
        self.open_chk = QCheckBox("")
        self._reg_text(self.open_chk, "params.open_browser")
        self.open_chk.toggled.connect(self._on_field_changed)
        self.monitor_chk = QCheckBox("")
        self._reg_text(self.monitor_chk, "params.api_monitor")
        self.monitor_chk.toggled.connect(self._on_field_changed)
        chk_row.addWidget(self.any_model_chk)
        chk_row.addWidget(self.open_chk)
        chk_row.addWidget(self.monitor_chk)
        chk_row.addStretch(1)
        lay.addWidget(flags_card)

        # Advanced overrides card
        adv_card = frame("subcard")
        ag = QGridLayout(adv_card)
        ag.setContentsMargins(14, 12, 14, 12)
        ag.setHorizontalSpacing(12)
        ag.setVerticalSpacing(8)
        ag.setColumnStretch(1, 1)
        ag.setColumnStretch(3, 1)

        self.prompt_cache_spin = QSpinBox()
        self.prompt_cache_spin.setRange(0, 64)
        self.prompt_cache_spin.valueChanged.connect(self._on_field_changed)
        ag.addWidget(self._reg_text(label("", "muted"), "params.prompt_cache"), 0, 0)
        ag.addWidget(self.prompt_cache_spin, 0, 1)

        self.conv_cache_spin = QSpinBox()
        self.conv_cache_spin.setRange(0, 32768)
        self.conv_cache_spin.setSingleStep(256)
        self._reg_suffix(self.conv_cache_spin, "params.unit_mib")
        self.conv_cache_spin.valueChanged.connect(self._on_field_changed)
        ag.addWidget(self._reg_text(label("", "muted"), "params.conv_cache"), 0, 2)
        ag.addWidget(self.conv_cache_spin, 0, 3)

        self.extra_args_edit = QLineEdit()
        self.extra_args_edit.setObjectName("monoInput")
        self._reg_ph(self.extra_args_edit, "params.extra_args_ph")
        self.extra_args_edit.textChanged.connect(self._on_field_changed)
        ag.addWidget(self._reg_text(label("", "muted"), "params.extra_args"), 1, 0)
        ag.addWidget(self.extra_args_edit, 1, 1, 1, 3)

        self.extra_env_edit = QPlainTextEdit()
        self.extra_env_edit.setObjectName("envbox")
        self._reg_ph(self.extra_env_edit, "params.extra_env_ph")
        self.extra_env_edit.textChanged.connect(self._on_field_changed)
        env_lbl = self._reg_text(label("", "muted"), "params.extra_env")
        env_lbl.setContentsMargins(0, 8, 0, 0)
        ag.addWidget(env_lbl, 2, 0, Qt.AlignTop)
        ag.addWidget(self.extra_env_edit, 2, 1, 1, 3)
        lay.addWidget(adv_card)

        # Command preview with quick copy button
        cmd_hdr = box(row=True, gap=8)
        cmd_hdr.addWidget(self._reg_text(label("", "sectionTitle"), "params.cmd_section"))
        cmd_hdr.addStretch(1)
        self.copy_cmd_btn = self._btn(
            "",
            self._copy_cmd_preview,
            "copy",
            tip="",
        )
        self._reg_text(self.copy_cmd_btn, "params.copy_cmd")
        self._reg_tip(self.copy_cmd_btn, "params.copy_cmd_tip")
        cmd_hdr.addWidget(self.copy_cmd_btn)
        lay.addLayout(cmd_hdr)

        self.cmd_preview = QPlainTextEdit()
        self.cmd_preview.setObjectName("cmdbox")
        self.cmd_preview.setReadOnly(True)
        lay.addWidget(self.cmd_preview)

        return self._scroll_wrap(inner)

    def _build_connect_tab(self) -> QWidget:
        w = QWidget()
        lay = box(w, gap=12, pad=16)

        # Clickable copyable endpoint cards (responsive 3-column grid, never overflows)
        ep_grid = QGridLayout()
        ep_grid.setHorizontalSpacing(10)
        ep_grid.setVerticalSpacing(4)
        for col, (key, caption) in enumerate(
            (("web", "Web UI"), ("openai", "OpenAI API"), ("anthropic", "Anthropic API"))
        ):
            ep_grid.setColumnStretch(col, 1)
            ep_grid.addWidget(label(caption, "fieldLabel"), 0, col)
            b = self._btn(
                "",
                lambda checked=False, k=key: self._copy_endpoint(k),
                "copy",
                "endpointBtn",
                icon_role="icon_muted",
                icon_size=14,
                tip=tr("connect.ep_tip", self.lang, caption=caption),
            )
            ep_grid.addWidget(b, 1, col)
            self._endpoint_btns[key] = (b, caption)
        lay.addLayout(ep_grid)

        prow = box(row=True, gap=8)
        self.snippet_btns: dict[str, QPushButton] = {}
        for key, title in (
            ("opencode", "OpenCode"),
            ("custom", "Custom API"),
            ("python", "Python"),
            ("typescript", "TypeScript"),
            ("rust", "Rust"),
        ):
            b = self._btn(
                title,
                lambda checked=False, k=key: self._select_snippet(k),
                style="pill",
                checkable=True,
            )
            prow.addWidget(b)
            self.snippet_btns[key] = b
        prow.addStretch(1)
        self.opencode_write_btn = self._btn("", self._write_opencode, "save")
        self._reg_text(self.opencode_write_btn, "connect.write_opencode")
        prow.addWidget(self.opencode_write_btn)
        self.copy_snippet_btn = self._btn(
            "",
            self._copy_snippet,
            "copy",
            "primary",
            icon_role="cta_ink",
        )
        self._reg_text(self.copy_snippet_btn, "connect.copy")
        prow.addWidget(self.copy_snippet_btn)
        lay.addLayout(prow)

        self.snippet_view = QPlainTextEdit()
        self.snippet_view.setReadOnly(True)
        lay.addWidget(self.snippet_view, 1)

        lay.addWidget(self._reg_text(label("", "hint", True), "connect.hint"))
        return w

    def _build_log_tab(self) -> QWidget:
        w = QWidget()
        lay = box(w, gap=10, pad=16)
        top = box(row=True, gap=10)
        self.autoscroll_chk = QCheckBox("")
        self._reg_text(self.autoscroll_chk, "log.autoscroll")
        self.autoscroll_chk.setChecked(True)
        top.addWidget(self.autoscroll_chk)
        self.log_count_chip = label(tr("log.lines", self.lang, n=0), "metaChip")
        top.addWidget(self.log_count_chip)
        top.addStretch(1)
        self.copy_log_btn = self._btn("", self._copy_log, "copy")
        self._reg_text(self.copy_log_btn, "log.copy")
        top.addWidget(self.copy_log_btn)
        clear_log_btn = self._btn("", self._clear_log, "clear")
        self._reg_text(clear_log_btn, "log.clear")
        top.addWidget(clear_log_btn)
        lay.addLayout(top)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self._reg_ph(self.log_view, "log.placeholder")
        lay.addWidget(self.log_view, 1)
        return w

    # ------------------------------------------------------------ Library management
    def _cat_attr(self, cat: str) -> str:
        return {
            "packs": "pack_dir",
            "tokenizers": "tokenizer_dir",
            "checkpoints": "native_gguf",
            "ple": "ple_gguf",
            "dense_overlays": "dense_gguf",
            "embeddings": "embd_gguf",
            "mtp": "mtp_dir",
            "dflash2": "dflash2_pack",
            "profiles": "expert_profile",
            "vision": "vision_gguf",
        }[cat]

    def _pick_models_dir(self):
        start = str(resolve_models_dir(self.cfg))
        path = QFileDialog.getExistingDirectory(self, tr("options.pick_models_dialog", self.lang), start)
        if not path:
            return
        try:
            if Path(path).resolve() == default_models_dir().resolve():
                self.cfg.models_dir = ""
            else:
                self.cfg.models_dir = path
        except OSError:
            self.cfg.models_dir = path
        self._rescan_library(keep_selection=True)
        save_last_state(self.cfg)
        self._refresh_cmd_preview()
        self._refresh_snippets()

    def _open_models_dir(self):
        md = resolve_models_dir(self.cfg)
        if md.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(md)))
        else:
            QMessageBox.information(
                self, tr("tray.open_missing_title", self.lang), tr("tray.open_missing_msg", self.lang)
            )

    def _create_missing_dirs(self):
        md = resolve_models_dir(self.cfg)
        try:
            created = ensure_library_dirs(md)
            self._rescan_library(keep_selection=True)
            self._set_foot_key("tray.created_dirs_status", count=len(created))
        except Exception as e:
            QMessageBox.warning(
                self,
                tr("tray.open_missing_title", self.lang),
                tr("tray.create_dirs_error", self.lang, err=e),
            )

    def _rescan_library(self, keep_selection: bool = True):
        if not self.cfg.models_dir.strip():
            try:
                ensure_library_dirs(default_models_dir())
            except OSError:
                pass
        md = resolve_models_dir(self.cfg)
        if not md.is_dir():
            self.library = None
            self.tray_title.setText(tr("tray.empty_title", self.lang))
            self.tray_path.setText("")
            self.tray_sub.setText(tr("tray.categories_hint", self.lang, cats=", ".join(CATEGORY_NAMES)))
            set_prop(self.tray, "loaded", False)
            self.library_notice.setText(tr("tray.notice_no_dir", self.lang))
            self.notice_row.setVisible(True)
            self.create_dirs_btn.setVisible(False)
            self._populate_combos(None, keep_selection)
            return

        lib = scan_library(md)
        self.library = lib
        self.tray_title.setText(lib.root.name)
        self.tray_path.setText(str(lib.root))
        self.tray_path.setToolTip(str(lib.root))
        summary = lib.summary_text()
        self.tray_sub.setText(summary)
        self.tray_sub.setToolTip(summary)
        set_prop(self.tray, "loaded", True)

        notes = []
        if lib.missing_dirs:
            notes.append(tr("tray.notice_missing_dirs", self.lang, dirs=", ".join(lib.missing_dirs)))
        if lib.ignored_root_files:
            sample = ", ".join(lib.ignored_root_files[:4])
            more = f" (+{len(lib.ignored_root_files) - 4})" if len(lib.ignored_root_files) > 4 else ""
            notes.append(
                tr(
                    "tray.notice_ignored_files",
                    self.lang,
                    count=len(lib.ignored_root_files),
                    sample=sample,
                    more=more,
                )
            )
        notice_text = " · ".join(notes)
        self.library_notice.setText(notice_text)
        self.notice_row.setVisible(bool(notice_text))
        self.create_dirs_btn.setVisible(bool(lib.missing_dirs))
        self._populate_combos(lib, keep_selection)

    def _populate_combos(self, lib: ModelLibrary | None, keep_selection: bool):
        was_sync = self._syncing
        self._syncing = True
        try:
            for cat, combo in self.cat_combos.items():
                attr = self._cat_attr(cat)
                current = getattr(self.cfg, attr, "") if keep_selection else ""
                combo.clear()
                if cat == "tokenizers":
                    combo.addItem(tr("combo.auto_tok", self.lang), "")
                else:
                    combo.addItem(tr("combo.none", self.lang), "")

                items = lib.get(cat) if lib else []
                for p in items:
                    stored = to_stored_path(str(p), str(resolve_models_dir(self.cfg)))
                    combo.addItem(p.name, stored)

                target_idx = 0
                if current:
                    norm_cur = current.replace("\\", "/")
                    for i in range(combo.count()):
                        data = str(combo.itemData(i) or "").replace("\\", "/")
                        if data and (data == norm_cur or Path(data).name == Path(norm_cur).name):
                            target_idx = i
                            break
                combo.setCurrentIndex(target_idx)
        finally:
            self._syncing = was_sync
        self._apply_embd_enabled()
        self._apply_vision_enabled()

    def _apply_embd_enabled(self):
        self.cat_combos["embeddings"].setEnabled(not self.embd_same_chk.isChecked())

    def _apply_vision_enabled(self):
        has_vis = bool(str(self.cat_combos["vision"].currentData() or "").strip())
        self.vision_gpu_chk.setEnabled(has_vis)
        self.vision_max_tokens_spin.setEnabled(has_vis)

    def _on_embd_same_toggled(self):
        self._apply_embd_enabled()
        self._on_field_changed()

    def _set_draft_mode(self, mode: str) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.mtp_chk.setChecked(mode == "mtp")
            self.df2_chk.setChecked(mode == "dflash2")
        finally:
            self._syncing = False
        self._apply_draft_enabled()
        self._on_field_changed()

    def _on_draft_toggle(self):
        if self._syncing:
            return
        sender = self.sender()
        self._syncing = True
        try:
            if sender is self.df2_chk and self.df2_chk.isChecked():
                self.mtp_chk.setChecked(False)
            elif sender is self.mtp_chk and self.mtp_chk.isChecked():
                self.df2_chk.setChecked(False)
        finally:
            self._syncing = False
        self._apply_draft_enabled()
        self._on_field_changed()

    def _apply_draft_enabled(self):
        use_df2 = self.df2_chk.isChecked()
        use_mtp = self.mtp_chk.isChecked() and not use_df2
        mode = "dflash2" if use_df2 else ("mtp" if use_mtp else "off")
        for k, b in self.draft_mode_btns.items():
            b.setChecked(k == mode)
        self.df2_conf_spin.setEnabled(use_df2)
        self.df2_native_chk.setEnabled(use_df2)
        self.spec_p_spin.setEnabled(not use_df2)

    def _on_category_changed(self, cat: str):
        if self._syncing:
            return
        combo = self.cat_combos[cat]
        val = str(combo.currentData() or "")
        setattr(self.cfg, self._cat_attr(cat), val)
        if cat == "vision":
            self._apply_vision_enabled()

        # Auto-update model_id if empty or still matching previous auto-derived id
        if cat in ("checkpoints", "packs") and val:
            suggested = clean_model_id(Path(val).name)
            cur_id = self.model_id_edit.text().strip()
            if not cur_id or cur_id in ("strata-local", self._last_auto_model_id):
                self._syncing = True
                self.model_id_edit.setText(suggested)
                self._syncing = False
                self._last_auto_model_id = suggested

        self._on_field_changed()

    # ------------------------------------------------------------ Tabs & UI sync
    def _switch_tab(self, idx: int):
        self.stack.setCurrentIndex(idx)
        for i, b in enumerate(self.tab_buttons):
            b.setChecked(i == idx)
        self._refresh_tab_icons()
        if idx == 3:
            self._refresh_snippets()
        elif idx == 2:
            self._refresh_cmd_preview()

    def _select_snippet(self, key: str):
        self.active_snippet = key
        for k, b in self.snippet_btns.items():
            b.setChecked(k == key)
        self.opencode_write_btn.setVisible(key == "opencode")
        self._refresh_snippets()

    def _load_into_ui(self, cfg: LaunchConfig):
        self._syncing = True
        try:
            self.cfg = cfg
            self.embd_same_chk.setChecked(cfg.embd_same_as_dense)
            self.vision_gpu_chk.setChecked(cfg.vision_gpu)
            self.vision_max_tokens_spin.setValue(cfg.vision_max_tokens)
            self.ctx_spin.setValue(cfg.max_context)
            idx = self.kv_combo.findText(cfg.kv_type)
            self.kv_combo.setCurrentIndex(max(0, idx))
            self.kv_res_spin.setValue(cfg.kv_resident)
            self.kv_grow_chk.setChecked(cfg.kv_grow)
            self.prefill_spin.setValue(cfg.prefill)
            self.budget_spin.setValue(cfg.resident_budget_gib)
            self.expert_spin.setValue(cfg.expert_cache)
            self.ram_keep_spin.setValue(cfg.ram_keep_gib)
            self.vram_res_spin.setValue(cfg.vram_reserve_mib)
            pidx = self.ple_io_combo.findText(cfg.ple_io)
            self.ple_io_combo.setCurrentIndex(max(0, pidx))

            self.model_id_edit.setText(cfg.model_id)
            self.model_name_edit.setText(cfg.model_name)
            self.host_combo.setCurrentText(cfg.host)
            self.port_spin.setValue(cfg.port)
            self.apikey_edit.setText(cfg.api_key)
            self.mtp_chk.setChecked(cfg.use_mtp and not cfg.use_dflash2)
            self.df2_chk.setChecked(cfg.use_dflash2)
            self.df2_conf_spin.setValue(cfg.dflash2_conf)
            self.df2_native_chk.setChecked(cfg.dflash2_native_head)
            self.spec_spin.setValue(cfg.spec)
            self.spec_p_spin.setValue(cfg.spec_min_p)
            self._apply_draft_enabled()
            self.workers_spin.setValue(cfg.pool_workers)
            self.idle_spin.setValue(cfg.idle_unload_s)
            self.any_model_chk.setChecked(cfg.any_model)
            self.open_chk.setChecked(cfg.open_browser)
            self.monitor_chk.setChecked(cfg.api_monitor)
            self.prompt_cache_spin.setValue(cfg.prompt_cache)
            self.conv_cache_spin.setValue(cfg.conversation_cache_mib)
            self.extra_args_edit.setText(cfg.extra_args)
            self.extra_env_edit.setPlainText(cfg.extra_env)
        finally:
            self._syncing = False
        self._rescan_library(keep_selection=True)
        self._select_snippet(self.active_snippet)
        self._refresh_cmd_preview()
        self._update_session_chip()

    def _read_from_ui(self) -> LaunchConfig:
        for cat, combo in self.cat_combos.items():
            setattr(self.cfg, self._cat_attr(cat), str(combo.currentData() or ""))
        self.cfg.embd_same_as_dense = self.embd_same_chk.isChecked()
        self.cfg.vision_gpu = self.vision_gpu_chk.isChecked()
        self.cfg.vision_max_tokens = self.vision_max_tokens_spin.value()

        self.cfg.max_context = self.ctx_spin.value()
        self.cfg.kv_type = self.kv_combo.currentText()
        self.cfg.kv_resident = self.kv_res_spin.value()
        self.cfg.kv_grow = self.kv_grow_chk.isChecked()
        self.cfg.prefill = self.prefill_spin.value()
        self.cfg.resident_budget_gib = self.budget_spin.value()
        self.cfg.expert_cache = self.expert_spin.value()
        self.cfg.ram_keep_gib = self.ram_keep_spin.value()
        self.cfg.vram_reserve_mib = self.vram_res_spin.value()
        self.cfg.ple_io = self.ple_io_combo.currentText()

        self.cfg.model_id = self.model_id_edit.text().strip() or "strata-local"
        self.cfg.model_name = self.model_name_edit.text().strip()
        self.cfg.host = self.host_combo.currentText().strip() or "127.0.0.1"
        self.cfg.port = self.port_spin.value()
        self.cfg.api_key = self.apikey_edit.text().strip()
        self.cfg.use_mtp = self.mtp_chk.isChecked()
        self.cfg.use_dflash2 = self.df2_chk.isChecked()
        self.cfg.dflash2_conf = self.df2_conf_spin.value()
        self.cfg.dflash2_native_head = self.df2_native_chk.isChecked()
        self.cfg.spec = self.spec_spin.value()
        self.cfg.spec_min_p = self.spec_p_spin.value()
        self.cfg.pool_workers = self.workers_spin.value()
        self.cfg.idle_unload_s = self.idle_spin.value()
        self.cfg.any_model = self.any_model_chk.isChecked()
        self.cfg.open_browser = self.open_chk.isChecked()
        self.cfg.api_monitor = self.monitor_chk.isChecked()
        self.cfg.prompt_cache = self.prompt_cache_spin.value()
        self.cfg.conversation_cache_mib = self.conv_cache_spin.value()
        self.cfg.extra_args = self.extra_args_edit.text()
        self.cfg.extra_env = self.extra_env_edit.toPlainText()
        return self.cfg

    def _on_field_changed(self):
        if self._syncing:
            return
        self._read_from_ui()
        self._refresh_cmd_preview()
        self._refresh_snippets()
        self._update_session_chip()
        try:
            save_last_state(self.cfg)
        except Exception:
            pass

    def _update_session_chip(self) -> None:
        mid = effective_model_id(self.cfg)
        if len(mid) > 26:
            mid = mid[:23] + "…"
        chip_txt = f"{mid} · :{self.cfg.port}"
        tip_txt = f"Model ID: {effective_model_id(self.cfg)}\nURL: {base_root_url(self.cfg)}"
        self.session_chip.setText(chip_txt)
        self.session_chip.setToolTip(tip_txt)
        if hasattr(self, "model_pill"):
            self.model_pill.setText(mid)
            self.model_pill.setToolTip(tip_txt)

    def _refresh_cmd_preview(self):
        try:
            self.cmd_preview.setPlainText(format_command_preview(self.cfg))
        except Exception as e:
            self.cmd_preview.setPlainText(tr("params.cmd_error", self.lang, err=e))

    def _endpoint_urls(self) -> dict[str, str]:
        root = base_root_url(self.cfg)
        return {
            "web": root,
            "openai": openai_base_url(self.cfg),
            "anthropic": root,
        }

    def _refresh_snippets(self):
        builder = SNIPPET_BUILDERS.get(self.active_snippet, SNIPPET_BUILDERS["opencode"])
        self.snippet_view.setPlainText(builder(self.cfg))
        urls = self._endpoint_urls()
        for key, (b, _caption) in self._endpoint_btns.items():
            b.setText(f" {urls[key]}")

    def _update_engine_status_hint(self):
        t = palette(self.theme_name)
        exe = resolve_engine_exe(self.cfg)
        term = bundled_terminal_dir()
        if exe.is_file() and term:
            self.engine_chip.setText(f" {exe.name}")
            self.engine_chip.setIcon(icon("check", t["secondary"], 13))
            self.engine_chip.setIconSize(QSize(13, 13))
            self.engine_chip.setToolTip(tr("engine.ready_tip", self.lang, exe=exe))
            set_prop(self.engine_chip, "ok", True)
        elif not exe.is_file():
            self.engine_chip.setText(tr("engine.missing", self.lang))
            self.engine_chip.setIcon(icon("alert", t["amber"], 14))
            self.engine_chip.setIconSize(QSize(14, 14))
            self.engine_chip.setToolTip(tr("engine.missing_tip", self.lang, exe=exe))
            set_prop(self.engine_chip, "ok", False)
        else:
            self.engine_chip.setText(tr("engine.no_serve", self.lang))
            self.engine_chip.setIcon(icon("alert", t["amber"], 14))
            self.engine_chip.setIconSize(QSize(14, 14))
            self.engine_chip.setToolTip(tr("engine.no_serve_tip", self.lang))
            set_prop(self.engine_chip, "ok", False)

    # ------------------------------------------------------------ Profiles
    def _refresh_profiles(self):
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem(tr("profile.current_session", self.lang), "")
        for p in list_profiles():
            self.profile_combo.addItem(p.stem, str(p))
        cur_idx = self.profile_combo.findText(self.cfg.profile_name) if self.cfg.profile_name else -1
        if cur_idx > 0:
            self.profile_combo.setCurrentIndex(cur_idx)
        else:
            self.profile_combo.setCurrentIndex(0)
        self.profile_combo.blockSignals(False)
        self._update_delete_profile_state()

    def _update_delete_profile_state(self) -> None:
        has_saved = bool(self.profile_combo.itemData(self.profile_combo.currentIndex()))
        self.delete_profile_btn.setEnabled(has_saved)

    def _on_profile_selected(self, idx: int):
        self._update_delete_profile_state()
        path_str = self.profile_combo.itemData(idx)
        if not path_str:
            return
        try:
            data = load_json(Path(path_str))
            cfg = LaunchConfig.from_dict(data)
            if not cfg.models_dir and self.cfg.models_dir:
                cfg.models_dir = self.cfg.models_dir
            self._load_into_ui(cfg)
            save_last_state(cfg)
            self._update_engine_status_hint()
        except Exception as e:
            QMessageBox.warning(
                self,
                tr("profile.load_error_title", self.lang),
                tr("profile.load_error_msg", self.lang, err=e),
            )

    def _save_profile(self):
        self._read_from_ui()
        if not self.cfg.profile_name or self.cfg.profile_name == "Новый профиль":
            self._save_profile_as()
            return
        path = save_profile(self.cfg)
        save_last_state(self.cfg)
        self._refresh_profiles()
        self._set_foot_key("profile.saved_status", name=path.name)

    def _save_profile_as(self):
        self._read_from_ui()
        name, ok = QInputDialog.getText(
            self,
            tr("profile.save_dialog_title", self.lang),
            tr("profile.save_dialog_prompt", self.lang),
            text=self.cfg.profile_name,
        )
        if not ok or not name.strip():
            return
        self.cfg.profile_name = name.strip()
        path = save_profile(self.cfg)
        save_last_state(self.cfg)
        self._refresh_profiles()
        self._set_foot_key("profile.saved_status", name=path.name)

    def _delete_profile(self):
        idx = self.profile_combo.currentIndex()
        path_str = self.profile_combo.itemData(idx)
        if not path_str:
            return
        p = Path(path_str)
        ans = QMessageBox.question(
            self,
            tr("profile.delete_dialog_title", self.lang),
            tr("profile.delete_dialog_msg", self.lang, name=p.stem),
        )
        if ans == QMessageBox.Yes:
            p.unlink(missing_ok=True)
            self.cfg.profile_name = ""
            save_last_state(self.cfg)
            self._refresh_profiles()
            self._set_foot_key("profile.deleted_status", name=p.stem)

    # ------------------------------------------------------------ Options / actions
    def _open_options(self):
        dlg = OptionsDialog(self)
        if dlg.exec() == QDialog.Accepted:
            self.cfg.models_dir = dlg.models_dir.text().strip()
            self.cfg.engine_exe = dlg.engine.text().strip()
            self._apply_language(dlg.selected_language(), persist=True)
            self._apply_theme(dlg.selected_theme(), persist=True)
            self._rescan_library(keep_selection=True)
            save_last_state(self.cfg)
            self._refresh_cmd_preview()
            self._refresh_snippets()
            self._update_engine_status_hint()

    def _copy_endpoint(self, key: str):
        url = self._endpoint_urls()[key]
        QGuiApplication.clipboard().setText(url)
        b, _caption = self._endpoint_btns[key]
        b.setText(f" {tr('connect.copied', self.lang)}")
        QTimer.singleShot(1200, self._refresh_snippets)

    def _copy_cmd_preview(self):
        QGuiApplication.clipboard().setText(self.cmd_preview.toPlainText())
        self.copy_cmd_btn.setText(tr("connect.copied", self.lang))
        QTimer.singleShot(1300, lambda: self.copy_cmd_btn.setText(tr("params.copy_cmd", self.lang)))

    def _copy_snippet(self):
        QGuiApplication.clipboard().setText(self.snippet_view.toPlainText())
        self.copy_snippet_btn.setText(tr("connect.copied", self.lang))
        QTimer.singleShot(1400, lambda: self.copy_snippet_btn.setText(tr("connect.copy", self.lang)))

    def _copy_log(self):
        QGuiApplication.clipboard().setText(self.log_view.toPlainText())
        self.copy_log_btn.setText(tr("connect.copied", self.lang))
        QTimer.singleShot(1300, lambda: self.copy_log_btn.setText(tr("log.copy", self.lang)))

    def _clear_log(self):
        self.log_view.clear()
        self._log_lines = 0
        self._warn_lines = 0
        self._update_log_counters()

    def _update_log_counters(self):
        n = self._log_lines
        self.log_count_chip.setText(tr("log.lines", self.lang, n=n))
        if hasattr(self, "console_view"):
            self.console_view.set_log_counts(n, self._warn_lines)

    def _write_opencode(self):
        self._read_from_ui()
        target = Path.home() / ".config" / "opencode" / "opencode.json"
        ans = QMessageBox.question(
            self,
            tr("connect.oc_title", self.lang),
            tr("connect.oc_confirm", self.lang, target=target),
        )
        if ans != QMessageBox.Yes:
            return
        try:
            dest, backup = write_opencode_config(self.cfg, target)
            msg = tr("connect.oc_updated", self.lang, dest=dest)
            if backup:
                msg += tr("connect.oc_backup", self.lang, name=backup.name)
            QMessageBox.information(self, "OpenCode", msg)
        except Exception as e:
            QMessageBox.warning(self, "OpenCode", tr("connect.oc_error", self.lang, err=e))

    def _open_chat(self):
        url = self.active_url or base_root_url(self.cfg)
        QDesktopServices.openUrl(QUrl(url))

    # ------------------------------------------------------------ Server lifecycle
    def _set_state(self, state: str, text_key: str, **kwargs):
        self.server_state = state
        self._update_status_pill()
        set_prop(self.status_pill, "state", state)
        if hasattr(self, "model_pill"):
            set_prop(self.model_pill, "state", state)
        self._set_foot_key(text_key, **kwargs)
        if state == "loading":
            self.progress.setRange(0, 0)
            self.telemetry_timer.setInterval(1000)
        elif state == "running":
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.telemetry_timer.setInterval(1000)
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.telemetry_timer.setInterval(2600)
            if hasattr(self, "console_view"):
                self.console_view.set_stopped_state(self.cfg.max_context)
        running = state in ("loading", "running")
        self.open_chat_btn.setEnabled(state == "running")
        self.run_btn.setText(tr("foot.stop" if running else "foot.start", self.lang))
        self._refresh_run_button_style()
        if self.theme_name in ("eva01", "eva02"):
            self._eva_sync_glow_frame()

    def _append_log(self, text: str):
        if not text:
            return
        cleaned = text.rstrip("\r\n")
        self.log_view.appendPlainText(cleaned)
        lines = cleaned.splitlines()
        self._log_lines = min(4000, self._log_lines + max(1, len(lines)))
        for ln in lines:
            low = ln.lower()
            if "warn" in low or "error" in low or "err:" in low or "fail" in low:
                self._warn_lines += 1
        self._update_log_counters()
        if lines and self.server_state in ("loading", "error"):
            self.console_footer.set_ticker(lines[-1][:140])
        if self.autoscroll_chk.isChecked():
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _toggle_server(self):
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            self._stop_server()
        else:
            self._start_server()

    def _start_server(self):
        self._read_from_ui()
        errors = validate_config(self.cfg)
        if errors:
            QMessageBox.warning(
                self, tr("srv.check_settings", self.lang), "\n".join(f"• {e}" for e in errors)
            )
            return
        if bundled_terminal_dir() is None:
            QMessageBox.warning(
                self,
                tr("srv.no_serve_title", self.lang),
                tr("srv.no_serve_msg", self.lang),
            )
            return

        save_last_state(self.cfg)
        self._stopping = False
        run_dir = Path(tempfile.gettempdir()) / "strata-studio"
        run_dir.mkdir(parents=True, exist_ok=True)
        self.active_cfg_path = run_dir / "active-config.json"
        self.active_log_path = run_dir / "engine.log"
        save_json(self.active_cfg_path, build_serve_config(self.cfg, self.active_log_path))
        self.active_url = base_root_url(self.cfg)

        cli_args = build_server_cli_args(self.cfg, self.active_cfg_path)
        if getattr(sys, "frozen", False):
            program = sys.executable
            full_args = ["--serve-worker"] + cli_args
        else:
            program = sys.executable
            full_args = [str(Path(__file__).resolve()), "--serve-worker"] + cli_args

        self._clear_log()
        self._append_log(tr("log.starting", self.lang, url=self.active_url))
        self._append_log(tr("log.config", self.lang, path=self.active_cfg_path))
        self._switch_tab(0)
        self.console_view.select_panel_tab(4)  # Show Logs while booting; switches to Slots when live

        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.setWorkingDirectory(str(app_root()))
        self.proc.readyReadStandardOutput.connect(self._on_proc_output)
        self.proc.finished.connect(self._on_proc_finished)
        self.proc.start(program, full_args)
        if not self.proc.waitForStarted(4000):
            self._set_state("error", "srv.spawn_error")
            self.proc = None
            return
        self._set_state("loading", "srv.loading", url=self.active_url)
        self.health_timer.start()

    def _stop_server(self):
        self.health_timer.stop()
        self._stopping = True
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            pid = int(self.proc.processId())
            self._append_log(tr("log.stopping", self.lang, pid=pid))
            kill_process_tree(pid, timeout_s=4.0)
            self.proc.waitForFinished(3000)
        self.proc = None
        self._set_state("stopped", "srv.stopped")

    def _on_proc_output(self):
        if not self.proc:
            return
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in data.splitlines():
            self._append_log(line)

    def _on_proc_finished(self, code: int, _status):
        self.health_timer.stop()
        self._on_proc_output()
        self.proc = None
        if self._stopping:
            self._set_state("stopped", "srv.stopped")
        else:
            self._set_state("error", "srv.exited", code=code)

    def _poll_health(self):
        if self._health_busy or not self.active_url:
            return
        self._health_busy = True
        url = f"{self.active_url}/health"

        def worker():
            ok = False
            msg = ""
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    ok = resp.status == 200
                    msg = body[:120]
            except Exception as e:
                msg = str(e)
            self.health_signal.emit(ok, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _on_health(self, ok: bool, _msg: str):
        self._health_busy = False
        if not self.proc or self.proc.state() == QProcess.NotRunning:
            return
        if ok and self.server_state == "loading":
            self._set_state("running", "srv.running", url=self.active_url)
            self.console_view.select_panel_tab(2)  # Jump straight to Slots telemetry view!
            self._poll_telemetry()

    def _poll_telemetry(self):
        if self._telemetry_busy:
            return
        self._telemetry_busy = True
        self._telemetry_tick += 1
        running = self.server_state in ("running", "loading") and bool(self.active_url)
        base_url = self.active_url
        api_key = self.cfg.api_key
        want_heat = running and (self._telemetry_tick == 1 or self._telemetry_tick % 8 == 0)
        want_local_hw = (not running) or (self._telemetry_tick % 3 == 0)

        def worker():
            try:
                if running:
                    snap = fetch_server_snapshot(
                        base_url,
                        api_key=api_key,
                        include_expert_heat=want_heat,
                        include_local_hw=want_local_hw,
                    )
                else:
                    snap = {"ok": False, "metrics": None, "expert_heat": None, "local_hw": probe_local_hardware()}
            except Exception:
                snap = {"ok": False, "metrics": None, "expert_heat": None, "local_hw": None}
            self.telemetry_signal.emit(snap)

        threading.Thread(target=worker, daemon=True).start()

    def _on_telemetry(self, snap: dict):
        self._telemetry_busy = False
        if not hasattr(self, "console_view"):
            return
        ticker, totals = self.console_view.apply_snapshot(snap, self.server_state, self.cfg.max_context)
        if ticker and self.server_state == "running":
            self.console_footer.set_ticker(ticker)
        if totals:
            self.console_footer.set_totals(totals)

    def closeEvent(self, event):
        self.telemetry_timer.stop()
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            self._stop_server()
        try:
            save_last_state(self._read_from_ui())
        except Exception:
            pass
        event.accept()


def main():
    if load_ui_theme() == "minimal":
        QApplication.setAttribute(Qt.AA_UseSoftwareOpenGL, True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    load_fonts()
    win = StrataStudio()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
