"""Dense Converter Studio: PySide6 desktop GUI using Strata Studio's design system."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
REPO_ROOT = HERE.parent if HERE.name == "dense_converter" else HERE
STUDIO_DIR = REPO_ROOT / "strata-studio"

# Reuse Strata Studio's design system (ui.art, fonts, SVG icons, 3D hardware plates)
if not getattr(sys, "frozen", False) and STUDIO_DIR.is_dir():
    if str(STUDIO_DIR) not in sys.path:
        sys.path.insert(0, str(STUDIO_DIR))

from PySide6.QtCore import QPointF, QProcess, QRect, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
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

from gui_hud import Eva02HudWidget, EvaVisorWidget
from gui_i18n import LANGUAGE_LABELS, VALID_UI_LANGUAGES, set_lang, theme_label, theme_short, tr
from ui.art import (
    THEME_ORDER,
    build_stylesheet,
    clear_theme_pixmap_cache,
    icon,
    load_fonts,
    logo_icon,
    logo_pixmap,
    magi_asset_pixmap,
    palette,
    set_windows_titlebar_theme,
    theme_asset_pixmap,
)

SETTINGS_PATH = HERE / "converter_settings.json"
DEFAULT_THEME = "dark"
DEFAULT_LANG = "ru"
PROGRESS_RE = re.compile(r"^(\d+)/(\d+)\s+(\S+)\s+(\S+)\s+([\d.]+)s\s*$")
SIZE_RE = re.compile(r"Output:\s+(.+?)\s+\(([\d,]+)\s+bytes,\s+([\d.]+)\s+GiB\)")
PLAN_RE = re.compile(r"^(\S+)\s+(\d+)\s+tensors\s+(\{.*\})\s*$")
SHA_RE = re.compile(r"^SHA-256\s+([a-fA-F0-9]{64})\s*$")
OK_SEC_RE = re.compile(r"^OK in\s+([\d.]+)\s+s\.")


def box(host=None, row: bool = False, gap: int = 10, pad: int = 0):
    layout = (QHBoxLayout if row else QVBoxLayout)(host)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(gap)
    return layout


def label(text: str = "", style: str = "", wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    if style:
        w.setObjectName(style)
    w.setWordWrap(wrap)
    return w


def frame(kind: str = "card") -> QFrame:
    f = QFrame()
    f.setObjectName(kind)
    return f


def set_prop(w: QWidget, k: str, v) -> None:
    w.setProperty(k, v)
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def default_lib_path() -> str:
    name = "ggml-base.dll" if os.name == "nt" else "libggml-base.so"
    candidates = [
        HERE / name,
        REPO_ROOT / "work" / "dense-portable" / name,
        REPO_ROOT / "work" / "dense-ggml" / "bin" / name,
        REPO_ROOT / "work" / "llama" / "bin" / name,
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return str(candidates[0])


def default_profile_path() -> str:
    candidates = [
        HERE / "qwen3-dense-v1.json",
        REPO_ROOT / "dense_converter" / "qwen3-dense-v1.json",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return str(candidates[0])


def default_threads() -> int:
    return max(1, min(6, os.cpu_count() or 1))


def load_settings() -> dict:
    defaults = {
        "theme": DEFAULT_THEME,
        "lang": DEFAULT_LANG,
        "lib_path": default_lib_path(),
        "profile_path": default_profile_path(),
        "threads": default_threads(),
    }
    if not SETTINGS_PATH.exists():
        return defaults
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            defaults.update({k: v for k, v in raw.items() if k in defaults})
    except Exception:
        pass
    if defaults["theme"] not in THEME_ORDER:
        defaults["theme"] = DEFAULT_THEME
    if defaults["lang"] not in VALID_UI_LANGUAGES:
        defaults["lang"] = DEFAULT_LANG
    try:
        defaults["threads"] = max(1, min(32, int(defaults["threads"])))
    except Exception:
        defaults["threads"] = default_threads()
    return defaults


def save_settings(data: dict) -> None:
    SETTINGS_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_reference_sha256() -> str:
    vpath = HERE / "verification.json"
    if not vpath.exists():
        return ""
    try:
        data = json.loads(vpath.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("sha256", "expected_sha256", "reference_sha256"):
                val = data.get(key)
                if isinstance(val, str) and re.fullmatch(r"[a-fA-F0-9]{64}", val):
                    return val.lower()
            for v in data.values():
                if isinstance(v, dict):
                    s = v.get("sha256")
                    if isinstance(s, str) and re.fullmatch(r"[a-fA-F0-9]{64}", s):
                        return s.lower()
    except Exception:
        pass
    return ""


class HardwarePlate(QFrame):
    """QFrame that renders Strata Studio's 3D Blender Cycles hardware plates."""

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


class SettingsDialog(QDialog):
    """Settings dialog styled identically to Strata Studio's OptionsDialog."""

    def __init__(self, parent: "DenseConverterStudio"):
        super().__init__(parent)
        self._host = parent
        self.lang = parent.lang
        self.setWindowTitle(tr("dlg.title", self.lang))
        self.setModal(True)
        self.setMinimumWidth(540)

        root = box(self, gap=14, pad=20)
        root.addWidget(label(tr("dlg.title", self.lang), "h"))
        root.addWidget(frame("rule"))

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        grid.addWidget(label(tr("dlg.lib_label", self.lang), "fieldLabel"), 0, 0, 1, 2)
        lib_row = box(row=True, gap=8)
        self.lib_edit = QLineEdit(parent.settings["lib_path"])
        self.lib_edit.setObjectName("monoInput")
        lib_pick = QPushButton(tr("conv.browse", self.lang))
        lib_pick.setCursor(Qt.PointingHandCursor)
        lib_pick.clicked.connect(self._pick_lib)
        lib_row.addWidget(self.lib_edit, 1)
        lib_row.addWidget(lib_pick)
        grid.addLayout(lib_row, 1, 0, 1, 2)

        grid.addWidget(label(tr("dlg.theme_label", self.lang), "fieldLabel"), 2, 0)
        self.theme_combo = QComboBox()
        parent._attach_combo_arrow(self.theme_combo, register=False)
        for tname in THEME_ORDER:
            self.theme_combo.addItem(theme_label(tname, self.lang), tname)
        idx = self.theme_combo.findData(parent.theme_name)
        if idx >= 0:
            self.theme_combo.setCurrentIndex(idx)
        grid.addWidget(self.theme_combo, 2, 1)

        grid.addWidget(label(tr("dlg.lang_label", self.lang), "fieldLabel"), 3, 0)
        self.lang_combo = QComboBox()
        parent._attach_combo_arrow(self.lang_combo, register=False)
        for code in VALID_UI_LANGUAGES:
            self.lang_combo.addItem(LANGUAGE_LABELS[code], code)
        lidx = self.lang_combo.findData(parent.lang)
        if lidx >= 0:
            self.lang_combo.setCurrentIndex(lidx)
        grid.addWidget(self.lang_combo, 3, 1)

        grid.addWidget(label(tr("dlg.threads_label", self.lang), "fieldLabel"), 4, 0)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 32)
        self.threads_spin.setValue(int(parent.settings["threads"]))
        grid.addWidget(self.threads_spin, 4, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid)

        info = frame("subcard")
        il = box(info, pad=10)
        il.addWidget(label(tr("dlg.info", self.lang), "hint", True))
        root.addWidget(info)

        btns = box(row=True, gap=8)
        reset_b = QPushButton(tr("dlg.reset", self.lang))
        reset_b.setObjectName("ghost")
        reset_b.setCursor(Qt.PointingHandCursor)
        reset_b.clicked.connect(self._reset)
        cancel_b = QPushButton(tr("dlg.cancel", self.lang))
        cancel_b.setCursor(Qt.PointingHandCursor)
        cancel_b.clicked.connect(self.reject)
        save_b = QPushButton(tr("dlg.save", self.lang))
        save_b.setObjectName("primary")
        save_b.setCursor(Qt.PointingHandCursor)
        save_b.clicked.connect(self._save)
        btns.addWidget(reset_b)
        btns.addStretch(1)
        btns.addWidget(cancel_b)
        btns.addWidget(save_b)
        root.addLayout(btns)

        save_b.setFocus()

    def showEvent(self, event):
        super().showEvent(event)
        set_windows_titlebar_theme(self, palette(self._host.theme_name)["is_dark"] == "1")

    def _pick_lib(self) -> None:
        filt = (
            "ggml-base DLL (ggml-base.dll *.dll);;All files (*.*)"
            if os.name == "nt"
            else "Shared library (*.so);;All files (*.*)"
        )
        path, _ = QFileDialog.getOpenFileName(
            self, tr("dlg.lib_label", self.lang), self.lib_edit.text(), filt
        )
        if path:
            self.lib_edit.setText(path)

    def _reset(self) -> None:
        self.lib_edit.setText(default_lib_path())
        self.threads_spin.setValue(default_threads())
        self.theme_combo.setCurrentIndex(THEME_ORDER.index(DEFAULT_THEME))
        self.lang_combo.setCurrentIndex(VALID_UI_LANGUAGES.index(DEFAULT_LANG))

    def _save(self) -> None:
        self._host.settings["lib_path"] = self.lib_edit.text().strip()
        self._host.settings["threads"] = self.threads_spin.value()
        new_theme = str(self.theme_combo.currentData())
        new_lang = str(self.lang_combo.currentData())
        self._host.settings["theme"] = new_theme
        self._host.settings["lang"] = new_lang
        save_settings(self._host.settings)
        self._host.threads_spin.setValue(self.threads_spin.value())
        if new_lang != self._host.lang:
            self._host._apply_language(new_lang)
        if new_theme != self._host.theme_name:
            self._host._apply_theme(new_theme, persist=False)
        self._host._update_engine_chip()
        self._host._refresh_cmd_preview()
        self.accept()


class DenseConverterStudio(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("main")
        self.setAcceptDrops(True)
        self.setWindowTitle("Dense Converter")
        self.setWindowIcon(logo_icon())
        self.resize(1100, 790)
        self.setMinimumSize(900, 660)

        self.settings = load_settings()
        self.theme_name: str = self.settings["theme"]
        self.lang: str = set_lang(self.settings["lang"])

        self.source_path: Path | None = None
        self.last_output_path: Path | None = None
        self._last_auto_output: str = ""
        self.state: str = "idle"  # idle, planning, converting, verifying, done, error
        self.active_mode: str = ""  # plan, convert, verify
        self.proc: QProcess | None = None
        self._stdout_buf = ""
        self._stderr_buf = ""
        self._log_lines = 0
        self._plan_size_bytes: int | None = None
        self._plan_size_gib: str = ""
        self._plan_tensors: str = ""
        self._verify_sha: str = ""
        self._verify_ok: bool | None = None
        self._verify_counts: str = ""
        self._last_foot_key: tuple[str, dict] = ("foot.ready", {})
        self._ref_sha256: str = load_reference_sha256()

        self._i18n_texts: list[tuple[object, str]] = []
        self._i18n_tips: list[tuple[object, str]] = []
        self._i18n_placeholders: list[tuple[object, str]] = []
        self._themed_buttons: list[tuple[QPushButton, str, str, int]] = []
        self._combo_arrows: list[QLabel] = []
        self._tab_icon_names = ("chip", "check", "log")

        # Live glow animation for EVA-01 / EVA-02 themes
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
        self._populate_profiles()
        self._apply_theme(self.theme_name, persist=False)
        self._retranslate_ui()
        self._load_profile_preview()
        self._update_engine_chip()
        self._refresh_cmd_preview()
        self._update_open_button_state()

    # ------------------------------------------------------------ Helpers
    def _reg_text(self, w, key: str):
        self._i18n_texts.append((w, key))
        return w

    def _reg_tip(self, w, key: str):
        self._i18n_tips.append((w, key))
        return w

    def _reg_ph(self, w, key: str):
        self._i18n_placeholders.append((w, key))
        return w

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

    def _attach_combo_arrow(self, combo: QComboBox, register: bool = True) -> None:
        t = palette(self.theme_name)
        arrow = QLabel(combo)
        arrow.setPixmap(icon("down", t["icon_muted"], 14).pixmap(14, 14))
        arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow.setFixedSize(16, 16)
        if register:
            self._combo_arrows.append(arrow)
        orig_resize = combo.resizeEvent

        def _on_resize(ev):
            arrow.move(combo.width() - 24, (combo.height() - arrow.height()) // 2)
            orig_resize(ev)

        combo.resizeEvent = _on_resize

    def _set_foot_key(self, key: str, **kwargs) -> None:
        self._last_foot_key = (key, kwargs)
        self.foot_status.setText(tr(key, self.lang, **kwargs))

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self._switch_tab(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self._switch_tab(1))
        QShortcut(QKeySequence("Ctrl+3"), self, lambda: self._switch_tab(2))
        QShortcut(QKeySequence("Ctrl+T"), self, self._toggle_theme)
        QShortcut(QKeySequence("Ctrl+Return"), self, self._on_primary_action)

    # ------------------------------------------------------------ Events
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
            side_pad = 32 if self.width() >= 1040 else 16
            self.main_layout.setContentsMargins(side_pad, 12, side_pad, 12)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if not urls:
            return
        dropped = Path(urls[0].toLocalFile())
        if not dropped.exists():
            return
        if self.stack.currentIndex() == 1 and dropped.is_file() and dropped.suffix.lower() == ".gguf":
            self.verify_file_edit.setText(str(dropped))
        else:
            self._set_source(dropped)
        event.acceptProposedAction()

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
                p.drawPixmap((self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2, scaled)
                p.end()
                return
        elif self.theme_name == "eva01":
            bg = theme_asset_pixmap("eva01", "eva01-backdrop.png")
            p = QPainter(self)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.fillRect(self.rect(), QColor("#08060E"))
            if not bg.isNull():
                scaled = bg.scaled(self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                p.drawPixmap((self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2, scaled)
            lvl = max(0.25, min(1.0, (0.42 + 0.58 * self._eva_glow) * self._eva_flicker))
            busy = self.state in ("converting", "planning", "verifying")
            accent = QColor(255, 56, 86) if busy else QColor(107, 255, 46)
            for side_x in (0.0, float(self.width())):
                rg = QRadialGradient(QPointF(side_x, self.height() * 0.48), self.width() * 0.24)
                rg.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), int(46 * lvl)))
                rg.setColorAt(0.45, QColor(118, 56, 212, int(34 * lvl)))
                rg.setColorAt(1.0, QColor(0, 0, 0, 0))
                p.fillRect(self.rect(), rg)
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
                p.drawPixmap((self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2, scaled)
            lvl = max(0.25, min(1.0, (0.42 + 0.58 * self._eva_glow) * self._eva_flicker))
            busy = self.state in ("converting", "planning", "verifying")
            left_col = QColor(232, 44, 54) if busy else QColor(247, 138, 24)
            right_col = QColor(232, 44, 54) if busy else QColor(28, 232, 181)
            for side_x, col in ((0.0, left_col), (float(self.width()), right_col)):
                rg = QRadialGradient(QPointF(side_x, self.height() * 0.40), self.width() * 0.24)
                rg.setColorAt(0.0, QColor(col.red(), col.green(), col.blue(), int(44 * lvl)))
                rg.setColorAt(0.46, QColor(216, 38, 46, int(24 * lvl)))
                rg.setColorAt(1.0, QColor(0, 0, 0, 0))
                p.fillRect(self.rect(), rg)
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

    # ------------------------------------------------------------ Themes & EVA effects
    def _eva_tick(self) -> None:
        self._eva_phase += 0.05
        self._eva_glow = 0.65 + 0.35 * math.sin(self._eva_phase * 2.1)
        self._eva_flicker = 0.94 + 0.06 * math.sin(self._eva_phase * 11.3)
        self._eva_sync_glow_frame()
        if self.theme_name in ("eva01", "eva02"):
            self.update()

    def _eva_sync_glow_frame(self) -> None:
        lvl = max(0.25, min(1.0, (0.42 + 0.58 * self._eva_glow) * self._eva_flicker))
        busy = self.state in ("converting", "planning", "verifying")
        if self.theme_name == "eva02":
            glow_col = QColor(232, 44, 54) if busy else QColor(28, 232, 181)
        else:
            glow_col = QColor(255, 56, 86) if busy else QColor(107, 255, 46)
        if self._eva_run_glow is not None:
            c = QColor(glow_col)
            c.setAlpha(int(120 * lvl))
            self._eva_run_glow.setColor(c)
            self._eva_run_glow.setBlurRadius(14 + 10 * lvl)
        if self._eva_logo_glow is not None:
            c = QColor(glow_col)
            c.setAlpha(int(110 * lvl))
            self._eva_logo_glow.setColor(c)
            self._eva_logo_glow.setBlurRadius(10 + 8 * lvl)
        if self._eva_status_glow is not None:
            c = QColor(glow_col)
            c.setAlpha(int(90 * lvl))
            self._eva_status_glow.setColor(c)
            self._eva_status_glow.setBlurRadius(8 + 6 * lvl)
        for plate in (self.header_rail, self.tray, self.foot):
            plate.set_glow(glow_col, lvl * 0.7)
        if self.theme_name == "eva02":
            self.eva02_hud.set_running(busy)
            self.eva02_hud.set_animation(self._eva_phase, self._eva_glow, self._eva_flicker)
        elif self.theme_name == "eva01":
            self.eva_visor.set_running(busy)
            self.eva_visor.set_animation(self._eva_phase, self._eva_glow, self._eva_flicker)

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

    def _apply_theme(self, name: str, persist: bool = True) -> None:
        if name not in THEME_ORDER:
            name = DEFAULT_THEME
        self.theme_name = name
        t = palette(name)
        if name == "minimal":
            clear_theme_pixmap_cache()

        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(name))
        set_windows_titlebar_theme(self, t["is_dark"] == "1")

        self.brand_mark.setPixmap(logo_pixmap(34, name))
        is_magi = name == "magi"
        is_eva01 = name == "eva01"
        is_eva02 = name == "eva02"

        if is_magi:
            self.header_bar_layout.setContentsMargins(14, 7, 14, 7)
            self.tray_layout.setContentsMargins(16, 12, 16, 12)
            self.foot_layout.setContentsMargins(16, 11, 16, 11)
            self.header_rail.set_hardware_plate("magi", "magi-rail.png")
            self.tray.set_hardware_plate("magi", "magi-bar.png")
            self.foot.set_hardware_plate("magi", "magi-bar.png")
        elif is_eva01:
            self.header_bar_layout.setContentsMargins(14, 7, 14, 7)
            self.tray_layout.setContentsMargins(16, 12, 16, 12)
            self.foot_layout.setContentsMargins(16, 11, 16, 11)
            self.header_rail.set_hardware_plate("eva01", "eva01-rail.png")
            self.tray.set_hardware_plate("eva01", "eva01-bar.png")
            self.foot.set_hardware_plate("eva01", "eva01-bar.png")
        elif is_eva02:
            self.header_bar_layout.setContentsMargins(14, 7, 14, 7)
            self.tray_layout.setContentsMargins(16, 12, 16, 12)
            self.foot_layout.setContentsMargins(16, 11, 16, 11)
            self.header_rail.set_hardware_plate("eva02", "eva02-rail.png")
            self.tray.set_hardware_plate("eva02", "eva02-bar.png")
            self.foot.set_hardware_plate("eva02", "eva02-bar.png")
        else:
            self.header_bar_layout.setContentsMargins(0, 0, 0, 0)
            self.tray_layout.setContentsMargins(14, 10, 14, 10)
            self.foot_layout.setContentsMargins(16, 11, 16, 11)
            self.header_rail.set_hardware_plate("")
            self.tray.set_hardware_plate("")
            self.foot.set_hardware_plate("")

        side_pad = 32 if (is_eva01 or is_eva02) and self.width() >= 1040 else 18
        self.main_layout.setContentsMargins(side_pad, 14, side_pad, 14)

        compact = self.width() < 1010
        self.eva_visor.setVisible(is_eva01)
        self.eva_visor.set_compact(compact)
        self.eva02_hud.setVisible(is_eva02)
        self.eva02_hud.set_compact(compact)
        self._set_eva_effects_enabled(is_eva01 or is_eva02)

        for b, pic, role, sz in self._themed_buttons:
            b.setIcon(icon(pic, t[role], sz))
        chev = icon("down", t["icon_muted"], 14).pixmap(14, 14)
        for arr in self._combo_arrows:
            arr.setPixmap(chev)
        self.tray_badge_icon.setPixmap(icon("cube", t["accent"], 19).pixmap(19, 19))
        self._update_theme_button()
        self._refresh_tab_icons()
        self._update_engine_chip()
        self._refresh_primary_button()
        self.update()

        if persist:
            self.settings["theme"] = name
            try:
                save_settings(self.settings)
            except Exception:
                pass

    def _toggle_theme(self) -> None:
        idx = THEME_ORDER.index(self.theme_name) if self.theme_name in THEME_ORDER else 0
        self._apply_theme(THEME_ORDER[(idx + 1) % len(THEME_ORDER)], persist=True)

    def _apply_language(self, lang: str) -> None:
        self.lang = set_lang(lang)
        self._retranslate_ui()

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
        self.theme_btn.setText(f" {theme_short(self.theme_name, self.lang)}")
        self.theme_btn.setIcon(
            icon(ico_map.get(self.theme_name, "chip"), t["accent"] if (is_hw or is_minimal) else t["icon"], 15)
        )
        self.theme_btn.setToolTip(tr("theme.tip", self.lang))

    def _refresh_tab_icons(self) -> None:
        t = palette(self.theme_name)
        cur = self.stack.currentIndex()
        for idx, (b, pic) in enumerate(zip(self.tab_buttons, self._tab_icon_names)):
            col = t["accent"] if idx == cur else t["icon_muted"]
            b.setIcon(icon(pic, col, 15))

    def _refresh_primary_button(self) -> None:
        t = palette(self.theme_name)
        busy = self.state in ("converting", "planning", "verifying")
        if busy:
            self.run_btn.setText(tr("foot.stop", self.lang))
            if self.run_btn.objectName() != "stop":
                self.run_btn.setObjectName("stop")
                self.run_btn.style().unpolish(self.run_btn)
                self.run_btn.style().polish(self.run_btn)
            ico_color = "#FFF4EC" if self.theme_name in ("magi", "eva01", "eva02") else t["error"]
            self.run_btn.setIcon(icon("stop", ico_color, 16))
        else:
            on_verify = self.stack.currentIndex() == 1
            self.run_btn.setText(tr("ver.run" if on_verify else "foot.convert", self.lang))
            if self.run_btn.objectName() != "primary":
                self.run_btn.setObjectName("primary")
                self.run_btn.style().unpolish(self.run_btn)
                self.run_btn.style().polish(self.run_btn)
            self.run_btn.setIcon(icon("check" if on_verify else "start", t["cta_ink"], 16))

    # ------------------------------------------------------------ Build UI
    def _build_ui(self) -> None:
        main = box(self, gap=10, pad=18)
        self.main_layout = main

        # Header rail
        self.header_rail = HardwarePlate("headerRail", "magi-rail.png")
        bar = box(self.header_rail, row=True, gap=8, pad=0)
        self.header_bar_layout = bar

        self.brand_mark = label()
        self.brand_mark.setPixmap(logo_pixmap(34, self.theme_name))
        self.brand_mark.setFixedSize(34, 34)
        bar.addWidget(self.brand_mark)

        brand_row = box(row=True, gap=5)
        self.brand_primary = label("Dense", "brand")
        self.brand_slash = label("/", "brandSlash")
        self.brand_sub = label("Converter", "brandSub")
        brand_row.addWidget(self.brand_primary)
        brand_row.addWidget(self.brand_slash)
        brand_row.addWidget(self.brand_sub)
        bar.addLayout(brand_row)
        bar.addSpacing(6)

        self.status_pill = label(tr("status.idle", self.lang), "status")
        set_prop(self.status_pill, "state", "stopped")
        bar.addWidget(self.status_pill)
        bar.addStretch(1)

        self.engine_chip = QPushButton(tr("engine.ready", self.lang))
        self.engine_chip.setObjectName("engineChip")
        self.engine_chip.setCursor(Qt.PointingHandCursor)
        self.engine_chip.clicked.connect(self._open_settings)
        bar.addWidget(self.engine_chip)

        self.theme_btn = QPushButton(f" {theme_short(self.theme_name, self.lang)}")
        self.theme_btn.setObjectName("themeBtn")
        self.theme_btn.setIconSize(QSize(15, 15))
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self._toggle_theme)
        bar.addWidget(self.theme_btn)

        settings_btn = self._btn(
            tr("header.settings", self.lang),
            self._open_settings,
            "settings",
            "ghost",
            tip=tr("header.settings_tip", self.lang),
        )
        self._reg_text(settings_btn, "header.settings")
        self._reg_tip(settings_btn, "header.settings_tip")
        bar.addWidget(settings_btn)
        main.addWidget(self.header_rail)

        # Source tray (supports drag & drop; dashed when empty, solid when loaded)
        self.tray = HardwarePlate("tray", "magi-bar.png")
        set_prop(self.tray, "loaded", False)
        tr_lay = box(self.tray, row=True, gap=12, pad=11)
        tr_lay.setContentsMargins(14, 10, 14, 10)
        self.tray_layout = tr_lay

        icon_box = frame("iconBadge")
        icon_box.setFixedSize(36, 36)
        ibl = box(icon_box, pad=0)
        ibl.setAlignment(Qt.AlignCenter)
        self.tray_badge_icon = label()
        ibl.addWidget(self.tray_badge_icon, 0, Qt.AlignCenter)
        tr_lay.addWidget(icon_box)

        names = box(gap=2)
        title_line = box(row=True, gap=8)
        self.tray_title = label(tr("tray.empty_title", self.lang), "h")
        self.tray_kind_chip = label("", "metaChip")
        self.tray_kind_chip.setVisible(False)
        self.tray_title.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        title_line.addWidget(self.tray_title)
        title_line.addWidget(self.tray_kind_chip)
        title_line.addStretch(1)
        names.addLayout(title_line)

        self.tray_sub = label(tr("tray.empty_sub", self.lang), "hint", True)
        self.tray_sub.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        names.addWidget(self.tray_sub)
        tr_lay.addLayout(names, 1)

        btn_folder = self._btn(
            tr("tray.btn_folder", self.lang),
            self._pick_source_folder,
            "folder",
            tip=tr("tray.btn_folder_tip", self.lang),
        )
        self._reg_text(btn_folder, "tray.btn_folder")
        self._reg_tip(btn_folder, "tray.btn_folder_tip")
        tr_lay.addWidget(btn_folder)

        btn_file = self._btn(
            tr("tray.btn_file", self.lang),
            self._pick_source_file,
            "file",
            tip=tr("tray.btn_file_tip", self.lang),
        )
        self._reg_text(btn_file, "tray.btn_file")
        self._reg_tip(btn_file, "tray.btn_file_tip")
        tr_lay.addWidget(btn_file)

        self.btn_open_src = self._btn(
            tr("tray.btn_open", self.lang),
            self._open_active_folder,
            "external",
            tip=tr("tray.btn_open_tip", self.lang),
        )
        self._reg_text(self.btn_open_src, "tray.btn_open")
        self._reg_tip(self.btn_open_src, "tray.btn_open_tip")
        tr_lay.addWidget(self.btn_open_src)

        main.addWidget(self.tray)

        # Workspace card with tabs + live EVA-01 / EVA-02 HUD visors
        workspace = frame("card")
        wl = box(workspace, gap=0, pad=0)

        tab_row = box(row=True, gap=2, pad=0)
        tab_row.setContentsMargins(14, 6, 14, 0)
        self.tab_buttons: list[QPushButton] = []
        tab_meta = (
            ("tab.convert", "tab.convert_tip"),
            ("tab.verify", "tab.verify_tip"),
            ("tab.log", "tab.log_tip"),
        )
        for idx, (tkey, tipkey) in enumerate(tab_meta):
            b = QPushButton(f" {tr(tkey, self.lang)}")
            b.setObjectName("tabBtn")
            b.setCheckable(True)
            b.setChecked(idx == 0)
            b.setIconSize(QSize(15, 15))
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(tr(tipkey, self.lang))
            b.clicked.connect(lambda _=False, i=idx: self._switch_tab(i))
            self.tab_buttons.append(b)
            tab_row.addWidget(b)
        tab_row.addStretch(1)

        self.eva_visor = EvaVisorWidget()
        self._reg_tip(self.eva_visor, "visor.eva01_tip")
        tab_row.addWidget(self.eva_visor, 0, Qt.AlignVCenter)

        self.eva02_hud = Eva02HudWidget()
        self._reg_tip(self.eva02_hud, "visor.eva02_tip")
        tab_row.addWidget(self.eva02_hud, 0, Qt.AlignVCenter)

        wl.addLayout(tab_row)
        wl.addWidget(frame("rule"))

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_convert_tab())
        self.stack.addWidget(self._build_verify_tab())
        self.stack.addWidget(self._build_log_tab())
        wl.addWidget(self.stack, 1)

        main.addWidget(workspace, 1)

        # Bottom footer deck (standard card in dark/light/minimal, 3D plate in MAGI/EVA)
        self.foot = HardwarePlate("footDeck", "magi-bar.png")
        fl = box(self.foot, row=True, gap=12, pad=12)
        fl.setContentsMargins(16, 11, 16, 11)
        self.foot_layout = fl

        status_col = box(gap=6)
        self.foot_status = label(tr("foot.ready", self.lang), "h2")
        status_col.addWidget(self.foot_status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        status_col.addWidget(self.progress)
        fl.addLayout(status_col, 1)

        self.plan_btn = self._btn(
            tr("foot.plan", self.lang),
            self._run_plan,
            "eye",
            tip=tr("foot.plan_tip", self.lang),
        )
        self._reg_text(self.plan_btn, "foot.plan")
        self._reg_tip(self.plan_btn, "foot.plan_tip")
        fl.addWidget(self.plan_btn)

        self.open_out_btn = self._btn(
            tr("foot.open_out", self.lang),
            self._open_output_folder,
            "folder",
        )
        self._reg_text(self.open_out_btn, "foot.open_out")
        self.open_out_btn.setVisible(False)
        fl.addWidget(self.open_out_btn)

        self.run_btn = QPushButton(tr("foot.convert", self.lang))
        self.run_btn.setObjectName("primary")
        self.run_btn.setIconSize(QSize(16, 16))
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.clicked.connect(self._on_primary_action)
        fl.addWidget(self.run_btn)

        main.addWidget(self.foot)

    def _build_convert_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        page = QWidget()
        lay = box(page, gap=10, pad=14)

        cols = QGridLayout()
        cols.setHorizontalSpacing(12)
        cols.setVerticalSpacing(10)

        # Left subcard: I/O & parameters
        io_card = frame("subcard")
        il = box(io_card, gap=7, pad=12)
        il.addWidget(self._reg_text(label("", "sectionTitle"), "conv.io_card"))

        il.addWidget(self._reg_text(label("", "fieldLabel"), "conv.output_label"))
        out_row = box(row=True, gap=8)
        self.output_edit = QLineEdit()
        self.output_edit.setObjectName("monoInput")
        self._reg_ph(self.output_edit, "conv.output_ph")
        self.output_edit.textChanged.connect(self._refresh_cmd_preview)
        self.output_edit.textChanged.connect(self._update_manifest_preview)
        self.output_edit.textChanged.connect(self._update_open_button_state)
        out_browse = self._btn(tr("conv.browse", self.lang), self._pick_output_file, "file")
        self._reg_text(out_browse, "conv.browse")
        out_row.addWidget(self.output_edit, 1)
        out_row.addWidget(out_browse)
        il.addLayout(out_row)

        il.addWidget(self._reg_text(label("", "fieldLabel"), "conv.manifest_label"))
        self.manifest_label = label(tr("conv.manifest_auto", self.lang), "hint", True)
        self.manifest_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        il.addWidget(self.manifest_label)

        il.addWidget(self._reg_text(label("", "fieldLabel"), "conv.profile_label"))
        prof_row = box(row=True, gap=8)
        self.profile_combo = QComboBox()
        self._attach_combo_arrow(self.profile_combo)
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        prof_pick = self._btn(tr("conv.profile_btn", self.lang), self._pick_profile_file, "folder")
        self._reg_text(prof_pick, "conv.profile_btn")
        prof_row.addWidget(self.profile_combo, 1)
        prof_row.addWidget(prof_pick)
        il.addLayout(prof_row)

        # Threads + Expected SHA-256 side by side
        bottom_fields = box(row=True, gap=10)

        th_col = box(gap=4)
        th_col.addWidget(self._reg_text(label("", "fieldLabel"), "conv.threads_label"))
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 32)
        self.threads_spin.setValue(int(self.settings["threads"]))
        self.threads_spin.setAlignment(Qt.AlignCenter)
        self.threads_spin.setFixedWidth(96)
        self._reg_tip(self.threads_spin, "conv.threads_tip")
        self.threads_spin.valueChanged.connect(self._refresh_cmd_preview)
        th_col.addWidget(self.threads_spin)
        bottom_fields.addLayout(th_col)

        sha_col = box(gap=4)
        sha_col.addWidget(self._reg_text(label("", "fieldLabel"), "conv.sha_label"))
        self.sha_edit = QLineEdit()
        self.sha_edit.setObjectName("monoInput")
        self._reg_ph(self.sha_edit, "conv.sha_ph")
        self.sha_edit.textChanged.connect(self._refresh_cmd_preview)
        sha_col.addWidget(self.sha_edit)
        bottom_fields.addLayout(sha_col, 1)

        il.addLayout(bottom_fields)
        il.addStretch(1)

        cols.addWidget(io_card, 0, 0)

        # Right column: Profile precision map + Plan preview
        right_col = box(gap=10)

        prof_card = frame("subcard")
        pl = box(prof_card, gap=7, pad=12)
        prof_hdr = box(row=True, gap=8)
        prof_hdr.addWidget(self._reg_text(label("", "sectionTitle"), "conv.profile_card"))
        prof_hdr.addStretch(1)
        self.prof_name_tag = label("qwen3-dense-v1", "folderTag")
        prof_hdr.addWidget(self.prof_name_tag)
        pl.addLayout(prof_hdr)

        pgrid = QGridLayout()
        pgrid.setHorizontalSpacing(10)
        pgrid.setVerticalSpacing(5)
        self._role_val_labels: dict[str, QLabel] = {}
        roles = (
            ("embd", "conv.role_embd"),
            ("attn", "conv.role_attn"),
            ("ffn_gu", "conv.role_ffn_gu"),
            ("ffn_down", "conv.role_ffn_down"),
            ("norms", "conv.role_norms"),
        )
        for row_idx, (rkey, lkey) in enumerate(roles):
            rl = self._reg_text(label("", "muted"), lkey)
            val = label("-", "metaChip")
            val.setAlignment(Qt.AlignCenter)
            pgrid.addWidget(rl, row_idx, 0)
            pgrid.addWidget(val, row_idx, 1, Qt.AlignRight)
            self._role_val_labels[rkey] = val
        pgrid.setColumnStretch(0, 1)
        pl.addLayout(pgrid)
        right_col.addWidget(prof_card)

        plan_card = frame("subcard")
        pln = box(plan_card, gap=5, pad=12)
        pln.addWidget(self._reg_text(label("", "sectionTitle"), "conv.plan_card"))
        self.plan_summary = label(tr("conv.plan_empty", self.lang), "hint", True)
        pln.addWidget(self.plan_summary)
        self.plan_detail = label("", "mono", True)
        self.plan_detail.setVisible(False)
        pln.addWidget(self.plan_detail)
        self.plan_disk = label("", "hint", True)
        self.plan_disk.setVisible(False)
        pln.addWidget(self.plan_disk)
        pln.addStretch(1)
        right_col.addWidget(plan_card, 1)

        cols.addLayout(right_col, 0, 1)
        cols.setColumnStretch(0, 11)
        cols.setColumnStretch(1, 9)
        lay.addLayout(cols)

        # CLI preview card (uses standard QPlainTextEdit styling without #cmdbox 136px min-height)
        cmd_card = frame("subcard")
        cmd_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        cmd_wrap = box(cmd_card, gap=8, pad=12)
        cmd_box_row = box(row=True, gap=8)
        cmd_lbl = self._reg_text(label("", "sectionTitle"), "conv.cmd_label")
        cmd_box_row.addWidget(cmd_lbl)
        cmd_box_row.addStretch(1)
        self.copy_cmd_btn = self._btn(tr("common.copy", self.lang), self._copy_cmd, "copy", "ghost", icon_size=14)
        cmd_box_row.addWidget(self.copy_cmd_btn)
        cmd_wrap.addLayout(cmd_box_row)

        self.cmd_preview = QPlainTextEdit()
        self.cmd_preview.setReadOnly(True)
        self.cmd_preview.setFixedHeight(86)
        cmd_wrap.addWidget(self.cmd_preview)
        lay.addWidget(cmd_card)

        # Notice banner (shown when destination file already exists)
        self.notice_banner = label("", "notice", True)
        self.notice_banner.setVisible(False)
        lay.addWidget(self.notice_banner)
        lay.addStretch(1)

        scroll.setWidget(page)
        return scroll

    def _build_verify_tab(self) -> QWidget:
        page = QWidget()
        lay = box(page, gap=12, pad=16)

        card = frame("subcard")
        cl = box(card, gap=9, pad=14)

        vhdr = box(row=True, gap=8)
        vhdr.addWidget(self._reg_text(label("", "sectionTitle"), "ver.card"))
        vhdr.addStretch(1)
        self.verify_prof_chip = label("qwen3-dense-v1", "metaChip")
        vhdr.addWidget(self.verify_prof_chip)
        cl.addLayout(vhdr)

        cl.addWidget(self._reg_text(label("", "fieldLabel"), "ver.file_label"))
        frow = box(row=True, gap=8)
        self.verify_file_edit = QLineEdit()
        self.verify_file_edit.setObjectName("monoInput")
        self._reg_ph(self.verify_file_edit, "ver.file_ph")
        fpick = self._btn(tr("conv.browse", self.lang), self._pick_verify_file, "file")
        self._reg_text(fpick, "conv.browse")
        frow.addWidget(self.verify_file_edit, 1)
        frow.addWidget(fpick)
        cl.addLayout(frow)

        cl.addWidget(self._reg_text(label("", "fieldLabel"), "ver.sha_label"))
        srow = box(row=True, gap=8)
        self.verify_sha_edit = QLineEdit()
        self.verify_sha_edit.setObjectName("monoInput")
        self._reg_ph(self.verify_sha_edit, "ver.sha_ph")
        srow.addWidget(self.verify_sha_edit, 1)
        if self._ref_sha256:
            ref_btn = self._btn(
                tr("ver.use_ref", self.lang),
                self._fill_ref_sha,
                "check",
                tip=tr("ver.use_ref_tip", self.lang),
            )
            self._reg_text(ref_btn, "ver.use_ref")
            self._reg_tip(ref_btn, "ver.use_ref_tip")
            srow.addWidget(ref_btn)
        cl.addLayout(srow)
        lay.addWidget(card)

        res_card = frame("subcard")
        rl = box(res_card, gap=8, pad=14)
        rhdr = box(row=True, gap=8)
        rhdr.addWidget(self._reg_text(label("", "sectionTitle"), "ver.result_card"))
        self.verify_badge = label("", "status")
        self.verify_badge.setVisible(False)
        rhdr.addWidget(self.verify_badge)
        rhdr.addStretch(1)
        self.copy_sha_btn = self._btn(
            tr("common.copy", self.lang), self._copy_verify_sha, "copy", "ghost", icon_size=14
        )
        self.copy_sha_btn.setVisible(False)
        rhdr.addWidget(self.copy_sha_btn)
        rl.addLayout(rhdr)

        self.verify_result_hint = label(tr("ver.result_empty", self.lang), "hint", True)
        rl.addWidget(self.verify_result_hint)
        self.verify_result_sha = label("", "mono", True)
        self.verify_result_sha.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.verify_result_sha.setVisible(False)
        rl.addWidget(self.verify_result_sha)
        self.verify_result_counts = label("", "hint", True)
        self.verify_result_counts.setVisible(False)
        rl.addWidget(self.verify_result_counts)
        lay.addWidget(res_card)

        lay.addStretch(1)
        return page

    def _build_log_tab(self) -> QWidget:
        page = QWidget()
        lay = box(page, gap=8, pad=14)

        top = box(row=True, gap=8)
        self.log_hint = label(tr("log.empty", self.lang), "hint")
        top.addWidget(self.log_hint, 1)
        self.copy_log_btn = self._btn(
            tr("common.copy", self.lang), self._copy_log, "copy", "ghost", icon_size=14
        )
        self._reg_text(self.copy_log_btn, "common.copy")
        clear_b = self._btn(tr("common.clear", self.lang), self._clear_log, "clear", "ghost", icon_size=14)
        self._reg_text(clear_b, "common.clear")
        top.addWidget(self.copy_log_btn)
        top.addWidget(clear_b)
        lay.addLayout(top)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        lay.addWidget(self.log_view, 1)
        return page

    # ------------------------------------------------------------ Localization
    def _retranslate_ui(self) -> None:
        lang = self.lang
        for w, key in self._i18n_texts:
            w.setText(tr(key, lang))
        for w, key in self._i18n_tips:
            w.setToolTip(tr(key, lang))
        for w, key in self._i18n_placeholders:
            w.setPlaceholderText(tr(key, lang))

        self._update_theme_button()
        self._update_status_pill()
        self._update_engine_chip()
        self._update_tab_titles()
        self._update_source_tray()
        self._update_manifest_preview()
        key, kw = self._last_foot_key
        self.foot_status.setText(tr(key, lang, **kw))
        self._refresh_primary_button()
        self.copy_cmd_btn.setText(tr("common.copy", lang))
        self.copy_sha_btn.setText(tr("common.copy", lang))
        self._update_log_counter()
        if self._plan_size_bytes is None:
            self.plan_summary.setText(tr("conv.plan_empty", lang))
        if self._verify_ok is True:
            self.verify_badge.setText(tr("ver.result_ok", lang))
        elif self._verify_ok is False:
            self.verify_badge.setText(tr("ver.result_fail", lang))
        else:
            self.verify_result_hint.setText(tr("ver.result_empty", lang))

    def _update_tab_titles(self) -> None:
        keys = (
            ("tab.convert", "tab.convert_tip"),
            ("tab.verify", "tab.verify_tip"),
            ("tab.log", "tab.log_tip"),
        )
        for idx, (tkey, tipkey) in enumerate(keys):
            title = tr(tkey, self.lang)
            if idx == 2 and self._log_lines:
                title = f"{title} ({self._log_lines})"
            self.tab_buttons[idx].setText(f" {title}")
            self.tab_buttons[idx].setToolTip(tr(tipkey, self.lang))

    def _update_log_counter(self) -> None:
        if self._log_lines:
            self.log_hint.setText(tr("log.lines", self.lang, count=self._log_lines))
        else:
            self.log_hint.setText(tr("log.empty", self.lang))

    def _update_status_pill(self) -> None:
        pill_map = {
            "idle": (tr("status.idle", self.lang), "stopped"),
            "planning": (tr("status.planning", self.lang), "loading"),
            "converting": (tr("status.converting", self.lang), "loading"),
            "verifying": (tr("status.verifying", self.lang), "loading"),
            "done": (tr("status.done", self.lang), "running"),
            "error": (tr("status.error", self.lang), "error"),
        }
        text, prop = pill_map.get(self.state, (tr("status.idle", self.lang), "stopped"))
        self.status_pill.setText(text)
        set_prop(self.status_pill, "state", prop)

    def _update_engine_chip(self) -> None:
        lib = Path(self.settings["lib_path"]) if self.settings.get("lib_path") else None
        ok = lib is not None and lib.exists()
        t = palette(self.theme_name)
        if ok:
            self.engine_chip.setText(f" {tr('engine.ready', self.lang)}")
            self.engine_chip.setIcon(icon("check", t["ok"], 14))
            set_prop(self.engine_chip, "ok", True)
        else:
            self.engine_chip.setText(f" {tr('engine.missing', self.lang)}")
            self.engine_chip.setIcon(icon("alert", t["amber"], 14))
            set_prop(self.engine_chip, "ok", False)
        self.engine_chip.setToolTip(tr("engine.tip", self.lang))

    def _update_source_tray(self) -> None:
        if self.source_path is None:
            set_prop(self.tray, "loaded", False)
            self.tray_title.setText(tr("tray.empty_title", self.lang))
            self.tray_kind_chip.setVisible(False)
            self.tray_sub.setText(tr("tray.empty_sub", self.lang))
            self.tray_sub.setToolTip("")
            return
        set_prop(self.tray, "loaded", True)
        self.tray_title.setText(self.source_path.name)
        if self.source_path.is_dir():
            kind = tr("tray.folder_kind", self.lang)
        elif self.source_path.suffix.lower() == ".safetensors":
            kind = tr("tray.file_kind_st", self.lang)
        else:
            kind = tr("tray.file_kind_gguf", self.lang)
        self.tray_kind_chip.setText(kind)
        self.tray_kind_chip.setVisible(True)
        self.tray_sub.setText(str(self.source_path))
        self.tray_sub.setToolTip(str(self.source_path))

    def _update_open_button_state(self) -> None:
        has_src = self.source_path is not None and self.source_path.exists()
        out_txt = self.output_edit.text().strip()
        has_out = bool(out_txt and Path(out_txt).parent.exists())
        self.btn_open_src.setEnabled(has_src or has_out)

    # ------------------------------------------------------------ Profiles & Paths
    def _populate_profiles(self) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        seen: set[str] = set()
        candidates = sorted(HERE.glob("*.json"))
        for p in candidates:
            if p.name in ("verification.json", "converter_settings.json"):
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("types"), dict) and data.get("name"):
                    self.profile_combo.addItem(f"{data['name']} ({p.name})", str(p))
                    seen.add(str(p.resolve()))
            except Exception:
                continue
        cur = self.settings.get("profile_path", "")
        if cur and Path(cur).exists() and str(Path(cur).resolve()) not in seen:
            self.profile_combo.addItem(Path(cur).name, cur)
        idx = self.profile_combo.findData(cur)
        if idx >= 0:
            self.profile_combo.setCurrentIndex(idx)
        self.profile_combo.blockSignals(False)

    def _current_profile_path(self) -> str:
        val = self.profile_combo.currentData()
        return str(val) if val else default_profile_path()

    def _on_profile_changed(self) -> None:
        self.settings["profile_path"] = self._current_profile_path()
        try:
            save_settings(self.settings)
        except Exception:
            pass
        self._load_profile_preview()
        self._refresh_cmd_preview()

    def _load_profile_preview(self) -> None:
        p = Path(self._current_profile_path())
        if not p.exists():
            self.prof_name_tag.setText(p.name)
            self.verify_prof_chip.setText(p.name)
            for lbl in self._role_val_labels.values():
                lbl.setText("-")
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            types = data.get("types", {})
            pname = str(data.get("name", p.stem))
            self.prof_name_tag.setText(pname)
            self.verify_prof_chip.setText(pname)
            embd = f"{types.get('token_embd', '-')} / {types.get('output', '-')}"
            if types.get("token_embd") == types.get("output"):
                embd = str(types.get("token_embd", "-"))
            attn_vals = {types.get(k, "-") for k in ("attn_q", "attn_k", "attn_v", "attn_output")}
            attn = next(iter(attn_vals)) if len(attn_vals) == 1 else " / ".join(sorted(attn_vals))
            gu_vals = {types.get(k, "-") for k in ("ffn_gate", "ffn_up")}
            gu = next(iter(gu_vals)) if len(gu_vals) == 1 else " / ".join(sorted(gu_vals))
            down = str(types.get("ffn_down", "-"))
            norm_vals = {
                types.get(k, "-")
                for k in ("output_norm", "attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm")
            }
            norms = next(iter(norm_vals)) if len(norm_vals) == 1 else " / ".join(sorted(norm_vals))
            self._role_val_labels["embd"].setText(embd)
            self._role_val_labels["attn"].setText(attn)
            self._role_val_labels["ffn_gu"].setText(gu)
            self._role_val_labels["ffn_down"].setText(down)
            self._role_val_labels["norms"].setText(norms)
        except Exception:
            self.prof_name_tag.setText("invalid")
            self.verify_prof_chip.setText("invalid")

    def _set_source(self, path: Path) -> None:
        self.source_path = path.resolve()
        self._update_source_tray()
        cur_out = self.output_edit.text().strip()
        if not cur_out or cur_out == self._last_auto_output:
            stem = self.source_path.name if self.source_path.is_dir() else self.source_path.stem
            suggested = str(self.source_path.with_name(f"{stem}-dense.gguf"))
            self._last_auto_output = suggested
            self.output_edit.setText(suggested)
        self._plan_size_bytes = None
        self.plan_summary.setText(tr("conv.plan_empty", self.lang))
        self.plan_detail.setVisible(False)
        self.plan_disk.setVisible(False)
        self._update_manifest_preview()
        self._refresh_cmd_preview()
        self._check_output_collision()
        self._update_open_button_state()

    def _update_manifest_preview(self) -> None:
        out_txt = self.output_edit.text().strip()
        if out_txt:
            p = Path(out_txt)
            self.manifest_label.setText(str(p.with_suffix(".json")))
        else:
            self.manifest_label.setText(tr("conv.manifest_auto", self.lang))
        self._check_output_collision()

    def _check_output_collision(self) -> None:
        out_txt = self.output_edit.text().strip()
        if out_txt and Path(out_txt).exists():
            self.notice_banner.setText(tr("conv.exists_warn", self.lang, name=Path(out_txt).name))
            self.notice_banner.setVisible(True)
        else:
            self.notice_banner.setVisible(False)

    # ------------------------------------------------------------ Actions / Pickers
    def _switch_tab(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        for i, b in enumerate(self.tab_buttons):
            b.setChecked(i == idx)
        self._refresh_tab_icons()
        self.plan_btn.setVisible(idx == 0)
        self._refresh_primary_button()

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self)
        dlg.exec()

    def _pick_source_folder(self) -> None:
        start = str(self.source_path.parent) if self.source_path else str(REPO_ROOT)
        path = QFileDialog.getExistingDirectory(self, tr("tray.btn_folder", self.lang), start)
        if path:
            self._set_source(Path(path))

    def _pick_source_file(self) -> None:
        start = str(self.source_path.parent) if self.source_path else str(REPO_ROOT)
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("tray.btn_file", self.lang),
            start,
            "Model files (*.gguf *.safetensors);;GGUF (*.gguf);;Safetensors (*.safetensors);;All (*.*)",
        )
        if path:
            self._set_source(Path(path))

    def _pick_output_file(self) -> None:
        start = self.output_edit.text().strip() or (
            str(self.source_path.parent) if self.source_path else str(REPO_ROOT)
        )
        path, _ = QFileDialog.getSaveFileName(
            self, tr("conv.output_label", self.lang), start, "GGUF (*.gguf)"
        )
        if path:
            if not path.lower().endswith(".gguf"):
                path += ".gguf"
            self.output_edit.setText(path)

    def _pick_profile_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("conv.profile_label", self.lang), str(HERE), "JSON profiles (*.json)"
        )
        if path:
            idx = self.profile_combo.findData(path)
            if idx < 0:
                self.profile_combo.addItem(Path(path).name, path)
                idx = self.profile_combo.count() - 1
            self.profile_combo.setCurrentIndex(idx)

    def _pick_verify_file(self) -> None:
        start = self.verify_file_edit.text().strip() or str(REPO_ROOT)
        path, _ = QFileDialog.getOpenFileName(
            self, tr("ver.file_label", self.lang), start, "GGUF (*.gguf);;All (*.*)"
        )
        if path:
            self.verify_file_edit.setText(path)

    def _fill_ref_sha(self) -> None:
        if self._ref_sha256:
            self.verify_sha_edit.setText(self._ref_sha256)

    def _open_active_folder(self) -> None:
        target = None
        if self.source_path and self.source_path.exists():
            target = self.source_path if self.source_path.is_dir() else self.source_path.parent
        elif self.output_edit.text().strip():
            out = Path(self.output_edit.text().strip())
            if out.parent.exists():
                target = out.parent
        if target:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _open_output_folder(self) -> None:
        if self.last_output_path and self.last_output_path.parent.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_output_path.parent)))

    def _copy_cmd(self) -> None:
        QGuiApplication.clipboard().setText(self.cmd_preview.toPlainText())
        self.copy_cmd_btn.setText(tr("common.copied", self.lang))
        QTimer.singleShot(1400, lambda: self.copy_cmd_btn.setText(tr("common.copy", self.lang)))

    def _copy_verify_sha(self) -> None:
        if self._verify_sha:
            QGuiApplication.clipboard().setText(self._verify_sha)
            self.copy_sha_btn.setText(tr("common.copied", self.lang))
            QTimer.singleShot(1400, lambda: self.copy_sha_btn.setText(tr("common.copy", self.lang)))

    def _copy_log(self) -> None:
        QGuiApplication.clipboard().setText(self.log_view.toPlainText())
        self.copy_log_btn.setText(tr("common.copied", self.lang))
        QTimer.singleShot(1400, lambda: self.copy_log_btn.setText(tr("common.copy", self.lang)))

    def _clear_log(self) -> None:
        self.log_view.clear()
        self._log_lines = 0
        self._update_log_counter()
        self._update_tab_titles()

    # ------------------------------------------------------------ CLI builder & Runner
    def _cli_program_and_prefix(self) -> tuple[str, list[str]]:
        exe_candidate = HERE / "dense-gguf.exe"
        if getattr(sys, "frozen", False) and exe_candidate.exists():
            return str(exe_candidate), []
        return sys.executable, [str(HERE / "dense.py")]

    def _build_convert_args(self, plan_only: bool = False) -> list[str]:
        args: list[str] = []
        if plan_only:
            args.append("--plan")
        src = str(self.source_path) if self.source_path else "<source>"
        args.append(src)
        out = self.output_edit.text().strip()
        if out:
            args.append(out)
        args.extend(["--threads", str(self.threads_spin.value())])
        prof = self._current_profile_path()
        if prof:
            args.extend(["--profile", prof])
        lib = self.settings.get("lib_path", "")
        if lib:
            args.extend(["--lib", lib])
        sha = self.sha_edit.text().strip()
        if sha and not plan_only:
            args.extend(["--expect-sha256", sha])
        return args

    def _refresh_cmd_preview(self) -> None:
        prog, prefix = self._cli_program_and_prefix()
        parts = [prog, *prefix, *self._build_convert_args(plan_only=False)]
        quoted = [f'"{p}"' if (" " in p or "<" in p) else p for p in parts]
        self.cmd_preview.setPlainText(" ".join(quoted))

    def _append_log(self, text: str) -> None:
        for line in text.splitlines():
            self.log_view.appendPlainText(line)
            self._log_lines += 1
        self._update_log_counter()
        self._update_tab_titles()

    def _set_busy(self, state: str, foot_key: str, indeterminate: bool = True) -> None:
        self.state = state
        self._update_status_pill()
        self._set_foot_key(foot_key)
        busy = state in ("converting", "planning", "verifying")
        self.plan_btn.setEnabled(not busy)
        self._refresh_primary_button()
        if busy:
            self.progress.setRange(0, 0 if indeterminate else 100)
        else:
            self.progress.setRange(0, 100)

    def _on_primary_action(self) -> None:
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
            self._set_busy("idle", "foot.cancelled", indeterminate=False)
            self.progress.setValue(0)
            self._append_log("[CANCELLED]")
            return
        if self.stack.currentIndex() == 1:
            self._run_verify()
        else:
            self._run_convert()

    def _start_process(self, mode: str, args: list[str]) -> None:
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            return
        self.active_mode = mode
        self._stdout_buf = ""
        self._stderr_buf = ""
        prog, prefix = self._cli_program_and_prefix()
        full_args = [*prefix, *args]
        self._append_log(f"> {prog} {' '.join(full_args)}")

        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(REPO_ROOT))
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(self._on_stderr)
        self.proc.finished.connect(self._on_finished)
        self.proc.start(prog, full_args)

    def _run_plan(self) -> None:
        if not self.source_path or not self.source_path.exists():
            QMessageBox.warning(self, tr("app.title", self.lang), tr("conv.source_missing", self.lang))
            return
        self._plan_size_bytes = None
        self._plan_tensors = ""
        self._set_busy("planning", "foot.planning", indeterminate=True)
        self._start_process("plan", self._build_convert_args(plan_only=True))

    def _run_convert(self) -> None:
        if not self.source_path or not self.source_path.exists():
            QMessageBox.warning(self, tr("app.title", self.lang), tr("conv.source_missing", self.lang))
            return
        out = self.output_edit.text().strip()
        if out and Path(out).exists():
            QMessageBox.warning(
                self, tr("app.title", self.lang), tr("conv.exists_warn", self.lang, name=Path(out).name)
            )
            return
        self.open_out_btn.setVisible(False)
        self._set_busy("converting", "foot.converting_init", indeterminate=True)
        self._start_process("convert", self._build_convert_args(plan_only=False))

    def _run_verify(self) -> None:
        target = self.verify_file_edit.text().strip()
        if not target or not Path(target).exists():
            QMessageBox.warning(self, tr("app.title", self.lang), tr("ver.file_ph", self.lang))
            return
        self._verify_sha = ""
        self._verify_ok = None
        self._verify_counts = ""
        self.copy_sha_btn.setVisible(False)
        self.verify_badge.setVisible(False)
        self.verify_result_hint.setVisible(True)
        self.verify_result_hint.setText(tr("foot.verifying", self.lang))
        self.verify_result_sha.setVisible(False)
        self.verify_result_counts.setVisible(False)
        args = ["--verify", target]
        prof = self._current_profile_path()
        if prof:
            args.extend(["--profile", prof])
        sha = self.verify_sha_edit.text().strip()
        if sha:
            args.extend(["--expect-sha256", sha])
        self._set_busy("verifying", "foot.verifying", indeterminate=True)
        self._start_process("verify", args)

    def _on_stdout(self) -> None:
        if self.proc is None:
            return
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._stdout_buf += data
        while "\n" in self._stdout_buf:
            line, self._stdout_buf = self._stdout_buf.split("\n", 1)
            self._handle_line(line.rstrip("\r"))

    def _on_stderr(self) -> None:
        if self.proc is None:
            return
        data = bytes(self.proc.readAllStandardError()).decode("utf-8", errors="replace")
        self._stderr_buf += data
        while "\n" in self._stderr_buf:
            line, self._stderr_buf = self._stderr_buf.split("\n", 1)
            self._append_log(f"ERR: {line.rstrip()}")

    def _handle_line(self, line: str) -> None:
        if not line:
            return
        self._append_log(line)

        m_prog = PROGRESS_RE.match(line)
        if m_prog and self.active_mode == "convert":
            cur, total, tname, _dtype, _sec = m_prog.groups()
            cur_i, total_i = int(cur), max(1, int(total))
            self.progress.setRange(0, total_i)
            self.progress.setValue(cur_i)
            self._set_foot_key("foot.converting", cur=cur_i, total=total_i, name=tname)
            return

        m_size = SIZE_RE.search(line)
        if m_size:
            dst, bstr, gib = m_size.groups()
            self._plan_size_bytes = int(bstr.replace(",", ""))
            self._plan_size_gib = gib
            self.plan_summary.setText(tr("conv.plan_size", self.lang, gib=gib, bytes=bstr))
            self.plan_detail.setVisible(True)
            parent = Path(dst).parent
            if parent.exists():
                free_gb = shutil.disk_usage(parent).free / (2**30)
                need_gb = self._plan_size_bytes / (2**30)
                self.plan_disk.setVisible(True)
                if free_gb >= need_gb + 0.05:
                    self.plan_disk.setText(tr("conv.plan_disk", self.lang, free=f"{free_gb:.2f}"))
                else:
                    self.plan_disk.setText(
                        tr("conv.plan_disk_low", self.lang, free=f"{free_gb:.2f}", need=f"{need_gb:.2f}")
                    )
            return

        m_plan = PLAN_RE.match(line)
        if m_plan:
            _pname, count, dist = m_plan.groups()
            self._plan_tensors = f"{count} · {dist}"
            self.plan_detail.setText(tr("conv.plan_tensors", self.lang, count=count, dist=dist))
            self.plan_detail.setVisible(True)
            return

        m_sha = SHA_RE.match(line)
        if m_sha:
            self._verify_sha = m_sha.group(1)
            return

        if self.active_mode == "verify" and not line.startswith("{") and "{" in line and "}" in line:
            self._verify_counts = line

    def _on_finished(self, exit_code: int, _exit_status) -> None:
        if self._stdout_buf.strip():
            self._handle_line(self._stdout_buf.strip())
            self._stdout_buf = ""
        if self._stderr_buf.strip():
            self._append_log(f"ERR: {self._stderr_buf.strip()}")
            self._stderr_buf = ""

        mode = self.active_mode
        if self.state == "idle":
            return

        if exit_code == 0:
            if mode == "plan":
                self._set_busy("done", "foot.done_plan", indeterminate=False)
                self._last_foot_key = ("foot.done_plan", {"gib": self._plan_size_gib or "?"})
                self.foot_status.setText(tr("foot.done_plan", self.lang, gib=self._plan_size_gib or "?"))
                self.progress.setValue(100)
            elif mode == "convert":
                out_txt = self.output_edit.text().strip()
                if out_txt:
                    self.last_output_path = Path(out_txt)
                    self.verify_file_edit.setText(out_txt)
                    self.open_out_btn.setVisible(True)
                sec = "?"
                lines = self.log_view.toPlainText().splitlines()
                m = OK_SEC_RE.search(lines[-1]) if lines else None
                if m:
                    sec = m.group(1)
                self._set_busy("done", "foot.done_convert", indeterminate=False)
                self._last_foot_key = ("foot.done_convert", {"sec": sec})
                self.foot_status.setText(tr("foot.done_convert", self.lang, sec=sec))
                self.progress.setValue(100)
                self._check_output_collision()
            elif mode == "verify":
                self._verify_ok = True
                self._set_busy("done", "foot.done_verify", indeterminate=False)
                self.progress.setValue(100)
                self.verify_result_hint.setVisible(False)
                self.verify_badge.setText(tr("ver.result_ok", self.lang))
                set_prop(self.verify_badge, "state", "running")
                self.verify_badge.setVisible(True)
                if self._verify_sha:
                    self.verify_result_sha.setText(tr("ver.sha_out", self.lang, sha=self._verify_sha))
                    self.verify_result_sha.setVisible(True)
                    self.copy_sha_btn.setVisible(True)
                if self._verify_counts:
                    self.verify_result_counts.setText(self._verify_counts)
                    self.verify_result_counts.setVisible(True)
        else:
            self._set_busy("error", "foot.failed", indeterminate=False)
            self._last_foot_key = ("foot.failed", {"code": exit_code})
            self.foot_status.setText(tr("foot.failed", self.lang, code=exit_code))
            self.progress.setValue(0)
            if mode == "verify":
                self._verify_ok = False
                self.verify_result_hint.setVisible(False)
                self.verify_badge.setText(tr("ver.result_fail", self.lang))
                set_prop(self.verify_badge, "state", "error")
                self.verify_badge.setVisible(True)
                if self._verify_sha:
                    self.verify_result_sha.setText(tr("ver.sha_out", self.lang, sha=self._verify_sha))
                    self.verify_result_sha.setVisible(True)
                    self.copy_sha_btn.setVisible(True)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Dense Converter")
    load_fonts()
    win = DenseConverterStudio()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
