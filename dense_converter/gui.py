"""Strata Forge: universal PySide6 desktop GUI for GGUF & Safetensors conversion."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
REPO_ROOT = HERE.parent if HERE.name == "dense_converter" else HERE
STUDIO_DIR = REPO_ROOT / "strata-studio"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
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
    QIcon,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPixmap,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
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
    QHeaderView,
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
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gguf_forge import (
    IMATRIX_MATRIX_TYPES,
    ROLE_GROUPS,
    STANDARD_MATRIX_TYPES,
    VECTOR_TYPES,
    ConversionPlan,
    DiffusionInfo,
    DiffusionPlan,
    IMatrixData,
    LlamaBridgeInfo,
    ModelInfo,
    Tensor,
    default_lib,
    detect_llama_bridge,
    detect_torch_python,
    discover_profiles,
    find_ggml_libs,
    format_bytes,
    inspect_diffusion_safetensors,
    inspect_source,
    load_imatrix,
    load_profile,
    make_empty_custom_profile,
    plan_conversion,
    plan_diffusion_safetensors,
    profile_to_v2,
    save_profile,
    test_ggml_lib,
    validate_layer_spec,
)
from forge_console import ForgeHeroBand
from gui_hud import Eva02HudWidget, EvaVisorWidget
from gui_i18n import (
    LANGUAGE_LABELS,
    VALID_UI_LANGUAGES,
    localize_engine_error,
    localize_fallback,
    set_lang,
    theme_label,
    theme_short,
    tr,
)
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
from ui.telemetry import ConsoleFooterBar

SETTINGS_PATH = HERE / "converter_settings.json"
DEFAULT_THEME = "minimal"
DEFAULT_LANG = "en"
APP_USER_MODEL_ID = "Strata.Forge.Desktop.1"


def _asset_path(filename: str) -> Path | None:
    bases = [HERE / "assets", HERE / "dense_converter" / "assets", REPO_ROOT / "dense_converter" / "assets"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bases.append(Path(meipass) / "assets")
    for base in bases:
        cand = base / filename
        if cand.is_file():
            return cand
    return None


def _apply_windows_taskbar_icon(widget: QWidget) -> None:
    """Bind native Win32 HICON (big/small + class icon) and AppUserModel icon resource for Windows 11 taskbar."""
    if sys.platform != "win32":
        return
    if QGuiApplication.platformName().lower() != "windows":
        return
    ico = _asset_path("strata-forge.ico")
    if ico is None:
        return
    try:
        import ctypes
        import ctypes.wintypes as wt
        import uuid

        hwnd = int(widget.winId())
        if not hwnd:
            return
        ico_str = str(ico.resolve())

        # 1) Set window-level IPropertyStore (AUMID + RelaunchIconResource + DisplayName)
        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wt.DWORD),
                ("Data2", wt.WORD),
                ("Data3", wt.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _PROPERTYKEY(ctypes.Structure):
            _fields_ = [("fmtid", _GUID), ("pid", wt.DWORD)]

        class _PROPVARIANT(ctypes.Structure):
            _fields_ = [
                ("vt", wt.USHORT),
                ("r1", wt.WORD),
                ("r2", wt.WORD),
                ("r3", wt.WORD),
                ("val", ctypes.c_void_p),
                ("pad", ctypes.c_void_p),
            ]

        def _guid(s: str) -> _GUID:
            u = uuid.UUID(s)
            return _GUID(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))

        iid_ps = _guid("{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}")
        fmt_aum = _guid("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}")
        pkey_id = _PROPERTYKEY(fmt_aum, 5)
        pkey_icon = _PROPERTYKEY(fmt_aum, 3)
        pkey_name = _PROPERTYKEY(fmt_aum, 4)

        shell32 = ctypes.windll.shell32
        shell32.SHGetPropertyStoreForWindow.argtypes = [
            wt.HWND,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        shell32.SHGetPropertyStoreForWindow.restype = ctypes.c_long
        store = ctypes.c_void_p()
        if shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(iid_ps), ctypes.byref(store)) == 0 and store.value:
            vtbl = ctypes.cast(
                ctypes.cast(store, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            set_val = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT)
            )(vtbl[6])
            commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
            release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
            try:
                for pk, txt in (
                    (pkey_id, APP_USER_MODEL_ID),
                    (pkey_icon, f"{ico_str},0"),
                    (pkey_name, "Strata Forge"),
                ):
                    buf = ctypes.create_unicode_buffer(txt)
                    pv = _PROPVARIANT(31, 0, 0, 0, ctypes.addressof(buf), 0)  # VT_LPWSTR
                    set_val(store, ctypes.byref(pk), ctypes.byref(pv))
                commit(store)
            finally:
                release(store)

        # 2) Load native HICONs and set both WM_SETICON and class GCLP_HICON / GCLP_HICONSM
        u32 = ctypes.windll.user32
        u32.LoadImageW.restype = ctypes.c_void_p
        u32.LoadImageW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        u32.SendMessageW.restype = ctypes.c_void_p
        u32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
        u32.SetClassLongPtrW.restype = ctypes.c_void_p
        u32.SetClassLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]

        cx_big = max(48, int(u32.GetSystemMetrics(11)))  # SM_CXICON
        cy_big = max(48, int(u32.GetSystemMetrics(12)))  # SM_CYICON
        cx_sm = max(16, int(u32.GetSystemMetrics(49)))   # SM_CXSMICON
        cy_sm = max(16, int(u32.GetSystemMetrics(50)))   # SM_CYSMICON

        hbig = u32.LoadImageW(None, ico_str, 1, cx_big, cy_big, 0x0010)  # IMAGE_ICON, LR_LOADFROMFILE
        hsm = u32.LoadImageW(None, ico_str, 1, cx_sm, cy_sm, 0x0010)
        if hbig:
            u32.SendMessageW(hwnd, 0x0080, 1, hbig)  # WM_SETICON, ICON_BIG
            u32.SetClassLongPtrW(hwnd, -14, hbig)    # GCLP_HICON
        if hsm:
            u32.SendMessageW(hwnd, 0x0080, 0, hsm)   # WM_SETICON, ICON_SMALL
            u32.SetClassLongPtrW(hwnd, -34, hsm)     # GCLP_HICONSM

        old = getattr(widget, "_win_hicons", None)
        widget._win_hicons = (hbig, hsm)
        if old:
            for h in old:
                if h and h not in (hbig, hsm):
                    u32.DestroyIcon(ctypes.c_void_p(h))
    except Exception:
        pass


def forge_icon() -> QIcon:
    ico = _asset_path("strata-forge.ico")
    if ico is not None:
        ic = QIcon(str(ico))
        if not ic.isNull():
            return ic
    png = _asset_path("strata-forge.png")
    if png is not None:
        ic = QIcon(str(png))
        if not ic.isNull():
            return ic
    return logo_icon()


def forge_pixmap(size: int, theme_name: str = "dark") -> QPixmap:
    png = _asset_path("strata-forge.png")
    if png is not None:
        src = QPixmap(str(png))
        if not src.isNull():
            return src.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return logo_pixmap(size, theme_name)

COMMON_LAYER_ROLES: tuple[str, ...] = (
    "attn_v",
    "attn_q",
    "attn_k",
    "attn_output",
    "ffn_down",
    "ffn_gate",
    "ffn_up",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "token_embd|output",
)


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
    w = QFrame()
    w.setObjectName(kind)
    return w


def set_prop(w: QWidget, k: str, v) -> None:
    w.setProperty(k, v)
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def default_profile_path() -> str:
    for p in (
        HERE / "profiles" / "gyro-s-v1.json",
        HERE / "qwen3-dense-v1.json",
        REPO_ROOT / "dense_converter" / "profiles" / "gyro-s-v1.json",
        REPO_ROOT / "dense_converter" / "qwen3-dense-v1.json",
    ):
        if p.exists():
            return str(p.resolve())
    return str((HERE / "profiles" / "gyro-s-v1.json").resolve())


def default_threads() -> int:
    return min(6, os.cpu_count() or 1)


def load_settings() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "theme": DEFAULT_THEME,
        "lang": DEFAULT_LANG,
        "lib_path": str(default_lib()),
        "profile_path": default_profile_path(),
        "threads": default_threads(),
        "conflict": "error",
    }
    if not SETTINGS_PATH.exists():
        return defaults
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            defaults.update({k: v for k, v in data.items() if v is not None})
    except Exception:
        pass
    if defaults["theme"] not in THEME_ORDER:
        defaults["theme"] = DEFAULT_THEME
    if defaults["lang"] not in VALID_UI_LANGUAGES:
        defaults["lang"] = DEFAULT_LANG
    if defaults["lib_path"] and not Path(defaults["lib_path"]).is_file():
        auto_lib = default_lib()
        if auto_lib.is_file():
            defaults["lib_path"] = str(auto_lib)
    try:
        defaults["threads"] = max(1, min(32, int(defaults["threads"])))
    except Exception:
        defaults["threads"] = default_threads()
    if defaults["conflict"] not in ("error", "rename", "overwrite"):
        defaults["conflict"] = "error"
    if not defaults["lib_path"] or not Path(defaults["lib_path"]).exists():
        defaults["lib_path"] = str(default_lib())
    if not defaults["profile_path"] or not Path(defaults["profile_path"]).exists():
        defaults["profile_path"] = default_profile_path()
    return defaults


def save_settings(data: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_reference_sha256() -> str:
    for p in (HERE / "verification.json", REPO_ROOT / "dense_converter" / "verification.json"):
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                sha = data.get("reference_gguf", {}).get("sha256", "")
                if isinstance(sha, str) and len(sha) == 64:
                    return sha
            except Exception:
                pass
    return ""


class HardwarePlate(QFrame):
    """QFrame with optional stretched 3D hardware plate image for MAGI / EVA-01 / EVA-02."""

    def __init__(self, kind: str, plate_asset: str):
        super().__init__()
        self.setObjectName(kind)
        self._plate_folder = ""
        self._plate_asset = plate_asset
        self._glow_color: QColor | None = None
        self._glow_level = 0.0

    def set_hardware_plate(self, folder: str, asset: str = "") -> None:
        self._plate_folder = folder
        if asset:
            self._plate_asset = asset
        self.update()

    def set_glow(self, color: QColor | None, level: float = 0.0) -> None:
        self._glow_color = color
        self._glow_level = level
        self.update()

    def paintEvent(self, event):
        if self._plate_folder:
            pix = theme_asset_pixmap(self._plate_folder, self._plate_asset)
            if not pix.isNull():
                p = QPainter(self)
                p.setRenderHint(QPainter.SmoothPixmapTransform, True)
                p.drawPixmap(self.rect(), pix)
                if self._glow_color is not None and self._glow_level > 0.01:
                    c = QColor(self._glow_color)
                    c.setAlpha(int(145 * self._glow_level))
                    p.setPen(c)
                    p.drawRect(self.rect().adjusted(1, 1, -2, -2))
                    grad = QLinearGradient(0, 0, self.width(), 0)
                    c2 = QColor(self._glow_color)
                    c2.setAlpha(int(26 * self._glow_level))
                    grad.setColorAt(0.0, c2)
                    grad.setColorAt(0.5, QColor(0, 0, 0, 0))
                    grad.setColorAt(1.0, c2)
                    p.fillRect(QRect(2, 2, max(0, self.width() - 4), 2), grad)
                p.end()
                return
        super().paintEvent(event)


class SettingsDialog(QDialog):
    """Settings dialog styled identically to Strata Studio's OptionsDialog."""

    def __init__(self, parent: "StrataForgeStudio"):
        super().__init__(parent)
        self._host = parent
        self.lang = parent.lang
        self.setWindowTitle(tr("dlg.title", self.lang))
        self.setWindowIcon(forge_icon())
        self.setModal(True)
        self.setMinimumWidth(580)

        root = box(self, gap=14, pad=20)
        root.addWidget(label(tr("dlg.title", self.lang), "h"))
        root.addWidget(frame("rule"))

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        grid.addWidget(label(tr("dlg.lib_label", self.lang), "fieldLabel"), 0, 0, 1, 2)
        lib_row = box(row=True, gap=6)
        self.lib_edit = QLineEdit(parent.settings["lib_path"])
        self.lib_edit.setObjectName("monoInput")
        lib_pick = QPushButton(tr("out.browse", self.lang))
        lib_pick.setCursor(Qt.PointingHandCursor)
        lib_pick.clicked.connect(self._pick_lib)
        lib_auto = QPushButton(tr("dlg.lib_auto", self.lang))
        lib_auto.setObjectName("ghost")
        lib_auto.setCursor(Qt.PointingHandCursor)
        lib_auto.clicked.connect(self._auto_lib)
        lib_test = QPushButton(tr("dlg.lib_test", self.lang))
        lib_test.setObjectName("ghost")
        lib_test.setCursor(Qt.PointingHandCursor)
        lib_test.clicked.connect(self._test_lib)
        lib_row.addWidget(self.lib_edit, 1)
        lib_row.addWidget(lib_pick)
        lib_row.addWidget(lib_auto)
        lib_row.addWidget(lib_test)
        grid.addLayout(lib_row, 1, 0, 1, 2)

        self.lib_status = label("", "hint", True)
        grid.addWidget(self.lib_status, 2, 0, 1, 2)

        grid.addWidget(label(tr("dlg.theme_label", self.lang), "fieldLabel"), 3, 0)
        self.theme_combo = QComboBox()
        parent._attach_combo_arrow(self.theme_combo, register=False)
        for tname in THEME_ORDER:
            self.theme_combo.addItem(theme_label(tname, self.lang), tname)
        idx = self.theme_combo.findData(parent.theme_name)
        if idx >= 0:
            self.theme_combo.setCurrentIndex(idx)
        grid.addWidget(self.theme_combo, 3, 1)

        grid.addWidget(label(tr("dlg.lang_label", self.lang), "fieldLabel"), 4, 0)
        self.lang_combo = QComboBox()
        parent._attach_combo_arrow(self.lang_combo, register=False)
        for code in VALID_UI_LANGUAGES:
            self.lang_combo.addItem(LANGUAGE_LABELS[code], code)
        lidx = self.lang_combo.findData(parent.lang)
        if lidx >= 0:
            self.lang_combo.setCurrentIndex(lidx)
        grid.addWidget(self.lang_combo, 4, 1)

        grid.addWidget(label(tr("dlg.threads_label", self.lang), "fieldLabel"), 5, 0)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 32)
        self.threads_spin.setValue(int(parent.settings["threads"]))
        grid.addWidget(self.threads_spin, 5, 1)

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

        self._test_lib()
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
            self._test_lib()

    def _auto_lib(self) -> None:
        found = find_ggml_libs([HERE])
        if found:
            self.lib_edit.setText(str(found[0]))
        self._test_lib()

    def _test_lib(self) -> None:
        p = Path(self.lib_edit.text().strip())
        ok, msg, _types = test_ggml_lib(p)
        self.lib_status.setText(f"ggml-base: {msg}")

    def _reset(self) -> None:
        self.lib_edit.setText(str(default_lib()))
        self.threads_spin.setValue(default_threads())
        self.theme_combo.setCurrentIndex(THEME_ORDER.index(DEFAULT_THEME))
        self.lang_combo.setCurrentIndex(VALID_UI_LANGUAGES.index(DEFAULT_LANG))
        self._test_lib()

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


class StrataForgeStudio(QWidget):
    """Universal mixed-precision model converter & inspector GUI (GGUF & Safetensors)."""

    def __init__(self):
        super().__init__()
        self.setObjectName("main")
        self.setAcceptDrops(True)
        self.setWindowTitle("Strata Forge")
        self.setWindowIcon(forge_icon())
        self.resize(1260, 820)
        self.setMinimumSize(960, 680)

        self.settings = load_settings()
        self.theme_name: str = self.settings["theme"]
        self.lang: str = set_lang(self.settings["lang"])

        # Model & live plan state (LLM GGUF or Diffusion Safetensors)
        self.source_path: Path | None = None
        self.source_mode: str = "llm"  # "llm" | "diffusion"
        self.model_info: ModelInfo | None = None
        self._model_meta: dict[str, bytes] | None = None
        self._model_tensors: list[Tensor] | None = None
        self.current_plan: ConversionPlan | None = None

        # Diffusion Safetensors state
        self.diff_info: DiffusionInfo | None = None
        self._diff_header: dict[str, dict[str, Any]] | None = None
        self.diff_plan: DiffusionPlan | None = None
        self.lora_path: Path | None = None
        self._torch_py, self._has_comfy_kitchen = detect_torch_python()

        # Active editable profile state
        self._preset_profile_path: Path | None = None
        self._raw_loaded_profile: dict[str, Any] = {}
        self.active_profile: dict[str, Any] = make_empty_custom_profile("gyro-s-v1")
        self._profile_dirty: bool = False
        self._updating_profile_ui: bool = False
        self._temp_profile_file: Path | None = None

        # imatrix state
        self.imatrix_path: Path | None = None
        self.imatrix_data: IMatrixData | None = None

        # Bridge detection (lazy/fast)
        self.bridge_info: LlamaBridgeInfo = detect_llama_bridge()

        # Process & run state
        self.last_output_path: Path | None = None
        self._last_auto_output: str = ""
        self._bridge_target_path: Path | None = None
        self.state: str = "idle"  # idle, planning, converting, verifying, bridging, done, error
        self.active_mode: str = ""  # convert, verify, bridge
        self.proc: QProcess | None = None
        self._stdout_buf = ""
        self._stderr_buf = ""
        self._log_lines = 0
        self._last_error_msg = ""
        self._last_foot_key: tuple[str, dict[str, Any]] = ("foot.ready", {})
        self._verify_result: dict[str, Any] | None = None
        self._ref_sha256: str = load_reference_sha256()

        # Localization / theming registries
        self._i18n_texts: list[tuple[object, str]] = []
        self._i18n_tips: list[tuple[object, str]] = []
        self._i18n_placeholders: list[tuple[object, str]] = []
        self._themed_buttons: list[tuple[QPushButton, str, str, int]] = []
        self._combo_arrows: list[QLabel] = []
        self._tab_icon_names = ("sliders", "layers", "check", "log")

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
        self._load_selected_preset()
        self._apply_theme(self.theme_name, persist=False)
        self._retranslate_ui()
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
        text: str,
        slot,
        pic: str = "",
        style: str = "",
        tip: str = "",
        icon_size: int = 15,
        icon_role: str = "icon",
    ) -> QPushButton:
        b = QPushButton(text)
        if style:
            b.setObjectName(style)
        if pic:
            b.setIcon(icon(pic, palette(self.theme_name)[icon_role], icon_size))
            b.setIconSize(QSize(icon_size, icon_size))
            self._themed_buttons.append((b, pic, icon_role, icon_size))
        if tip:
            b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(slot)
        return b

    def _attach_combo_arrow(self, combo: QComboBox, register: bool = True, shrinkable: bool = True) -> None:
        if shrinkable:
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
        arr = QLabel(combo)
        arr.setAttribute(Qt.WA_TransparentForMouseEvents)
        arr.setAlignment(Qt.AlignCenter)
        arr.setPixmap(icon("down", palette(self.theme_name)["icon_muted"], 14).pixmap(14, 14))
        arr.setFixedSize(16, 16)
        orig_resize = combo.resizeEvent

        def _on_resize(ev, c=combo, a=arr, fn=orig_resize):
            fn(ev)
            a.move(c.width() - 22, (c.height() - a.height()) // 2)

        combo.resizeEvent = _on_resize
        if register:
            self._combo_arrows.append(arr)

    def _set_foot_key(self, key: str, **kwargs) -> None:
        self._last_foot_key = (key, kwargs)
        msg = tr(key, self.lang, **kwargs)
        self.foot_status.setText(msg)
        if hasattr(self, "console_footer"):
            self.console_footer.set_ticker(msg)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self._switch_tab(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self._switch_tab(1))
        QShortcut(QKeySequence("Ctrl+3"), self, lambda: self._switch_tab(2))
        QShortcut(QKeySequence("Ctrl+4"), self, lambda: self._switch_tab(3))
        QShortcut(QKeySequence("Ctrl+T"), self, self._toggle_theme)
        QShortcut(QKeySequence("Ctrl+Return"), self, self._on_primary_action)

    # ------------------------------------------------------------ Events
    def showEvent(self, event):
        super().showEvent(event)
        set_windows_titlebar_theme(self, palette(self.theme_name)["is_dark"] == "1")
        _apply_windows_taskbar_icon(self)
        if not getattr(self, "_taskbar_icon_scheduled", False):
            self._taskbar_icon_scheduled = True
            QTimer.singleShot(50, lambda: _apply_windows_taskbar_icon(self))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 1040
        if hasattr(self, "eva_visor"):
            self.eva_visor.set_compact(compact)
        if hasattr(self, "eva02_hud"):
            self.eva02_hud.set_compact(compact)
        if self.theme_name in ("eva01", "eva02") and hasattr(self, "main_layout"):
            side_pad = 32 if self.width() >= 1080 else 16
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
        if self.stack.currentIndex() == 2 and dropped.is_file() and dropped.suffix.lower() in (".gguf", ".safetensors"):
            self._set_verify_file(dropped)
        elif dropped.is_file() and dropped.suffix.lower() in (".imatrix", ".dat"):
            self._load_imatrix_file(dropped)
        elif dropped.is_file() and dropped.suffix.lower() == ".json":
            self._import_profile_path(dropped)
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
            busy = self.state in ("converting", "planning", "verifying", "bridging")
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
            busy = self.state in ("converting", "planning", "verifying", "bridging")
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
        busy = self.state in ("converting", "planning", "verifying", "bridging")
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

        is_magi = name == "magi"
        is_eva01 = name == "eva01"
        is_eva02 = name == "eva02"
        is_hw = is_magi or is_eva01 or is_eva02
        self.brand_mark.setPixmap(forge_pixmap(28 if is_hw else 24, name))

        if is_hw:
            folder = name
            side_pad = 26 if (is_eva01 or is_eva02) and self.width() >= 1080 else 10
            self.main_layout.setContentsMargins(side_pad, 6, side_pad, 6)
            self.header_bar_layout.setContentsMargins(16, 6, 16, 6)
            self.tray_layout.setContentsMargins(14, 7, 14, 7)
            self.header_rail.set_hardware_plate(folder, f"{folder}-rail.png")
            self.tray.set_hardware_plate(folder, f"{folder}-bar.png")
            self.foot.set_hardware_plate(folder, f"{folder}-bar.png")
        else:
            self.main_layout.setContentsMargins(0, 0, 0, 0)
            self.header_bar_layout.setContentsMargins(20, 8, 20, 8)
            self.tray_layout.setContentsMargins(20, 6, 20, 6)
            self.header_rail.set_hardware_plate("")
            self.tray.set_hardware_plate("")
            self.foot.set_hardware_plate("")

        compact = self.width() < 1040
        self.eva_visor.setVisible(is_eva01)
        self.eva_visor.set_compact(compact)
        self.eva02_hud.setVisible(is_eva02)
        self.eva02_hud.set_compact(compact)
        self._set_eva_effects_enabled(is_eva01 or is_eva02)
        if hasattr(self, "hero_band"):
            self.hero_band.set_theme(name)

        for b, pic, role, sz in self._themed_buttons:
            b.setIcon(icon(pic, t[role], sz))
        chev = icon("down", t["icon_muted"], 14).pixmap(14, 14)
        for arr in self._combo_arrows:
            arr.setPixmap(chev)
        self.tray_badge_icon.setPixmap(icon("cube", t["accent"], 17).pixmap(17, 17))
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
            icon(ico_map.get(self.theme_name, "chip"), t["accent"] if (is_hw or is_minimal) else t["icon"], 14)
        )
        self.theme_btn.setToolTip(tr("theme.tip", self.lang))

    def _refresh_tab_icons(self) -> None:
        # Panel tabs use clean Basalt underline typography
        return

    def _refresh_primary_button(self) -> None:
        t = palette(self.theme_name)
        busy = self.state in ("converting", "planning", "verifying", "bridging")
        is_hw = self.theme_name in ("magi", "eva01", "eva02")
        if busy:
            self.run_btn.setText(tr("foot.stop", self.lang))
            target_obj = "stop" if is_hw else "outlineStop"
            if self.run_btn.objectName() != target_obj:
                self.run_btn.setObjectName(target_obj)
                self.run_btn.style().unpolish(self.run_btn)
                self.run_btn.style().polish(self.run_btn)
            ico_color = "#FFF4EC" if is_hw else t["error"]
            self.run_btn.setIcon(icon("stop", ico_color, 13))
        else:
            on_verify = self.stack.currentIndex() == 2
            self.run_btn.setText(tr("ver.run" if on_verify else "foot.convert", self.lang))
            target_obj = "primary" if is_hw else "outlineCta"
            if self.run_btn.objectName() != target_obj:
                self.run_btn.setObjectName(target_obj)
                self.run_btn.style().unpolish(self.run_btn)
                self.run_btn.style().polish(self.run_btn)
            ico_color = t["cta_ink"]
            self.run_btn.setIcon(icon("check" if on_verify else "start", ico_color, 13))

    # ------------------------------------------------------------ Build UI
    def _build_ui(self) -> None:
        main = box(self, gap=0, pad=0)
        self.main_layout = main

        # ==================== TOP BAR (Basalt 1:1 Shell) ====================
        self.header_rail = HardwarePlate("topBar", "magi-rail.png")
        bar = box(self.header_rail, row=True, gap=10, pad=0)
        bar.setContentsMargins(20, 8, 20, 8)
        self.header_bar_layout = bar

        self.brand_mark = label()
        self.brand_mark.setPixmap(forge_pixmap(24, self.theme_name))
        self.brand_mark.setFixedSize(26, 26)
        bar.addWidget(self.brand_mark)

        brand_row = box(row=True, gap=4)
        self.brand_primary = label("STRATA", "brand")
        self.brand_slash = label("/", "brandSlash")
        self.brand_sub = label("Forge", "brandSub")
        brand_row.addWidget(self.brand_primary)
        brand_row.addWidget(self.brand_slash)
        brand_row.addWidget(self.brand_sub)
        bar.addLayout(brand_row)
        bar.addSpacing(4)

        self.model_pill = QPushButton("no model")
        self.model_pill.setObjectName("modelPill")
        self.model_pill.setCursor(Qt.PointingHandCursor)
        set_prop(self.model_pill, "state", "stopped")
        self.model_pill.clicked.connect(self._pick_source_file)
        bar.addWidget(self.model_pill)

        self.status_pill = label(tr("status.idle", self.lang), "status")
        set_prop(self.status_pill, "state", "stopped")
        bar.addWidget(self.status_pill)

        self.eva_visor = EvaVisorWidget()
        self._reg_tip(self.eva_visor, "visor.eva01_tip")
        bar.addWidget(self.eva_visor, 0, Qt.AlignVCenter)

        self.eva02_hud = Eva02HudWidget()
        self._reg_tip(self.eva02_hud, "visor.eva02_tip")
        bar.addWidget(self.eva02_hud, 0, Qt.AlignVCenter)

        bar.addStretch(1)

        self.run_btn = QPushButton(tr("foot.convert", self.lang))
        self.run_btn.setObjectName("outlineCta")
        self.run_btn.setIconSize(QSize(13, 13))
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.clicked.connect(self._on_primary_action)
        bar.addWidget(self.run_btn)

        self.engine_chip = QPushButton(tr("engine.ready", self.lang))
        self.engine_chip.setObjectName("engineChip")
        self.engine_chip.setCursor(Qt.PointingHandCursor)
        self.engine_chip.clicked.connect(self._open_settings)
        bar.addWidget(self.engine_chip)

        self.theme_btn = QPushButton(f" {theme_short(self.theme_name, self.lang)}")
        self.theme_btn.setObjectName("themeBtn")
        self.theme_btn.setIconSize(QSize(14, 14))
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self._toggle_theme)
        bar.addWidget(self.theme_btn)

        settings_btn = self._btn(
            "",
            self._open_settings,
            "settings",
            "ghost",
            icon_size=15,
            tip=tr("header.settings_tip", self.lang),
        )
        self._reg_tip(settings_btn, "header.settings_tip")
        bar.addWidget(settings_btn)
        main.addWidget(self.header_rail)

        # ==================== COMPACT HAIRLINE SOURCE STRIP ====================
        self.tray = HardwarePlate("sourceStrip", "magi-bar.png")
        set_prop(self.tray, "loaded", False)
        tr_lay = box(self.tray, row=True, gap=10, pad=6)
        tr_lay.setContentsMargins(20, 6, 20, 6)
        self.tray_layout = tr_lay

        self.tray_badge_icon = label()
        self.tray_badge_icon.setFixedSize(20, 20)
        tr_lay.addWidget(self.tray_badge_icon)

        names = box(gap=1)
        title_line = box(row=True, gap=8)
        self.tray_title = label(tr("tray.empty_title", self.lang), "h2")
        self.tray_kind_chip = label("", "metaChip")
        self.tray_kind_chip.setVisible(False)
        self.tray_arch_chip = label("", "folderTag")
        self.tray_arch_chip.setVisible(False)
        self.tray_title.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        title_line.addWidget(self.tray_title)
        title_line.addWidget(self.tray_kind_chip)
        title_line.addWidget(self.tray_arch_chip)
        title_line.addStretch(1)
        names.addLayout(title_line)

        self.tray_sub = label(tr("tray.empty_sub", self.lang), "hint", False)
        self.tray_sub.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        names.addWidget(self.tray_sub)
        tr_lay.addLayout(names, 1)

        btn_folder = self._btn(
            tr("tray.btn_folder", self.lang),
            self._pick_source_folder,
            "folder",
            "ghost",
            icon_size=14,
            tip=tr("tray.btn_folder_tip", self.lang),
        )
        self._reg_text(btn_folder, "tray.btn_folder")
        self._reg_tip(btn_folder, "tray.btn_folder_tip")
        tr_lay.addWidget(btn_folder)

        btn_file = self._btn(
            tr("tray.btn_file", self.lang),
            self._pick_source_file,
            "file",
            "ghost",
            icon_size=14,
            tip=tr("tray.btn_file_tip", self.lang),
        )
        self._reg_text(btn_file, "tray.btn_file")
        self._reg_tip(btn_file, "tray.btn_file_tip")
        tr_lay.addWidget(btn_file)

        self.btn_open_src = self._btn(
            tr("tray.btn_open", self.lang),
            self._open_active_folder,
            "external",
            "ghost",
            icon_size=14,
            tip=tr("tray.btn_open_tip", self.lang),
        )
        self._reg_text(self.btn_open_src, "tray.btn_open")
        self._reg_tip(self.btn_open_src, "tray.btn_open_tip")
        tr_lay.addWidget(self.btn_open_src)
        main.addWidget(self.tray)

        # ==================== HERO 3-COL TELEMETRY BAND ====================
        self.hero_band = ForgeHeroBand(theme_name=self.theme_name, lang=self.lang)
        main.addWidget(self.hero_band, 0)

        # ==================== HAIRLINE PANEL TABS + STACK ====================
        tab_row = box(row=True, gap=4, pad=0)
        tab_row.setContentsMargins(20, 0, 20, 0)
        self.tab_buttons: list[QPushButton] = []
        tab_meta = (
            ("tab.convert", "tab.convert_tip"),
            ("tab.tensors", "tab.tensors_tip"),
            ("tab.verify", "tab.verify_tip"),
            ("tab.log", "tab.log_tip"),
        )
        for idx, (tkey, tipkey) in enumerate(tab_meta):
            b = QPushButton(tr(tkey, self.lang))
            b.setObjectName("panelTabBtn")
            b.setCheckable(True)
            b.setChecked(idx == 0)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(tr(tipkey, self.lang))
            b.clicked.connect(lambda _=False, i=idx: self._switch_tab(i))
            self.tab_buttons.append(b)
            tab_row.addWidget(b)
        tab_row.addStretch(1)
        main.addLayout(tab_row)
        main.addWidget(frame("rule"))

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_convert_tab())
        self.stack.addWidget(self._build_tensors_tab())
        self.stack.addWidget(self._build_verify_tab())
        self.stack.addWidget(self._build_log_tab())
        main.addWidget(self.stack, 1)

        # ==================== SINGLE-LINE CONSOLE FOOTER ====================
        self.foot = HardwarePlate("footDeck", "magi-bar.png")
        fl = box(self.foot, gap=0, pad=0)
        self.foot_layout = fl
        self.console_footer = ConsoleFooterBar()
        self.progress = self.console_footer.progress
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.foot_status = label(tr("foot.ready", self.lang), "footerTicker")
        self.foot_status.setVisible(False)

        self.open_out_btn = self._btn(
            tr("foot.open_out", self.lang),
            self._open_output_folder,
            "folder",
            "ghost",
            icon_size=13,
        )
        self._reg_text(self.open_out_btn, "foot.open_out")
        self.open_out_btn.setVisible(False)
        self.console_footer.extra_layout.addWidget(self.open_out_btn)

        fl.addWidget(self.console_footer)
        main.addWidget(self.foot)

    # ------------------------------------------------------------ Convert Tab
    def _build_convert_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        page = QWidget()
        lay = box(page, gap=10, pad=14)

        # 1. Model card (auto-populated on drop)
        model_card = frame("subcard")
        ml = box(model_card, gap=6, pad=12)
        mhdr = box(row=True, gap=8)
        mhdr.addWidget(self._reg_text(label("", "sectionTitle"), "model.card"))
        self.model_summary_chip = label("", "metaChip")
        self.model_summary_chip.setVisible(False)
        mhdr.addWidget(self.model_summary_chip)
        mhdr.addStretch(1)
        self.bridge_btn = self._btn(
            tr("model.bridge_btn", self.lang),
            self._run_bridge_convert,
            "refresh",
            icon_size=14,
        )
        self._reg_text(self.bridge_btn, "model.bridge_btn")
        self.bridge_btn.setVisible(False)
        mhdr.addWidget(self.bridge_btn)
        ml.addLayout(mhdr)

        self.model_empty_lbl = self._reg_text(label("", "hint", True), "model.empty")
        ml.addWidget(self.model_empty_lbl)

        self.model_grid_wrap = QWidget()
        mg = QGridLayout(self.model_grid_wrap)
        mg.setContentsMargins(0, 2, 0, 0)
        mg.setHorizontalSpacing(18)
        mg.setVerticalSpacing(4)
        self._model_val_labels: dict[str, QLabel] = {}
        spec_cells = (
            ("arch", "model.arch", 0, 0),
            ("layers", "model.layers", 0, 1),
            ("dims", "model.dims", 0, 2),
            ("heads", "model.heads", 0, 3),
            ("vocab", "model.vocab", 1, 0),
            ("source", "model.source", 1, 1),
            ("experts", "model.experts", 1, 2),
        )
        for key, lkey, r, c in spec_cells:
            cell = box(gap=1)
            k_lbl = self._reg_text(label("", "muted"), lkey)
            v_lbl = label("-", "mono")
            cell.addWidget(k_lbl)
            cell.addWidget(v_lbl)
            mg.addLayout(cell, r, c)
            self._model_val_labels[key] = v_lbl
        self.model_grid_wrap.setVisible(False)
        ml.addWidget(self.model_grid_wrap)

        self.model_warn_lbl = label("", "notice", True)
        self.model_warn_lbl.setVisible(False)
        ml.addWidget(self.model_warn_lbl)
        lay.addWidget(model_card)

        # 2. Main two-column workspace: Left = Precision Editor, Right = Live Plan + Output + Advanced
        cols = QGridLayout()
        cols.setHorizontalSpacing(12)
        cols.setVerticalSpacing(10)

        # --- Left column: Precision card ---
        prec_card = frame("subcard")
        pl = box(prec_card, gap=8, pad=12)

        phdr = box(row=True, gap=6)
        phdr.addWidget(self._reg_text(label("", "sectionTitle"), "prec.card"))
        self.prof_dirty_tag = label("", "folderTag")
        self.prof_dirty_tag.setVisible(False)
        phdr.addWidget(self.prof_dirty_tag)
        phdr.addStretch(1)
        self.show_all_groups_cb = QCheckBox(tr("prec.show_all_groups", self.lang))
        self._reg_text(self.show_all_groups_cb, "prec.show_all_groups")
        self.show_all_groups_cb.toggled.connect(self._sync_group_visibility)
        phdr.addWidget(self.show_all_groups_cb)
        pl.addLayout(phdr)

        # Preset combo (full width) + compact action bar below so left column stays narrow & clean
        self.profile_combo = QComboBox()
        self._attach_combo_arrow(self.profile_combo)
        self.profile_combo.currentIndexChanged.connect(self._on_preset_selected)
        pl.addWidget(self.profile_combo)

        prof_btns = box(row=True, gap=6)
        save_btn = self._btn(
            tr("prec.save_as", self.lang),
            self._save_profile_as,
            "save",
            "ghost",
            tip=tr("prec.save_tip", self.lang),
            icon_size=14,
        )
        self._reg_text(save_btn, "prec.save_as")
        self._reg_tip(save_btn, "prec.save_tip")
        imp_btn = self._btn(tr("prec.import", self.lang), self._pick_profile_file, "folder", "ghost", icon_size=14)
        self._reg_text(imp_btn, "prec.import")
        rst_btn = self._btn(tr("prec.reset", self.lang), self._reset_profile, "refresh", "ghost", icon_size=14)
        self._reg_text(rst_btn, "prec.reset")
        prof_btns.addWidget(save_btn)
        prof_btns.addWidget(imp_btn)
        prof_btns.addWidget(rst_btn)
        prof_btns.addStretch(1)
        pl.addLayout(prof_btns)

        # Role group interactive dropdowns
        self._group_rows: dict[str, tuple[QWidget, QComboBox]] = {}
        groups_wrap = QWidget()
        gl = box(groups_wrap, gap=5, pad=0)
        for gkey in ROLE_GROUPS:
            row_w = QWidget()
            rl = box(row_w, row=True, gap=8, pad=0)
            glbl = self._reg_text(label("", "muted"), f"group.{gkey}")
            combo = QComboBox()
            combo.setMinimumWidth(118)
            self._attach_combo_arrow(combo)
            self._populate_dtype_combo(combo, is_vector=(gkey == "norms"))
            combo.currentIndexChanged.connect(lambda _=0, g=gkey: self._on_group_dtype_changed(g))
            rl.addWidget(glbl, 1)
            rl.addWidget(combo)
            gl.addWidget(row_w)
            self._group_rows[gkey] = (row_w, combo)
        pl.addWidget(groups_wrap)

        pl.addWidget(frame("rule"))

        # Collapsible Layer Rules section
        self.rules_toggle_btn = self._btn(
            tr("prec.layer_rules_toggle", self.lang, count=0),
            self._toggle_rules_panel,
            "layers",
            "ghost",
            icon_size=14,
        )
        self.rules_toggle_btn.setCheckable(True)
        pl.addWidget(self.rules_toggle_btn)

        self.rules_panel = QWidget()
        rpl = box(self.rules_panel, gap=6, pad=0)

        # Add-rule input row
        add_row = box(row=True, gap=6)
        self.rule_role_combo = QComboBox()
        self.rule_role_combo.setEditable(True)
        self.rule_role_combo.addItems(list(COMMON_LAYER_ROLES))
        self.rule_role_combo.setMinimumWidth(90)
        self._attach_combo_arrow(self.rule_role_combo)

        self.rule_layers_edit = QLineEdit()
        self.rule_layers_edit.setObjectName("monoInput")
        self.rule_layers_edit.setMinimumWidth(70)
        self._reg_ph(self.rule_layers_edit, "prec.rule_layers_ph")
        self._reg_tip(self.rule_layers_edit, "prec.rule_layers_tip")

        self.rule_dtype_combo = QComboBox()
        self.rule_dtype_combo.setMinimumWidth(84)
        self._attach_combo_arrow(self.rule_dtype_combo)
        self._populate_dtype_combo(self.rule_dtype_combo, is_vector=False)
        self.rule_dtype_combo.setCurrentText("Q6_K")

        add_rule_btn = self._btn(tr("prec.rule_add", self.lang), self._add_layer_rule, "plus", icon_size=14)
        self._reg_text(add_rule_btn, "prec.rule_add")

        add_row.addWidget(self.rule_role_combo, 3)
        add_row.addWidget(self.rule_layers_edit, 3)
        add_row.addWidget(self.rule_dtype_combo, 2)
        add_row.addWidget(add_rule_btn)
        rpl.addLayout(add_row)

        self.rules_list_wrap = QWidget()
        self.rules_list_lay = box(self.rules_list_wrap, gap=4, pad=0)
        rpl.addWidget(self.rules_list_wrap)
        self.rules_panel.setVisible(False)
        pl.addWidget(self.rules_panel)

        pl.addWidget(frame("rule"))

        # Optional imatrix loader
        pl.addWidget(self._reg_text(label("", "fieldLabel"), "prec.imatrix_label"))
        im_row = box(row=True, gap=6)
        self.imatrix_status_lbl = label(tr("prec.imatrix_none", self.lang), "hint", True)
        im_pick = self._btn(tr("prec.imatrix_pick", self.lang), self._pick_imatrix_file, "upload", "ghost", icon_size=14)
        self._reg_text(im_pick, "prec.imatrix_pick")
        self.imatrix_clear_btn = self._btn(tr("prec.imatrix_clear", self.lang), self._clear_imatrix, "clear", "ghost", icon_size=14)
        self._reg_text(self.imatrix_clear_btn, "prec.imatrix_clear")
        self.imatrix_clear_btn.setVisible(False)
        im_row.addWidget(self.imatrix_status_lbl, 1)
        im_row.addWidget(im_pick)
        im_row.addWidget(self.imatrix_clear_btn)
        pl.addLayout(im_row)

        pl.addStretch(1)

        # --- Left column page 1: Diffusion Safetensors Precision Card ---
        diff_card = frame("subcard")
        dl = box(diff_card, gap=9, pad=12)
        dl.addWidget(self._reg_text(label("", "sectionTitle"), "diff.card"))
        diff_note = self._reg_text(label("", "hint", True), "diff.fast_note")
        diff_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        dl.addWidget(diff_note)

        dl.addWidget(self._reg_text(label("", "fieldLabel"), "diff.format_label"))
        self.diff_fmt_combo = QComboBox()
        self._attach_combo_arrow(self.diff_fmt_combo)
        for fcode in ("int8_convrot", "w4a4_convrot", "fp16", "bf16"):
            self.diff_fmt_combo.addItem("", fcode)
        self.diff_fmt_combo.currentIndexChanged.connect(self._on_diff_option_changed)
        dl.addWidget(self.diff_fmt_combo)

        dl.addWidget(self._reg_text(label("", "fieldLabel"), "diff.device_label"))
        self.diff_dev_combo = QComboBox()
        self._attach_combo_arrow(self.diff_dev_combo)
        self.diff_dev_combo.addItem("", "auto")
        self.diff_dev_combo.addItem("CUDA", "cuda")
        self.diff_dev_combo.addItem("CPU", "cpu")
        self.diff_dev_combo.currentIndexChanged.connect(self._on_diff_option_changed)
        dl.addWidget(self.diff_dev_combo)

        self.diff_keep_clip_cb = QCheckBox(tr("diff.keep_clip_vae", self.lang))
        self.diff_keep_clip_cb.setChecked(True)
        self._reg_text(self.diff_keep_clip_cb, "diff.keep_clip_vae")
        self.diff_keep_clip_cb.toggled.connect(self._on_diff_option_changed)
        dl.addWidget(self.diff_keep_clip_cb)

        self.diff_all_2d_cb = QCheckBox(tr("diff.quant_all_2d", self.lang))
        self.diff_all_2d_cb.setChecked(False)
        self._reg_text(self.diff_all_2d_cb, "diff.quant_all_2d")
        self.diff_all_2d_cb.toggled.connect(self._on_diff_option_changed)
        dl.addWidget(self.diff_all_2d_cb)

        dl.addWidget(frame("rule"))

        dl.addWidget(self._reg_text(label("", "fieldLabel"), "diff.lora_label"))
        lora_row = box(row=True, gap=6)
        self.lora_status_lbl = label(tr("diff.lora_none", self.lang), "hint", True)
        lora_pick = self._btn(tr("out.browse", self.lang), self._pick_lora_file, "upload", "ghost", icon_size=14)
        self._reg_text(lora_pick, "out.browse")
        self.lora_clear_btn = self._btn(tr("prec.imatrix_clear", self.lang), self._clear_lora, "clear", "ghost", icon_size=14)
        self._reg_text(self.lora_clear_btn, "prec.imatrix_clear")
        self.lora_clear_btn.setVisible(False)
        lora_row.addWidget(self.lora_status_lbl, 1)
        lora_row.addWidget(lora_pick)
        lora_row.addWidget(self.lora_clear_btn)
        dl.addLayout(lora_row)

        ls_row = box(row=True, gap=8)
        ls_row.addWidget(self._reg_text(label("", "muted"), "diff.lora_strength"))
        self.lora_strength_spin = QDoubleSpinBox()
        self.lora_strength_spin.setRange(0.0, 2.0)
        self.lora_strength_spin.setSingleStep(0.05)
        self.lora_strength_spin.setValue(1.0)
        self.lora_strength_spin.setFixedWidth(88)
        self.lora_strength_spin.valueChanged.connect(self._refresh_cmd_preview)
        ls_row.addWidget(self.lora_strength_spin)
        ls_row.addStretch(1)
        dl.addLayout(ls_row)
        dl.addStretch(1)

        self.prec_stack = QStackedWidget()
        self.prec_stack.addWidget(prec_card)  # 0: LLM GGUF precision
        self.prec_stack.addWidget(diff_card)  # 1: Diffusion Safetensors precision
        cols.addWidget(self.prec_stack, 0, 0)

        # --- Right column: Live Plan + Output + Collapsed Advanced ---
        right_col = box(gap=10)

        # Live plan card
        plan_card = frame("subcard")
        pln = box(plan_card, gap=6, pad=12)
        pln_hdr = box(row=True, gap=8)
        pln_hdr.addWidget(self._reg_text(label("", "sectionTitle"), "plan.card"))
        pln_hdr.addStretch(1)
        self.plan_ft_chip = label("", "metaChip")
        self.plan_ft_chip.setVisible(False)
        pln_hdr.addWidget(self.plan_ft_chip)
        pln.addLayout(pln_hdr)

        self.plan_empty_lbl = self._reg_text(label("", "hint", True), "plan.empty")
        pln.addWidget(self.plan_empty_lbl)

        self.plan_big_size = label("", "h")
        self.plan_big_size.setVisible(False)
        pln.addWidget(self.plan_big_size)

        self.plan_sub_lbl = label("", "hint", True)
        self.plan_sub_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.plan_sub_lbl.setVisible(False)
        pln.addWidget(self.plan_sub_lbl)

        self.plan_dist_lbl = label("", "mono", True)
        self.plan_dist_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.plan_dist_lbl.setVisible(False)
        pln.addWidget(self.plan_dist_lbl)

        self.plan_disk_lbl = label("", "hint", True)
        self.plan_disk_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.plan_disk_lbl.setVisible(False)
        pln.addWidget(self.plan_disk_lbl)

        self.plan_fb_btn = self._btn("", self._jump_to_fallbacks, "alert", "ghost", icon_size=14, icon_role="amber")
        self.plan_fb_btn.setVisible(False)
        pln.addWidget(self.plan_fb_btn, 0, Qt.AlignLeft)
        right_col.addWidget(plan_card)

        # Output card
        out_card = frame("subcard")
        ol = box(out_card, gap=7, pad=12)
        ol.addWidget(self._reg_text(label("", "sectionTitle"), "out.card"))

        ol.addWidget(self._reg_text(label("", "fieldLabel"), "out.path_label"))
        out_row = box(row=True, gap=6)
        self.output_edit = QLineEdit()
        self.output_edit.setObjectName("monoInput")
        self.output_edit.setMinimumWidth(100)
        self._reg_ph(self.output_edit, "out.path_ph")
        self.output_edit.textChanged.connect(self._on_output_text_changed)
        out_browse = self._btn(tr("out.browse", self.lang), self._pick_output_file, "file")
        self._reg_text(out_browse, "out.browse")
        out_row.addWidget(self.output_edit, 1)
        out_row.addWidget(out_browse)
        ol.addLayout(out_row)

        ol.addWidget(self._reg_text(label("", "fieldLabel"), "out.manifest_label"))
        self.manifest_label = label(tr("out.manifest_auto", self.lang), "hint", True)
        self.manifest_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.manifest_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ol.addWidget(self.manifest_label)

        ol.addWidget(self._reg_text(label("", "fieldLabel"), "out.conflict_label"))
        self.conflict_combo = QComboBox()
        self._attach_combo_arrow(self.conflict_combo)
        self.conflict_combo.addItem("", "error")
        self.conflict_combo.addItem("", "rename")
        self.conflict_combo.addItem("", "overwrite")
        cidx = self.conflict_combo.findData(self.settings.get("conflict", "error"))
        if cidx >= 0:
            self.conflict_combo.setCurrentIndex(cidx)
        self.conflict_combo.currentIndexChanged.connect(self._on_conflict_changed)
        ol.addWidget(self.conflict_combo)

        self.notice_banner = label("", "notice", True)
        self.notice_banner.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.notice_banner.setVisible(False)
        ol.addWidget(self.notice_banner)
        right_col.addWidget(out_card)

        # Collapsible Advanced card (collapsed by default)
        adv_card = frame("subcard")
        al = box(adv_card, gap=8, pad=12)
        self.adv_toggle_btn = self._btn(
            tr("adv.toggle", self.lang),
            self._toggle_advanced,
            "code",
            "ghost",
            icon_size=14,
        )
        self._reg_text(self.adv_toggle_btn, "adv.toggle")
        self.adv_toggle_btn.setCheckable(True)
        al.addWidget(self.adv_toggle_btn)

        self.adv_panel = QWidget()
        apl = box(self.adv_panel, gap=8, pad=0)

        th_sha_row = box(row=True, gap=10)
        th_col = box(gap=4)
        th_col.addWidget(self._reg_text(label("", "fieldLabel"), "adv.threads_label"))
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 32)
        self.threads_spin.setValue(int(self.settings["threads"]))
        self.threads_spin.setAlignment(Qt.AlignCenter)
        self.threads_spin.setFixedWidth(92)
        self._reg_tip(self.threads_spin, "adv.threads_tip")
        self.threads_spin.valueChanged.connect(self._refresh_cmd_preview)
        th_col.addWidget(self.threads_spin)
        th_sha_row.addLayout(th_col)

        sha_col = box(gap=4)
        sha_col.addWidget(self._reg_text(label("", "fieldLabel"), "adv.sha_label"))
        self.sha_edit = QLineEdit()
        self.sha_edit.setObjectName("monoInput")
        self._reg_ph(self.sha_edit, "adv.sha_ph")
        self.sha_edit.textChanged.connect(self._refresh_cmd_preview)
        sha_col.addWidget(self.sha_edit)
        th_sha_row.addLayout(sha_col, 1)
        apl.addLayout(th_sha_row)

        cli_hdr = box(row=True, gap=6)
        self.show_cli_cb = QCheckBox(tr("adv.show_cli", self.lang))
        self._reg_text(self.show_cli_cb, "adv.show_cli")
        self.show_cli_cb.toggled.connect(self._on_show_cli_toggled)
        cli_hdr.addWidget(self.show_cli_cb)
        cli_hdr.addStretch(1)
        self.copy_cmd_btn = self._btn(tr("common.copy", self.lang), self._copy_cmd, "copy", "ghost", icon_size=14)
        self.copy_cmd_btn.setVisible(False)
        cli_hdr.addWidget(self.copy_cmd_btn)
        apl.addLayout(cli_hdr)

        self.cmd_preview = QPlainTextEdit()
        self.cmd_preview.setReadOnly(True)
        self.cmd_preview.setFixedHeight(78)
        self.cmd_preview.setVisible(False)
        apl.addWidget(self.cmd_preview)

        self.adv_panel.setVisible(False)
        al.addWidget(self.adv_panel)
        right_col.addWidget(adv_card)
        right_col.addStretch(1)

        cols.addLayout(right_col, 0, 1)
        cols.setColumnStretch(0, 11)
        cols.setColumnStretch(1, 10)
        lay.addLayout(cols)
        lay.addStretch(1)

        scroll.setWidget(page)
        return scroll

    # ------------------------------------------------------------ Tensors Tab
    def _build_tensors_tab(self) -> QWidget:
        page = QWidget()
        lay = box(page, gap=8, pad=14)

        flt = box(row=True, gap=8)
        self.tens_search = QLineEdit()
        self.tens_search.setObjectName("monoInput")
        self._reg_ph(self.tens_search, "tens.search_ph")
        self.tens_search.textChanged.connect(self._refresh_tensors_table)
        flt.addWidget(self.tens_search, 2)

        self.tens_group_combo = QComboBox()
        self._attach_combo_arrow(self.tens_group_combo)
        self.tens_group_combo.currentIndexChanged.connect(self._refresh_tensors_table)
        flt.addWidget(self.tens_group_combo, 1)

        self.tens_dtype_combo = QComboBox()
        self._attach_combo_arrow(self.tens_dtype_combo)
        self.tens_dtype_combo.currentIndexChanged.connect(self._refresh_tensors_table)
        flt.addWidget(self.tens_dtype_combo, 1)

        self.tens_fb_cb = QCheckBox(tr("tens.fb_only", self.lang))
        self._reg_text(self.tens_fb_cb, "tens.fb_only")
        self.tens_fb_cb.toggled.connect(self._refresh_tensors_table)
        flt.addWidget(self.tens_fb_cb)

        self.tens_summary_lbl = label("", "hint")
        flt.addWidget(self.tens_summary_lbl)
        lay.addLayout(flt)

        self.tens_table = QTableWidget(0, 6)
        self.tens_table.setObjectName("consoleTable")
        self.tens_table.setShowGrid(False)
        self.tens_table.setAlternatingRowColors(False)
        self.tens_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tens_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tens_table.verticalHeader().setVisible(False)
        hdr = self.tens_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        lay.addWidget(self.tens_table, 1)
        return page

    # ------------------------------------------------------------ Verify Tab
    def _build_verify_tab(self) -> QWidget:
        page = QWidget()
        lay = box(page, gap=12, pad=16)

        card = frame("subcard")
        cl = box(card, gap=9, pad=14)

        vhdr = box(row=True, gap=8)
        vhdr.addWidget(self._reg_text(label("", "sectionTitle"), "ver.card"))
        vhdr.addStretch(1)
        self.verify_prof_chip = label("", "metaChip")
        vhdr.addWidget(self.verify_prof_chip)
        cl.addLayout(vhdr)

        cl.addWidget(self._reg_text(label("", "fieldLabel"), "ver.file_label"))
        frow = box(row=True, gap=8)
        self.verify_file_edit = QLineEdit()
        self.verify_file_edit.setObjectName("monoInput")
        self._reg_ph(self.verify_file_edit, "ver.file_ph")
        self.verify_file_edit.textChanged.connect(self._on_verify_file_changed)
        fpick = self._btn(tr("out.browse", self.lang), self._pick_verify_file, "file")
        self._reg_text(fpick, "out.browse")
        frow.addWidget(self.verify_file_edit, 1)
        frow.addWidget(fpick)
        cl.addLayout(frow)

        self.verify_manifest_hint = label("", "hint", True)
        self.verify_manifest_hint.setVisible(False)
        cl.addWidget(self.verify_manifest_hint)

        mrow = box(row=True, gap=10)
        mrow.addWidget(self._reg_text(label("", "fieldLabel"), "ver.mode_label"))
        self.verify_mode_combo = QComboBox()
        self._attach_combo_arrow(self.verify_mode_combo)
        for m in ("auto", "structure", "manifest", "profile"):
            self.verify_mode_combo.addItem("", m)
        mrow.addWidget(self.verify_mode_combo, 1)
        cl.addLayout(mrow)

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
        self.verify_result_meta = label("", "hint", True)
        self.verify_result_meta.setVisible(False)
        rl.addWidget(self.verify_result_meta)
        self.verify_result_sha = label("", "mono", True)
        self.verify_result_sha.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.verify_result_sha.setVisible(False)
        rl.addWidget(self.verify_result_sha)
        self.verify_result_errs = label("", "notice", True)
        self.verify_result_errs.setVisible(False)
        rl.addWidget(self.verify_result_errs)
        lay.addWidget(res_card)

        lay.addStretch(1)
        return page

    # ------------------------------------------------------------ Log Tab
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
        self.log_view.setMaximumBlockCount(5000)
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

        # Conflict combo labels
        for i, key in enumerate(("out.conflict_error", "out.conflict_rename", "out.conflict_overwrite")):
            self.conflict_combo.setItemText(i, tr(key, lang))
        # Verify mode labels
        for i, key in enumerate(("ver.mode_auto", "ver.mode_structure", "ver.mode_manifest", "ver.mode_profile")):
            self.verify_mode_combo.setItemText(i, tr(key, lang))
        # Diffusion format & device labels
        for i, key in enumerate(("diff.fmt_int8", "diff.fmt_w4a4", "diff.fmt_fp16", "diff.fmt_bf16")):
            self.diff_fmt_combo.setItemText(i, tr(key, lang))
        self.diff_dev_combo.setItemText(0, tr("diff.dev_auto", lang))
        if self.lora_path is None:
            self.lora_status_lbl.setText(tr("diff.lora_none", lang))

        # Tensors table headers
        self.tens_table.setHorizontalHeaderLabels(
            [
                tr("tens.col_name", lang),
                tr("tens.col_group", lang),
                tr("tens.col_shape", lang),
                tr("tens.col_types", lang),
                tr("tens.col_size", lang),
                tr("tens.col_note", lang),
            ]
        )

        self._update_theme_button()
        self._update_status_pill()
        self._update_engine_chip()
        self._update_tab_titles()
        self._update_source_tray()
        self._render_model_card()
        self._render_layer_rules()
        self._update_imatrix_label()
        self._render_live_plan()
        self._refresh_tensors_filters()
        self._refresh_tensors_table()
        self._update_manifest_preview()
        self._on_verify_file_changed()
        self._render_verify_result()
        if hasattr(self, "hero_band"):
            self.hero_band.retranslate(lang)

        key, kw = self._last_foot_key
        msg = tr(key, lang, **kw)
        self.foot_status.setText(msg)
        if hasattr(self, "console_footer"):
            self.console_footer.set_ticker(msg)
        self._refresh_primary_button()
        self.copy_cmd_btn.setText(tr("common.copy", lang))
        self.copy_sha_btn.setText(tr("common.copy", lang))
        self._update_log_counter()

    def _update_tab_titles(self) -> None:
        keys = (
            ("tab.convert", "tab.convert_tip"),
            ("tab.tensors", "tab.tensors_tip"),
            ("tab.verify", "tab.verify_tip"),
            ("tab.log", "tab.log_tip"),
        )
        for idx, (tkey, tipkey) in enumerate(keys):
            title = tr(tkey, self.lang)
            if idx == 1:
                cnt = (
                    len(self.diff_plan.entries)
                    if self.source_mode == "diffusion" and self.diff_plan is not None
                    else (len(self.current_plan.entries) if self.current_plan is not None else 0)
                )
                if cnt:
                    title = f"{title}  {cnt}"
            elif idx == 3 and self._log_lines:
                title = f"{title}  {self._log_lines}"
            self.tab_buttons[idx].setText(title)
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
            "bridging": (tr("status.bridging", self.lang), "loading"),
            "done": (tr("status.done", self.lang), "running"),
            "error": (tr("status.error", self.lang), "error"),
        }
        text, prop = pill_map.get(self.state, (tr("status.idle", self.lang), "stopped"))
        self.status_pill.setText(text)
        set_prop(self.status_pill, "state", prop)
        if hasattr(self, "model_pill"):
            set_prop(self.model_pill, "state", prop)

    def _update_engine_chip(self) -> None:
        lib = Path(self.settings["lib_path"]) if self.settings.get("lib_path") else None
        ok = lib is not None and lib.exists()
        t = palette(self.theme_name)
        if ok:
            self.engine_chip.setText(f" {tr('engine.ready', self.lang)}")
            self.engine_chip.setIcon(icon("check", t["secondary"], 13))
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
            self.tray_arch_chip.setVisible(False)
            self.tray_sub.setText(tr("tray.empty_sub", self.lang))
            self.tray_sub.setToolTip("")
            if hasattr(self, "model_pill"):
                self.model_pill.setText("no model" if self.lang == "en" else "нет модели")
            return
        set_prop(self.tray, "loaded", True)
        self.tray_title.setText(self.source_path.name)
        if hasattr(self, "model_pill"):
            nm = self.source_path.name
            self.model_pill.setText(nm if len(nm) <= 28 else nm[:25] + "…")
            self.model_pill.setToolTip(str(self.source_path))
        if self.source_mode == "diffusion" and self.diff_info is not None:
            self.tray_kind_chip.setText(tr("tray.file_kind_diff", self.lang))
            self.tray_kind_chip.setVisible(True)
            self.tray_arch_chip.setText(self.diff_info.arch_label)
            self.tray_arch_chip.setVisible(True)
        else:
            if self.source_path.is_dir():
                kind = tr("tray.folder_kind", self.lang)
            elif self.source_path.suffix.lower() == ".safetensors":
                kind = tr("tray.file_kind_st", self.lang)
            else:
                kind = tr("tray.file_kind_gguf", self.lang)
            self.tray_kind_chip.setText(kind)
            self.tray_kind_chip.setVisible(True)
            if self.model_info is not None:
                arch_txt = self.model_info.architecture + (" · MoE" if self.model_info.is_moe else "")
                self.tray_arch_chip.setText(arch_txt)
                self.tray_arch_chip.setVisible(True)
            else:
                self.tray_arch_chip.setVisible(False)
        self.tray_sub.setText(str(self.source_path))
        self.tray_sub.setToolTip(str(self.source_path))

    def _update_open_button_state(self) -> None:
        has_src = self.source_path is not None and self.source_path.exists()
        out_txt = self.output_edit.text().strip()
        has_out = bool(out_txt and Path(out_txt).parent.exists())
        self.btn_open_src.setEnabled(has_src or has_out)

    # ------------------------------------------------------------ Precision / Profiles
    def _populate_dtype_combo(self, combo: QComboBox, is_vector: bool) -> None:
        cur = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        if is_vector:
            items = list(VECTOR_TYPES)
        else:
            items = list(STANDARD_MATRIX_TYPES)
            if self.imatrix_data is not None:
                items.extend(IMATRIX_MATRIX_TYPES)
        combo.addItems(items)
        if cur and cur in items:
            combo.setCurrentText(cur)
        combo.blockSignals(False)

    def _refresh_all_dtype_combos(self) -> None:
        for gkey, (_row, combo) in self._group_rows.items():
            self._populate_dtype_combo(combo, is_vector=(gkey == "norms"))
        self._populate_dtype_combo(self.rule_dtype_combo, is_vector=False)
        self._sync_profile_to_ui()

    @staticmethod
    def _norm_path_str(p: str) -> str:
        return str(Path(p).resolve()) if p else ""

    def _populate_profiles(self, select_path: str | None = None) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        found = discover_profiles([HERE / "profiles", HERE])
        seen: set[str] = set()
        for p, data in found:
            rp = str(p.resolve())
            self.profile_combo.addItem(f"{data['name']} ({p.name})", rp)
            seen.add(rp)
        cur = self._norm_path_str(select_path or self.settings.get("profile_path", ""))
        if cur and Path(cur).exists() and cur not in seen:
            try:
                data = load_profile(Path(cur))
                self.profile_combo.addItem(f"{data['name']} ({Path(cur).name})", cur)
            except Exception:
                pass
        idx = self.profile_combo.findData(cur)
        if idx < 0:
            # Prefer gyro-s-v1 as sensible default over alphabetical f16
            for i in range(self.profile_combo.count()):
                if "gyro-s-v1" in self.profile_combo.itemText(i):
                    idx = i
                    break
        if idx < 0 and self.profile_combo.count() > 0:
            idx = 0
        if idx >= 0:
            self.profile_combo.setCurrentIndex(idx)
        self.profile_combo.blockSignals(False)

    def _on_preset_selected(self) -> None:
        self._load_selected_preset()

    def _load_selected_preset(self) -> None:
        val = self.profile_combo.currentData()
        if not val:
            return
        p = Path(str(val))
        if not p.is_file():
            return
        try:
            raw = load_profile(p)
        except Exception as exc:
            self._append_log(f"ERR: Failed to load profile {p.name}: {exc}")
            return
        self._preset_profile_path = p
        self._raw_loaded_profile = raw
        self.active_profile = profile_to_v2(raw)
        self._profile_dirty = False
        self.settings["profile_path"] = str(p)
        try:
            save_settings(self.settings)
        except Exception:
            pass
        self._sync_profile_to_ui()
        self._suggest_output_path()
        self._recompute_live_plan()
        self._refresh_cmd_preview()

    def _sync_profile_to_ui(self) -> None:
        self._updating_profile_ui = True
        groups = self.active_profile.get("groups", {})
        defaults = self.active_profile.get("defaults", {})
        for gkey, (_row_w, combo) in self._group_rows.items():
            val = groups.get(
                gkey,
                defaults.get("vector", "F32") if gkey == "norms" else defaults.get("matrix", "Q5_K"),
            )
            idx = combo.findText(val)
            if idx < 0:
                combo.addItem(val)
                idx = combo.findText(val)
            combo.setCurrentIndex(idx)
        self._updating_profile_ui = False

        self.prof_dirty_tag.setText(tr("prec.custom_tag", self.lang))
        self.prof_dirty_tag.setVisible(self._profile_dirty)
        pname = self._effective_profile().get("name", "custom")
        self.verify_prof_chip.setText(str(pname))
        self._render_layer_rules()
        self._sync_group_visibility()

    def _sync_group_visibility(self) -> None:
        show_all = self.show_all_groups_cb.isChecked()
        present = set(self.model_info.groups_present) if (self.model_info and self.model_info.groups_present) else None
        for gkey, (row_w, _combo) in self._group_rows.items():
            if show_all or present is None:
                # Without a loaded model, hide MoE rows unless toggled so UI stays clean
                if not show_all and present is None and gkey in ("moe_experts", "moe_shared", "moe_router", "other"):
                    row_w.setVisible(False)
                else:
                    row_w.setVisible(True)
            else:
                row_w.setVisible(gkey in present)

    def _on_group_dtype_changed(self, gkey: str) -> None:
        if self._updating_profile_ui:
            return
        _row_w, combo = self._group_rows[gkey]
        dt = combo.currentText()
        self.active_profile.setdefault("groups", {})[gkey] = dt
        if gkey == "attention":
            self.active_profile.setdefault("defaults", {})["matrix"] = dt
        elif gkey == "norms":
            self.active_profile.setdefault("defaults", {})["vector"] = dt
        self._mark_profile_dirty()

    def _mark_profile_dirty(self) -> None:
        self._profile_dirty = True
        self.active_profile["file_type"] = "auto"
        self.prof_dirty_tag.setText(tr("prec.custom_tag", self.lang))
        self.prof_dirty_tag.setVisible(True)
        self._suggest_output_path()
        self._recompute_live_plan()
        self._refresh_cmd_preview()

    def _effective_profile(self) -> dict[str, Any]:
        """Return untouched v1/v2 preset dict when unmodified (preserves SHA-256 bit-for-bit!), else edited v2."""
        if not self._profile_dirty and self._raw_loaded_profile:
            return self._raw_loaded_profile
        prof = copy.deepcopy(self.active_profile)
        if self._profile_dirty and not str(prof.get("name", "")).endswith("-custom"):
            prof["name"] = f"{prof.get('name', 'profile')}-custom"
        return prof

    def _reset_profile(self) -> None:
        self._load_selected_preset()

    def _toggle_rules_panel(self) -> None:
        self.rules_panel.setVisible(self.rules_toggle_btn.isChecked())

    def _add_layer_rule(self) -> None:
        role = self.rule_role_combo.currentText().strip()
        layers = self.rule_layers_edit.text().strip()
        dtype = self.rule_dtype_combo.currentText().strip()
        if not role:
            return
        if layers:
            ok, err = validate_layer_spec(layers)
            if not ok:
                QMessageBox.warning(self, tr("app.title", self.lang), err)
                return
        rule: dict[str, Any] = {"match": role, "type": dtype}
        if layers:
            rule["layers"] = layers
        self.active_profile.setdefault("rules", []).append(rule)
        self.rule_layers_edit.clear()
        self._render_layer_rules()
        self._mark_profile_dirty()

    def _remove_layer_rule(self, idx: int) -> None:
        rules = self.active_profile.get("rules", [])
        if 0 <= idx < len(rules):
            rules.pop(idx)
            self._render_layer_rules()
            self._mark_profile_dirty()

    def _render_layer_rules(self) -> None:
        while self.rules_list_lay.count():
            item = self.rules_list_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        rules = self.active_profile.get("rules", [])
        self.rules_toggle_btn.setText(tr("prec.layer_rules_toggle", self.lang, count=len(rules)))
        if not rules:
            self.rules_list_lay.addWidget(label(tr("prec.rule_empty", self.lang), "hint", True))
            return

        t = palette(self.theme_name)
        for idx, r in enumerate(rules):
            rw = QWidget()
            rl = box(rw, row=True, gap=6, pad=0)
            match_txt = r.get("match") or r.get("group") or "*"
            layers_txt = r.get("layers") or "*"
            dtype_txt = r.get("type", "?")
            rl.addWidget(label(f"{match_txt}  [{layers_txt}]", "mono"), 1)
            rl.addWidget(label(f"-> {dtype_txt}", "metaChip"))
            del_b = QPushButton()
            del_b.setObjectName("dangerIconBtn")
            del_b.setIcon(icon("trash", t["icon_muted"], 14))
            del_b.setFixedSize(26, 26)
            del_b.setCursor(Qt.PointingHandCursor)
            del_b.clicked.connect(lambda _=False, i=idx: self._remove_layer_rule(i))
            rl.addWidget(del_b)
            self.rules_list_lay.addWidget(rw)

    def _save_profile_as(self) -> None:
        prof = copy.deepcopy(self.active_profile)
        default_dir = HERE / "profiles"
        default_dir.mkdir(parents=True, exist_ok=True)
        suggested = default_dir / f"{prof.get('name', 'custom')}.json"
        path, _ = QFileDialog.getSaveFileName(
            self, tr("prec.save_as", self.lang), str(suggested), "Profile JSON (*.json)"
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".json":
            p = p.with_suffix(".json")
        prof["name"] = p.stem
        try:
            save_profile(p, prof)
            self._populate_profiles(select_path=str(p))
            self._load_selected_preset()
        except Exception as exc:
            QMessageBox.warning(self, tr("app.title", self.lang), str(exc))

    def _pick_profile_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("prec.import", self.lang), str(HERE), "Profile JSON (*.json);;All files (*.*)"
        )
        if path:
            self._import_profile_path(Path(path))

    def _import_profile_path(self, p: Path) -> None:
        try:
            load_profile(p)
        except Exception as exc:
            QMessageBox.warning(self, tr("app.title", self.lang), str(exc))
            return
        self._populate_profiles(select_path=str(p))
        self._load_selected_preset()

    # ------------------------------------------------------------ imatrix
    def _pick_imatrix_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("prec.imatrix_label", self.lang),
            str(self.source_path.parent if self.source_path else REPO_ROOT),
            "Importance matrix (*.imatrix *.dat *.gguf);;All files (*.*)",
        )
        if path:
            self._load_imatrix_file(Path(path))

    def _load_imatrix_file(self, path: Path) -> None:
        try:
            im = load_imatrix(path)
        except Exception as exc:
            QMessageBox.warning(self, tr("app.title", self.lang), str(exc))
            return
        self.imatrix_path = path.resolve()
        self.imatrix_data = im
        self.imatrix_clear_btn.setVisible(True)
        self._update_imatrix_label()
        self._refresh_all_dtype_combos()
        self._recompute_live_plan()
        self._refresh_cmd_preview()

    def _clear_imatrix(self) -> None:
        self.imatrix_path = None
        self.imatrix_data = None
        self.imatrix_clear_btn.setVisible(False)
        self._update_imatrix_label()
        self._refresh_all_dtype_combos()
        self._recompute_live_plan()
        self._refresh_cmd_preview()

    def _update_imatrix_label(self) -> None:
        if self.imatrix_data and self.imatrix_path:
            self.imatrix_status_lbl.setText(
                tr("prec.imatrix_loaded", self.lang, name=self.imatrix_path.name, count=self.imatrix_data.tensor_count)
            )
        else:
            self.imatrix_status_lbl.setText(tr("prec.imatrix_none", self.lang))

    # ------------------------------------------------------------ Diffusion options
    def _on_diff_option_changed(self) -> None:
        if self.source_mode != "diffusion":
            return
        self._suggest_output_path()
        self._recompute_live_plan()
        self._refresh_cmd_preview()

    def _pick_lora_file(self) -> None:
        start = str(self.source_path.parent) if self.source_path else str(REPO_ROOT / "models")
        path, _ = QFileDialog.getOpenFileName(
            self, tr("diff.lora_label", self.lang), start, "LoRA safetensors (*.safetensors);;All files (*.*)"
        )
        if path:
            self.lora_path = Path(path).resolve()
            self.lora_status_lbl.setText(self.lora_path.name)
            self.lora_clear_btn.setVisible(True)
            self._refresh_cmd_preview()

    def _clear_lora(self) -> None:
        self.lora_path = None
        self.lora_status_lbl.setText(tr("diff.lora_none", self.lang))
        self.lora_clear_btn.setVisible(False)
        self._refresh_cmd_preview()

    # ------------------------------------------------------------ Source Inspection & Live Plan
    def _set_source(self, path: Path) -> None:
        rp = path.resolve()
        is_standalone_st = rp.is_file() and rp.suffix.lower() == ".safetensors" and not (rp.parent / "config.json").is_file()
        if is_standalone_st:
            try:
                d_info, d_hdr, _d_meta = inspect_diffusion_safetensors(rp)
            except Exception as exc:
                QMessageBox.warning(
                    self, tr("app.title", self.lang), localize_engine_error(str(exc), self.lang)
                )
                return
            self.source_path = rp
            self.source_mode = "diffusion"
            self.diff_info = d_info
            self._diff_header = d_hdr
            self.model_info = None
            self._model_meta = None
            self._model_tensors = None
            self.current_plan = None
            self.prec_stack.setCurrentIndex(1)
            self.diff_keep_clip_cb.setVisible(d_info.has_clip_vae)
            self.diff_all_2d_cb.setVisible(d_info.architecture in ("sdxl", "sd15"))
        else:
            try:
                info, meta, ts = inspect_source(rp)
            except Exception as exc:
                QMessageBox.warning(
                    self, tr("app.title", self.lang), localize_engine_error(str(exc), self.lang)
                )
                return
            self.source_path = rp
            self.source_mode = "llm"
            self.model_info = info
            self._model_meta = meta
            self._model_tensors = ts
            self.diff_info = None
            self._diff_header = None
            self.diff_plan = None
            self.prec_stack.setCurrentIndex(0)

        self._update_source_tray()
        self._render_model_card()
        self._sync_group_visibility()
        self._suggest_output_path()
        self._recompute_live_plan()
        self._refresh_cmd_preview()
        self._update_open_button_state()

    def _render_model_card(self) -> None:
        if self.source_mode == "diffusion" and self.diff_info is not None:
            di = self.diff_info
            self.model_empty_lbl.setVisible(False)
            self.model_grid_wrap.setVisible(True)
            self.bridge_btn.setVisible(False)
            self.model_summary_chip.setText(
                f"{di.tensor_count} tensors · {format_bytes(di.source_bytes)}"
            )
            self.model_summary_chip.setVisible(True)
            self._model_val_labels["arch"].setText(di.arch_label)
            self._model_val_labels["layers"].setText(
                f"{di.quantized_layers_existing} ConvRot" if di.is_quantized else "safetensors"
            )
            self._model_val_labels["dims"].setText("ComfyUI native")
            self._model_val_labels["heads"].setText("CLIP+VAE" if di.has_clip_vae else "UNet / DiT")
            self._model_val_labels["vocab"].setText("scaled FP8" if di.is_scaled_fp8 else "float")
            dt_str = ", ".join(f"{k}:{v}" for k, v in di.source_dtypes.items())
            self._model_val_labels["source"].setText(f"{format_bytes(di.source_bytes)} ({dt_str})")
            self._model_val_labels["experts"].setText("diffusion")

            warns: list[str] = []
            if di.is_quantized:
                warns.append(tr("model.warn_quantized", self.lang))
            elif di.is_scaled_fp8:
                warns.append(tr("diff.scaled_fp8_note", self.lang))
            if self._torch_py is None:
                warns.append(tr("diff.torch_missing", self.lang))
            if warns:
                self.model_warn_lbl.setText(" · ".join(warns))
                self.model_warn_lbl.setVisible(True)
            else:
                self.model_warn_lbl.setVisible(False)
            return

        info = self.model_info
        if info is None:
            self.model_empty_lbl.setVisible(True)
            self.model_grid_wrap.setVisible(False)
            self.model_summary_chip.setVisible(False)
            self.model_warn_lbl.setVisible(False)
            self.bridge_btn.setVisible(False)
            return

        self.model_empty_lbl.setVisible(False)
        self.model_grid_wrap.setVisible(True)
        self.model_summary_chip.setText(
            f"{info.tensor_count} tensors · {format_bytes(info.source_bytes)}"
        )
        self.model_summary_chip.setVisible(True)

        self._model_val_labels["arch"].setText(info.architecture)
        self._model_val_labels["layers"].setText(str(info.block_count or "-"))
        embd_s = str(info.embedding_length) if info.embedding_length else "-"
        ffn_s = str(info.feed_forward_length) if info.feed_forward_length else "-"
        self._model_val_labels["dims"].setText(f"{embd_s} / {ffn_s}")
        h_s = str(info.head_count) if info.head_count else "-"
        kv_s = str(info.head_count_kv) if info.head_count_kv else "-"
        self._model_val_labels["heads"].setText(f"{h_s} / {kv_s}")
        v_s = f"{info.vocab_size:,}" if info.vocab_size else "-"
        tok_s = info.tokenizer_model or ("-" if not info.tokenizer_pre else info.tokenizer_pre)
        self._model_val_labels["vocab"].setText(f"{v_s} ({tok_s})")
        dt_str = ", ".join(f"{k}:{v}" for k, v in info.source_dtypes.items())
        self._model_val_labels["source"].setText(f"{format_bytes(info.source_bytes)} ({dt_str})")
        if info.is_moe:
            ec = str(info.expert_count) if info.expert_count else "?"
            eu = str(info.expert_used_count) if info.expert_used_count else "?"
            self._model_val_labels["experts"].setText(f"{ec} (top-{eu})")
        else:
            self._model_val_labels["experts"].setText("dense")

        # Warnings & bridge button
        warns: list[str] = []
        if info.needs_bridge:
            if self.bridge_info.available:
                warns.append(info.bridge_reason)
                self.bridge_btn.setVisible(True)
            else:
                warns.append(tr("model.bridge_missing", self.lang))
                self.bridge_btn.setVisible(False)
        else:
            self.bridge_btn.setVisible(False)

        for w in info.warnings:
            if w == "source_already_quantized":
                warns.append(tr("model.warn_quantized", self.lang))
            elif w == "moe_model":
                warns.append(tr("model.warn_moe", self.lang))
            elif w == "non_standard_rope_scaling":
                warns.append(tr("model.warn_rope", self.lang))
            elif w == "missing_tokenizer":
                warns.append(tr("model.warn_missing_tok", self.lang))
            elif w == "unverified_bpe_pretokenizer":
                warns.append(tr("model.warn_unverified_bpe", self.lang))

        if warns:
            self.model_warn_lbl.setText(" · ".join(warns))
            self.model_warn_lbl.setVisible(True)
        else:
            self.model_warn_lbl.setVisible(False)

    def _suggest_output_path(self) -> None:
        if self.source_path is None:
            return
        cur_out = self.output_edit.text().strip()
        if not cur_out or cur_out == self._last_auto_output:
            stem = self.source_path.name if self.source_path.is_dir() else self.source_path.stem
            if self.source_mode == "diffusion":
                fmt = str(self.diff_fmt_combo.currentData() or "int8_convrot")
                suf = {"int8_convrot": "INT8-ConvRot", "w4a4_convrot": "W4A4-ConvRot", "fp16": "FP16", "bf16": "BF16"}.get(fmt, fmt)
                suggested = str(self.source_path.with_name(f"{stem}-{suf}.safetensors"))
            else:
                pname = str(self._effective_profile().get("name", "custom"))
                slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", pname).strip("-") or "custom"
                suggested = str(self.source_path.with_name(f"{stem}-{slug}.gguf"))
            self._last_auto_output = suggested
            self.output_edit.setText(suggested)

    def _recompute_live_plan(self) -> None:
        self.current_plan = None
        self.diff_plan = None
        if self.source_mode == "diffusion":
            if self.diff_info is None or self._diff_header is None or self.diff_info.is_quantized:
                self._render_live_plan()
                self._refresh_tensors_filters()
                self._refresh_tensors_table()
                self._update_tab_titles()
                return
            fmt = str(self.diff_fmt_combo.currentData() or "int8_convrot")
            try:
                self.diff_plan = plan_diffusion_safetensors(
                    self.diff_info,
                    self._diff_header,
                    fmt,
                    quantize_clip_vae=not self.diff_keep_clip_cb.isChecked(),
                    quantize_all_2d=self.diff_all_2d_cb.isChecked(),
                )
                self._set_foot_key(
                    "foot.plan_ready",
                    size=format_bytes(self.diff_plan.total_bytes),
                    count=len(self.diff_plan.entries),
                )
            except Exception as exc:
                self.diff_plan = None
                self._set_foot_key("foot.failed", msg=localize_engine_error(str(exc), self.lang))
            self._render_live_plan()
            self._refresh_tensors_filters()
            self._refresh_tensors_table()
            self._update_tab_titles()
            return

        if (
            self.model_info is None
            or self._model_meta is None
            or self._model_tensors is None
            or self.model_info.needs_bridge
            or self.model_info.is_quantized
        ):
            self._render_live_plan()
            self._refresh_tensors_filters()
            self._refresh_tensors_table()
            self._update_tab_titles()
            return

        prof = self._effective_profile()
        try:
            self.current_plan = plan_conversion(
                self._model_meta,
                self._model_tensors,
                self.model_info,
                prof,
                allow_fallback=True,
                imatrix=self.imatrix_data,
            )
            self._set_foot_key(
                "foot.plan_ready",
                size=format_bytes(self.current_plan.total_bytes),
                count=len(self.current_plan.entries),
            )
        except Exception as exc:
            self.current_plan = None
            self._set_foot_key("foot.failed", msg=localize_engine_error(str(exc), self.lang))

        self._render_live_plan()
        self._refresh_tensors_filters()
        self._refresh_tensors_table()
        self._update_tab_titles()

    def _render_live_plan(self) -> None:
        if self.source_mode == "diffusion":
            dp = self.diff_plan
            if hasattr(self, "hero_band"):
                foot_tot = self.hero_band.set_diffusion_plan(dp)
                if hasattr(self, "console_footer"):
                    self.console_footer.set_totals(foot_tot)
            if dp is None:
                self.plan_empty_lbl.setVisible(True)
                self.plan_ft_chip.setVisible(False)
                self.plan_big_size.setVisible(False)
                self.plan_sub_lbl.setVisible(False)
                self.plan_dist_lbl.setVisible(False)
                self.plan_disk_lbl.setVisible(False)
                self.plan_fb_btn.setVisible(False)
                return
            self.plan_empty_lbl.setVisible(False)
            out_size = format_bytes(dp.total_bytes)
            src_size = format_bytes(dp.info.source_bytes)
            pct = int(round(dp.compression_ratio * 100))
            self.plan_ft_chip.setText(dp.fmt)
            self.plan_ft_chip.setVisible(True)
            self.plan_big_size.setText(tr("plan.size_main", self.lang, out_size=out_size))
            self.plan_big_size.setVisible(True)
            self.plan_sub_lbl.setText(
                f"{dp.total_bytes:,} B · {pct}% ({src_size}) · {dp.quantized_count} quantized"
            )
            self.plan_sub_lbl.setVisible(True)
            dist_str = " · ".join(f"{k}: {v}" for k, v in sorted(dp.counts.items(), key=lambda kv: -kv[1]))
            self.plan_dist_lbl.setText(tr("plan.tensors", self.lang, count=len(dp.entries), dist=dist_str))
            self.plan_dist_lbl.setVisible(True)
            out_txt = self.output_edit.text().strip()
            parent = Path(out_txt).parent if out_txt else (self.source_path.parent if self.source_path else None)
            if parent and parent.exists():
                free_gb = shutil.disk_usage(parent).free / 2**30
                need_gb = dp.total_bytes / 2**30
                self.plan_disk_lbl.setVisible(True)
                if free_gb >= need_gb + 0.05:
                    self.plan_disk_lbl.setText(tr("plan.disk_ok", self.lang, free=f"{free_gb:.2f}"))
                else:
                    self.plan_disk_lbl.setText(tr("plan.disk_low", self.lang, free=f"{free_gb:.2f}", need=f"{need_gb:.2f}"))
            else:
                self.plan_disk_lbl.setVisible(False)
            if dp.fallbacks:
                self.plan_fb_btn.setText(tr("plan.fallbacks", self.lang, count=len(dp.fallbacks)))
                self.plan_fb_btn.setVisible(True)
            else:
                self.plan_fb_btn.setVisible(False)
            return

        p = self.current_plan
        if hasattr(self, "hero_band"):
            prof_nm = str(self.active_profile.get("name") or self.profile_combo.currentText() or "-")
            foot_tot = self.hero_band.set_llm_plan(p, profile_name=prof_nm)
            if hasattr(self, "console_footer"):
                self.console_footer.set_totals(foot_tot)
        if p is None:
            self.plan_empty_lbl.setVisible(True)
            self.plan_ft_chip.setVisible(False)
            self.plan_big_size.setVisible(False)
            self.plan_sub_lbl.setVisible(False)
            self.plan_dist_lbl.setVisible(False)
            self.plan_disk_lbl.setVisible(False)
            self.plan_fb_btn.setVisible(False)
            return

        self.plan_empty_lbl.setVisible(False)
        out_size = format_bytes(p.total_bytes)
        src_size = format_bytes(p.model.source_bytes)
        pct = int(round(p.compression_ratio * 100))
        self.plan_ft_chip.setText(f"file_type {p.file_type}")
        self.plan_ft_chip.setVisible(True)

        self.plan_big_size.setText(tr("plan.size_main", self.lang, out_size=out_size))
        self.plan_big_size.setVisible(True)
        self.plan_sub_lbl.setText(
            tr(
                "plan.size_sub",
                self.lang,
                bytes=f"{p.total_bytes:,}",
                ratio=f"{pct}%",
                src_size=src_size,
                ft=p.file_type,
            )
        )
        self.plan_sub_lbl.setVisible(True)

        dist_str = " · ".join(f"{k}: {v}" for k, v in sorted(p.counts.items(), key=lambda kv: -kv[1]))
        self.plan_dist_lbl.setText(
            tr("plan.tensors", self.lang, count=len(p.entries), dist=dist_str)
        )
        self.plan_dist_lbl.setVisible(True)

        out_txt = self.output_edit.text().strip()
        parent = Path(out_txt).parent if out_txt else (self.source_path.parent if self.source_path else None)
        if parent and parent.exists():
            free_gb = shutil.disk_usage(parent).free / 2**30
            need_gb = p.total_bytes / 2**30
            self.plan_disk_lbl.setVisible(True)
            if free_gb >= need_gb + 0.05:
                self.plan_disk_lbl.setText(tr("plan.disk_ok", self.lang, free=f"{free_gb:.2f}"))
            else:
                self.plan_disk_lbl.setText(
                    tr("plan.disk_low", self.lang, free=f"{free_gb:.2f}", need=f"{need_gb:.2f}")
                )
        else:
            self.plan_disk_lbl.setVisible(False)

        if p.fallbacks:
            self.plan_fb_btn.setText(tr("plan.fallbacks", self.lang, count=len(p.fallbacks)))
            self.plan_fb_btn.setVisible(True)
        else:
            self.plan_fb_btn.setVisible(False)

        # Check imatrix warning inside plan
        for w in p.warnings:
            if w.startswith("imatrix_required:"):
                req_types = w.split(":", 1)[1]
                self.model_warn_lbl.setText(tr("model.warn_imatrix_req", self.lang, types=req_types))
                self.model_warn_lbl.setVisible(True)

    # ------------------------------------------------------------ Tensors Table
    def _refresh_tensors_filters(self) -> None:
        self.tens_group_combo.blockSignals(True)
        prev_g = self.tens_group_combo.currentData()
        self.tens_group_combo.clear()
        self.tens_group_combo.addItem(tr("tens.group_all", self.lang), "")
        if self.source_mode == "diffusion":
            for g in ("diffusion", "clip", "vae", "vision"):
                self.tens_group_combo.addItem(tr(f"diff.group_{g}", self.lang), g)
        else:
            for g in ROLE_GROUPS:
                self.tens_group_combo.addItem(tr(f"group.{g}", self.lang), g)
        if prev_g:
            idx = self.tens_group_combo.findData(prev_g)
            if idx >= 0:
                self.tens_group_combo.setCurrentIndex(idx)
        self.tens_group_combo.blockSignals(False)

        self.tens_dtype_combo.blockSignals(True)
        prev_d = self.tens_dtype_combo.currentData()
        self.tens_dtype_combo.clear()
        self.tens_dtype_combo.addItem(tr("tens.dtype_all", self.lang), "")
        active_counts = (
            self.diff_plan.counts if (self.source_mode == "diffusion" and self.diff_plan) else (self.current_plan.counts if self.current_plan else None)
        )
        if active_counts:
            for dt in sorted(active_counts.keys()):
                self.tens_dtype_combo.addItem(f"{dt} ({active_counts[dt]})", dt)
        if prev_d:
            idx = self.tens_dtype_combo.findData(prev_d)
            if idx >= 0:
                self.tens_dtype_combo.setCurrentIndex(idx)
        self.tens_dtype_combo.blockSignals(False)

    def _refresh_tensors_table(self) -> None:
        if self.source_mode == "diffusion":
            dp = self.diff_plan
            if dp is None:
                self.tens_table.setRowCount(0)
                self.tens_summary_lbl.setText("")
                return
            query = self.tens_search.text().strip().lower()
            flt_group = self.tens_group_combo.currentData() or ""
            flt_dtype = self.tens_dtype_combo.currentData() or ""
            fb_only = self.tens_fb_cb.isChecked()
            rows = []
            for e in dp.entries:
                if query and query not in e.name.lower():
                    continue
                if flt_group and e.component != flt_group:
                    continue
                if flt_dtype and e.out_dtype != flt_dtype:
                    continue
                if fb_only and not e.is_fallback:
                    continue
                rows.append(e)
            self.tens_table.setUpdatesEnabled(False)
            self.tens_table.setRowCount(len(rows))
            t = palette(self.theme_name)
            amber = QColor(t["amber"])
            for r_idx, e in enumerate(rows):
                shape_s = " x ".join(str(d) for d in e.shape)
                note = localize_fallback(e.fallback_reason, self.lang) if e.is_fallback else (
                    f"ConvRot g={e.group_size}" if e.group_size else e.action
                )
                vals = (
                    e.name,
                    tr(f"diff.group_{e.component}", self.lang),
                    shape_s,
                    f"{e.in_dtype} -> {e.out_dtype}",
                    format_bytes(e.out_bytes),
                    note,
                )
                for c_idx, txt in enumerate(vals):
                    item = QTableWidgetItem(txt)
                    if e.is_fallback and c_idx in (3, 5):
                        item.setForeground(amber)
                    self.tens_table.setItem(r_idx, c_idx, item)
            self.tens_table.setUpdatesEnabled(True)
            self.tens_summary_lbl.setText(tr("tens.summary", self.lang, shown=len(rows), total=len(dp.entries)))
            return

        p = self.current_plan
        if p is None:
            self.tens_table.setRowCount(0)
            self.tens_summary_lbl.setText("")
            return

        query = self.tens_search.text().strip().lower()
        flt_group = self.tens_group_combo.currentData() or ""
        flt_dtype = self.tens_dtype_combo.currentData() or ""
        fb_only = self.tens_fb_cb.isChecked()

        rows = []
        for e in p.entries:
            if query and query not in e.tensor.name.lower():
                continue
            if flt_group and e.tensor.group != flt_group:
                continue
            if flt_dtype and e.dst_dtype != flt_dtype:
                continue
            if fb_only and not e.is_fallback:
                continue
            rows.append(e)

        self.tens_table.setUpdatesEnabled(False)
        self.tens_table.setRowCount(len(rows))
        t = palette(self.theme_name)
        amber = QColor(t["amber"])
        for r_idx, e in enumerate(rows):
            shape_s = " x ".join(str(d) for d in e.tensor.dims)
            note = localize_fallback(e.fallback_reason, self.lang) if e.is_fallback else e.rule_source
            vals = (
                e.tensor.name,
                tr(f"group.{e.tensor.group}", self.lang),
                shape_s,
                f"{e.tensor.dtype} -> {e.dst_dtype}",
                format_bytes(e.dst_bytes),
                note,
            )
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if e.is_fallback and c_idx in (3, 5):
                    item.setForeground(amber)
                self.tens_table.setItem(r_idx, c_idx, item)
        self.tens_table.setUpdatesEnabled(True)
        self.tens_summary_lbl.setText(
            tr("tens.summary", self.lang, shown=len(rows), total=len(p.entries))
        )

    def _jump_to_fallbacks(self) -> None:
        self.tens_fb_cb.setChecked(True)
        self._switch_tab(1)

    # ------------------------------------------------------------ Output & Advanced
    def _on_output_text_changed(self) -> None:
        self._update_manifest_preview()
        self._refresh_cmd_preview()
        self._update_open_button_state()
        self._render_live_plan()

    def _update_manifest_preview(self) -> None:
        out_txt = self.output_edit.text().strip()
        if out_txt:
            p = Path(out_txt)
            self.manifest_label.setText(str(p.with_suffix(".json")))
        else:
            self.manifest_label.setText(tr("out.manifest_auto", self.lang))
        self._check_output_collision()

    def _check_output_collision(self) -> None:
        out_txt = self.output_edit.text().strip()
        conflict = str(self.conflict_combo.currentData() or "error")
        if out_txt and Path(out_txt).exists() and conflict == "error":
            self.notice_banner.setText(tr("out.exists_warn", self.lang, name=Path(out_txt).name))
            self.notice_banner.setVisible(True)
        else:
            self.notice_banner.setVisible(False)

    def _on_conflict_changed(self) -> None:
        self.settings["conflict"] = str(self.conflict_combo.currentData() or "error")
        try:
            save_settings(self.settings)
        except Exception:
            pass
        self._check_output_collision()
        self._refresh_cmd_preview()

    def _toggle_advanced(self) -> None:
        self.adv_panel.setVisible(self.adv_toggle_btn.isChecked())

    def _on_show_cli_toggled(self, checked: bool) -> None:
        self.cmd_preview.setVisible(checked)
        self.copy_cmd_btn.setVisible(checked)

    # ------------------------------------------------------------ Actions / Pickers
    def _switch_tab(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        for i, b in enumerate(self.tab_buttons):
            b.setChecked(i == idx)
        self._refresh_tab_icons()
        self._refresh_primary_button()

    def _open_settings(self) -> None:
        SettingsDialog(self).exec()

    def _pick_source_folder(self) -> None:
        start = str(self.source_path.parent) if self.source_path else str(REPO_ROOT / "models")
        folder = QFileDialog.getExistingDirectory(self, tr("tray.btn_folder", self.lang), start)
        if folder:
            self._set_source(Path(folder))

    def _pick_source_file(self) -> None:
        start = str(self.source_path.parent) if self.source_path else str(REPO_ROOT / "models")
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("tray.btn_file", self.lang),
            start,
            "Model files (*.gguf *.safetensors);;All files (*.*)",
        )
        if path:
            self._set_source(Path(path))

    def _pick_output_file(self) -> None:
        start = self.output_edit.text().strip() or (
            str(self.source_path.parent) if self.source_path else str(REPO_ROOT / "models")
        )
        if self.source_mode == "diffusion":
            path, _ = QFileDialog.getSaveFileName(
                self, tr("out.path_label", self.lang), start, "Safetensors (*.safetensors)"
            )
            if path:
                if not path.lower().endswith(".safetensors"):
                    path += ".safetensors"
                self.output_edit.setText(path)
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, tr("out.path_label", self.lang), start, "GGUF model (*.gguf)"
            )
            if path:
                if not path.lower().endswith(".gguf"):
                    path += ".gguf"
                self.output_edit.setText(path)

    def _pick_verify_file(self) -> None:
        start = self.verify_file_edit.text().strip() or str(REPO_ROOT / "models")
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("ver.file_label", self.lang),
            start,
            "Model files (*.gguf *.safetensors);;All files (*.*)",
        )
        if path:
            self._set_verify_file(Path(path))

    def _set_verify_file(self, p: Path) -> None:
        self.verify_file_edit.setText(str(p))

    def _on_verify_file_changed(self) -> None:
        txt = self.verify_file_edit.text().strip()
        if not txt:
            self.verify_manifest_hint.setVisible(False)
            return
        m = Path(txt).with_suffix(".json")
        if m.is_file():
            self.verify_manifest_hint.setText(tr("ver.manifest_found", self.lang, name=m.name))
        else:
            self.verify_manifest_hint.setText(tr("ver.manifest_none", self.lang))
        self.verify_manifest_hint.setVisible(True)

    def _fill_ref_sha(self) -> None:
        if self._ref_sha256:
            self.verify_sha_edit.setText(self._ref_sha256)

    def _open_active_folder(self) -> None:
        target = None
        if self.last_output_path and self.last_output_path.parent.exists():
            target = self.last_output_path.parent
        elif self.source_path and self.source_path.exists():
            target = self.source_path if self.source_path.is_dir() else self.source_path.parent
        elif self.output_edit.text().strip():
            p = Path(self.output_edit.text().strip()).parent
            if p.exists():
                target = p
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
        sha = (self._verify_result or {}).get("sha256", "")
        if sha:
            QGuiApplication.clipboard().setText(sha)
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

    # ------------------------------------------------------------ CLI & Process Runner (JSONL)
    def _cli_program_and_prefix(self) -> tuple[str, list[str]]:
        if self.source_mode == "diffusion" and self._torch_py is not None:
            return str(self._torch_py), ["-m", "gguf_forge.cli"]
        for name in ("strata-forge.exe", "gguf-forge.exe", "dense-gguf.exe"):
            cand = HERE / name
            if getattr(sys, "frozen", False) and cand.exists():
                return str(cand), []
        return sys.executable, ["-m", "gguf_forge.cli"]

    def _materialize_profile_path(self, for_preview: bool = False) -> str:
        if not self._profile_dirty and self._preset_profile_path and self._preset_profile_path.exists():
            return str(self._preset_profile_path)
        if for_preview:
            return "<custom-profile.json>"
        # Write temporary JSON file for edited profile
        if self._temp_profile_file and self._temp_profile_file.exists():
            try:
                self._temp_profile_file.unlink()
            except Exception:
                pass
        fd, tmp_name = tempfile.mkstemp(prefix="strata-forge-prof-", suffix=".json")
        os.close(fd)
        tp = Path(tmp_name)
        save_profile(tp, self._effective_profile())
        self._temp_profile_file = tp
        return str(tp)

    def _build_convert_args(self, for_preview: bool = False) -> list[str]:
        args: list[str] = []
        if not for_preview:
            args.append("--json-events")
        src = str(self.source_path) if self.source_path else "<source>"
        args.append(src)
        out = self.output_edit.text().strip()
        if out:
            args.append(out)
        if self.source_mode == "diffusion":
            fmt = str(self.diff_fmt_combo.currentData() or "int8_convrot")
            args.extend(["--safetensors-format", fmt])
            dev = str(self.diff_dev_combo.currentData() or "auto")
            if dev != "auto":
                args.extend(["--device", dev])
            if self.diff_info and self.diff_info.has_clip_vae and not self.diff_keep_clip_cb.isChecked():
                args.append("--quantize-clip-vae")
            if self.diff_all_2d_cb.isChecked():
                args.append("--quantize-all-2d")
            if self.lora_path is not None:
                args.extend(["--bake-lora", str(self.lora_path), "--lora-strength", f"{self.lora_strength_spin.value():.2f}"])
            conflict = str(self.conflict_combo.currentData() or "error")
            if conflict != "error":
                args.extend(["--conflict", conflict])
            return args

        args.extend(["--threads", str(self.threads_spin.value())])
        prof = self._materialize_profile_path(for_preview=for_preview)
        if prof:
            args.extend(["--profile", prof])
        lib = self.settings.get("lib_path", "")
        if lib:
            args.extend(["--lib", lib])
        if self.imatrix_path:
            args.extend(["--imatrix", str(self.imatrix_path)])
        conflict = str(self.conflict_combo.currentData() or "error")
        if conflict != "error":
            args.extend(["--conflict", conflict])
        sha = self.sha_edit.text().strip()
        if sha:
            args.extend(["--expect-sha256", sha])
        return args

    def _refresh_cmd_preview(self) -> None:
        prog, prefix = self._cli_program_and_prefix()
        parts = [prog, *prefix, *self._build_convert_args(for_preview=True)]
        quoted = [f'"{p}"' if (" " in p or "<" in p) else p for p in parts]
        self.cmd_preview.setPlainText(" ".join(quoted))

    def _append_log(self, text: str) -> None:
        for line in text.splitlines():
            self.log_view.appendPlainText(line)
            self._log_lines += 1
        self._update_log_counter()
        self._update_tab_titles()

    def _set_busy(self, state: str, foot_key: str, indeterminate: bool = True, **foot_kw) -> None:
        self.state = state
        self._update_status_pill()
        self._set_foot_key(foot_key, **foot_kw)
        self._refresh_primary_button()
        busy = state in ("converting", "planning", "verifying", "bridging")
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
        if self.stack.currentIndex() == 2:
            self._run_verify()
        else:
            self._run_convert()

    def _start_process(self, mode: str, args: list[str]) -> None:
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            return
        self.active_mode = mode
        self._stdout_buf = ""
        self._stderr_buf = ""
        self._last_error_msg = ""

        prog, prefix = self._cli_program_and_prefix()
        full_args = [*prefix, *args]
        self._append_log(f"> {prog} {' '.join(full_args)}")

        self.proc = QProcess(self)
        env = self.proc.processEnvironment().systemEnvironment()
        prev_pp = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", str(HERE) + (os.pathsep + prev_pp if prev_pp else ""))
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(REPO_ROOT))
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(self._on_stderr)
        self.proc.finished.connect(self._on_finished)
        self.proc.start(prog, full_args)

    def _run_convert(self) -> None:
        if not self.source_path or not self.source_path.exists():
            QMessageBox.warning(self, tr("app.title", self.lang), tr("conv.source_missing", self.lang))
            return
        if self.source_mode == "diffusion":
            if self.diff_info and self.diff_info.is_quantized:
                QMessageBox.warning(self, tr("app.title", self.lang), tr("conv.already_quantized_msg", self.lang))
                return
            if self._torch_py is None:
                QMessageBox.warning(self, tr("app.title", self.lang), tr("diff.torch_missing", self.lang))
                return
        else:
            if self.model_info and self.model_info.needs_bridge:
                QMessageBox.warning(self, tr("app.title", self.lang), tr("conv.needs_bridge_msg", self.lang))
                return
            if self.model_info and self.model_info.is_quantized:
                QMessageBox.warning(self, tr("app.title", self.lang), tr("conv.already_quantized_msg", self.lang))
                return
        out = self.output_edit.text().strip()
        conflict = str(self.conflict_combo.currentData() or "error")
        if out and Path(out).exists() and conflict == "error":
            QMessageBox.warning(
                self, tr("app.title", self.lang), tr("out.exists_warn", self.lang, name=Path(out).name)
            )
            return
        self.open_out_btn.setVisible(False)
        if hasattr(self, "hero_band"):
            self.hero_band.begin_conversion()
        self._set_busy("converting", "foot.converting_init", indeterminate=True)
        self._start_process("convert", self._build_convert_args(for_preview=False))

    def _run_bridge_convert(self) -> None:
        if not self.source_path or not self.source_path.is_dir():
            return
        default_out = self.source_path.with_name(f"{self.source_path.name}-bf16.gguf")
        path, _ = QFileDialog.getSaveFileName(
            self, tr("model.bridge_btn", self.lang), str(default_out), "GGUF model (*.gguf)"
        )
        if not path:
            return
        self._bridge_target_path = Path(path)
        self._set_busy("bridging", "foot.bridging", indeterminate=True)
        self._start_process(
            "bridge",
            ["--json-events", "--bridge-convert", str(self.source_path), str(self._bridge_target_path)],
        )

    def _run_verify(self) -> None:
        target = self.verify_file_edit.text().strip()
        if not target or not Path(target).exists():
            QMessageBox.warning(self, tr("app.title", self.lang), tr("ver.file_ph", self.lang))
            return
        self._verify_result = None
        self.copy_sha_btn.setVisible(False)
        self.verify_badge.setVisible(False)
        self.verify_result_hint.setVisible(True)
        self.verify_result_hint.setText(tr("foot.verifying", self.lang))
        self.verify_result_meta.setVisible(False)
        self.verify_result_sha.setVisible(False)
        self.verify_result_errs.setVisible(False)

        mode = str(self.verify_mode_combo.currentData() or "auto")
        args = ["--json-events", "--verify", "--verify-mode", mode, target]
        if mode == "profile":
            args.extend(["--profile", self._materialize_profile_path(for_preview=False)])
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
        if line.startswith("{"):
            try:
                ev = json.loads(line)
                if isinstance(ev, dict) and "event" in ev:
                    self._handle_event(ev)
                    return
            except Exception:
                pass
        self._append_log(line)

    def _handle_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("event")
        if kind == "progress":
            cur = int(ev.get("index", 0))
            total = max(1, int(ev.get("total", 1)))
            tname = str(ev.get("tensor", ""))
            dtype = str(ev.get("dtype", ""))
            elapsed = float(ev.get("elapsed", 0.0))
            bdone = int(ev.get("bytes_done", 0))
            speed = f"{bdone / max(0.1, elapsed) / 1024**2:.1f} MiB/s"
            self.progress.setRange(0, total)
            self.progress.setValue(cur)
            self._set_foot_key("foot.converting", cur=cur, total=total, name=tname, dtype=dtype, speed=speed)
            if hasattr(self, "hero_band"):
                self.hero_band.update_progress(cur, total, tname, dtype, elapsed, bdone)
            if cur == 1 or cur % 15 == 0 or cur == total:
                self._append_log(f"[{cur}/{total}] {tname} -> {dtype} ({elapsed:.1f}s)")
        elif kind == "plan":
            self._append_log(
                f"Plan: {ev.get('profile')} · {ev.get('tensor_count')} tensors · {format_bytes(int(ev.get('total_bytes', 0)))}"
            )
        elif kind == "hashing":
            self._set_foot_key("foot.hashing")
        elif kind == "hash":
            self._append_log(f"SHA-256: {ev.get('sha256')}")
        elif kind == "done":
            if self.active_mode == "convert":
                out_p = ev.get("output")
                if out_p:
                    self.last_output_path = Path(str(out_p))
                    self.verify_file_edit.setText(str(out_p))
                    self.open_out_btn.setVisible(True)
                sec = str(ev.get("seconds", "?"))
                self._append_log(f"OK in {sec} s -> {out_p}")
                self._last_foot_key = ("foot.done_convert", {"sec": sec})
            elif self.active_mode == "bridge":
                out_p = ev.get("output")
                self._append_log(f"Bridge OK -> {out_p}")
        elif kind == "verify":
            self._verify_result = ev
            self._render_verify_result()
        elif kind == "log":
            self._append_log(str(ev.get("text", "")))
        elif kind == "error":
            raw_msg = str(ev.get("message", "Unknown error"))
            self._last_error_msg = localize_engine_error(raw_msg, self.lang)
            self._append_log(f"ERROR: {self._last_error_msg}")

    def _render_verify_result(self) -> None:
        res = self._verify_result
        if res is None:
            self.verify_result_hint.setText(tr("ver.result_empty", self.lang))
            return
        ok = bool(res.get("ok"))
        self.verify_result_hint.setVisible(False)
        self.verify_badge.setText(tr("ver.result_ok" if ok else "ver.result_fail", self.lang))
        set_prop(self.verify_badge, "state", "running" if ok else "error")
        self.verify_badge.setVisible(True)

        counts = res.get("counts") or {}
        dist = " · ".join(f"{k}: {v}" for k, v in counts.items())
        self.verify_result_meta.setText(
            tr(
                "ver.meta_out",
                self.lang,
                mode=res.get("mode", "-"),
                arch=res.get("architecture") or "-",
                count=res.get("tensor_count", 0),
                dist=dist or "-",
            )
        )
        self.verify_result_meta.setVisible(True)

        sha = res.get("sha256") or ""
        if sha:
            self.verify_result_sha.setText(tr("ver.sha_out", self.lang, sha=sha))
            self.verify_result_sha.setVisible(True)
            self.copy_sha_btn.setVisible(True)
        else:
            self.verify_result_sha.setVisible(False)
            self.copy_sha_btn.setVisible(False)

        errs = res.get("errors") or []
        if errs:
            localized = [localize_engine_error(str(e), self.lang) for e in errs]
            self.verify_result_errs.setText("\n".join(localized))
            self.verify_result_errs.setVisible(True)
        else:
            self.verify_result_errs.setVisible(False)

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
            if mode == "convert":
                if hasattr(self, "hero_band"):
                    self.hero_band.finish_conversion()
                key, kw = self._last_foot_key
                self._set_busy("done", key if key == "foot.done_convert" else "foot.done_convert", indeterminate=False, **(kw if key == "foot.done_convert" else {"sec": "?"}))
                self.progress.setValue(100)
                self._check_output_collision()
            elif mode == "verify":
                self._set_busy("done", "foot.done_verify", indeterminate=False)
                self.progress.setValue(100)
            elif mode == "bridge":
                self._set_busy("done", "foot.done_bridge", indeterminate=False)
                self.progress.setValue(100)
                if self._bridge_target_path and self._bridge_target_path.is_file():
                    self._set_source(self._bridge_target_path)
        else:
            msg = self._last_error_msg or f"exit code {exit_code}"
            self._set_busy("error", "foot.failed", indeterminate=False, msg=msg)
            self.progress.setValue(0)


# Backwards-compatible aliases
GGUFForgeStudio = StrataForgeStudio
DenseConverterStudio = StrataForgeStudio


def _set_windows_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        pass


def main() -> int:
    _set_windows_app_id()
    if load_settings().get("theme") == "minimal":
        QApplication.setAttribute(Qt.AA_UseSoftwareOpenGL, True)
    app = QApplication(sys.argv)
    app.setApplicationName("Strata Forge")
    app.setApplicationDisplayName("Strata Forge")
    app.setWindowIcon(forge_icon())
    load_fonts()
    win = StrataForgeStudio()
    _apply_windows_taskbar_icon(win)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
