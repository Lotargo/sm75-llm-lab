"""Design system, theme tokens, fonts, icons, and stylesheet for Strata Studio.

Supports six visual themes:
- dark: obsidian-slate desktop system with monochrome CTA and steel-cobalt accent
- light: clean daylight counterpart with ink CTA and cobalt accent
- magi: Evangelion MAGI-inspired tactical console combining Blender 5.2 Cycles
  3D-rendered hardware plates/switches with hexagonal HUD graphics
- eva01: Evangelion Unit-01 3D armor console with live bio-green glow/flicker
  and twin-eye visor + sync oscilloscope telemetry
- eva02: Evangelion Unit-02 Production Model 3D aerospace console with live
  optical emerald-teal/scarlet/orange glow/flicker, quad-eye visor, and combat gauge
- minimal: ultra-low-VRAM flat matte console (zero PNG textures, zero animations,
  zero offscreen shadow effects, active pixmap cache purge)
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QGuiApplication, QIcon, QPainter, QPixmap, QPixmapCache
from PySide6.QtSvg import QSvgRenderer

THEME_ORDER = ("dark", "light", "magi", "eva01", "eva02", "minimal")
THEME_LABELS = {
    "dark": "Тёмная (Slate / Cobalt)",
    "light": "Светлая (Daylight)",
    "magi": "MAGI (Evangelion 3D)",
    "eva01": "EVA-01 (Unit-01 3D + Glow)",
    "eva02": "EVA-02 (Unit-02 3D + Glow)",
    "minimal": "Минимум (Экономия VRAM)",
}

SHAPES = {
    "logo": '<path fill="#263245" d="M1 14 12 20 23 14V18L12 24 1 18Z"/><path fill="#4EA1FF" d="M1 8 12 14 23 8V12L12 18 1 12Z"/><path fill="#E8EDF5" d="M1 6 12 0 23 6 12 12Z"/>',
    "logo_min": '<path fill="#3A404D" d="M2 15 12 20.5 22 15V18L12 23.5 2 18Z"/><path fill="#8D98AA" d="M2 9.5 12 15 22 9.5V12.5L12 18 2 12.5Z"/><path fill="#E8EDF5" d="M2 7 12 1.5 22 7 12 12.5Z"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="1.5"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "upload": '<path d="M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4M12 16V3m-6 6 6-6 6 6"/>',
    "folder": '<path d="M3 19V5q0-1 1-1h5l3 3h8q1 0 1 1v11q0 1-1 1H4q-1 0-1-1ZM3 10H21"/>',
    "file": '<path d="M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h6"/>',
    "settings": '<path d="M3 6h4m4 0h10M3 12h10m4 0h4M3 18h3m4 0h11"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="8" cy="18" r="2"/>',
    "start": '<path d="M6 4l14 8-14 8z"/>',
    "check": '<path d="m4 12 5 5L20 6"/>',
    "log": '<path d="M3 5h18v14H3zM6 9l3 3-3 3m6 0h5"/>',
    "down": '<path d="m6 9 6 6 6-6"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "cube": '<path d="m12 2 10 5v10l-10 5-10-5V7L12 2ZM2 7l10 5 10-5m-10 5v10"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7l10-5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    "spark": '<path d="M13 2 4 14h7l-1 8 9-12h-7l1-8Z"/>',
    "hex": '<path d="M12 2 20.5 7v10L12 22 3.5 17V7L12 2Z"/><circle cx="12" cy="12" r="2.5"/>',
    "crosshair": '<circle cx="12" cy="12" r="7"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/><circle cx="12" cy="12" r="1.5"/>',
    "eye": '<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Z"/><circle cx="12" cy="12" r="3"/>',
    "refresh": '<path d="M20 4v6h-6M4 20v-6h6M20 10a8 8 0 0 0-13.7-5.6L4 6.7M4 14a8 8 0 0 0 13.7 5.6L20 17.3"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
    "moon": '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.5"/>',
    "copy": '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M5 16H3V3h12v2"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>',
    "code": '<path d="m8 7-5 5 5 5m8-10 5 5-5 5m-2-12-4 14"/>',
    "save": '<path d="M5 3h11l3 3v15H5zM8 3v5h7V3M8 21v-7h8v7"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3m-9 0 1 13h10l1-13"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "sliders": '<path d="M4 21v-7m0-4V3m8 18v-9m0-4V3m8 18v-5m0-4V3M1 14h6m2-6h6m2 8h6"/>',
    "clear": '<path d="M4 7h16M6 7l1 13h10l1-13M9 4h6"/>',
    "external": '<path d="M14 4h6v6m0-6-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "activity": '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5"/><path d="M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
}

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "name": "dark",
        "is_dark": "1",
        "page": "#0E1117",
        "surface": "#191D25",
        "subsurface": "#131720",
        "input": "#0E1117",
        "input_disabled": "#141821",
        "button": "#242A35",
        "button_hover": "#2D3443",
        "button_press": "#1C212B",
        "button_disabled": "#181C24",
        "ghost_hover": "#222733",
        "line": "#2B3240",
        "line_subtle": "#222834",
        "line_strong": "#3F4A5F",
        "bright": "#F5F7FA",
        "strong": "#E6ECF5",
        "text": "#D0D7E3",
        "secondary": "#A9B4C7",
        "muted": "#7A869A",
        "disabled_text": "#5E687A",
        "cta_bg": "#E8ECF2",
        "cta_hover": "#FFFFFF",
        "cta_ink": "#0D1117",
        "accent": "#4EA1FF",
        "accent_hover": "#6CB1FF",
        "accent_tint": "#16263D",
        "accent_border": "#2B4C7A",
        "pill_fg": "#9AB8FF",
        "pill_tint": "#1A253D",
        "pill_border": "#354D80",
        "ok": "#6E9E84",
        "ok_tint": "#141A18",
        "ok_border": "#2A3631",
        "amber": "#C99A4E",
        "amber_tint": "#1D1914",
        "amber_border": "#3D3324",
        "error": "#F07570",
        "error_bg": "#341C20",
        "error_hover": "#452329",
        "error_border": "#66333A",
        "popup_bg": "#1F242E",
        "popup_sel": "#2A3447",
        "scroll_handle": "#343C4D",
        "scroll_hover": "#4B566E",
        "progress_bg": "#262C38",
        "check_bg_disabled": "#242A35",
        "check_border_disabled": "#363E4F",
        "check_svg": "check-light.svg",
        "check_disabled_svg": "check-disabled-dark.svg",
        "icon": "#D6DCE8",
        "icon_muted": "#929EB3",
        "hero_hot": "#4EA1FF",
        "chart_secondary": "#B8C7DE",
        "tier_vram": "#9CC4F5",
        "tier_peer": "#9A86E0",
        "tier_ram": "#4B566E",
        "tier_warn": "#E8B254",
    },
    "light": {
        "name": "light",
        "is_dark": "0",
        "page": "#F2F5F9",
        "surface": "#FFFFFF",
        "subsurface": "#F7F9FC",
        "input": "#FFFFFF",
        "input_disabled": "#F1F4F8",
        "button": "#F4F6FA",
        "button_hover": "#E8EDF5",
        "button_press": "#DCE3EE",
        "button_disabled": "#F1F3F7",
        "ghost_hover": "#E9EEF5",
        "line": "#DDE3EC",
        "line_subtle": "#E8EDF4",
        "line_strong": "#BCC7D8",
        "bright": "#0D1117",
        "strong": "#181E29",
        "text": "#2A3342",
        "secondary": "#536379",
        "muted": "#758396",
        "disabled_text": "#9BA6B6",
        "cta_bg": "#141923",
        "cta_hover": "#273042",
        "cta_ink": "#FFFFFF",
        "accent": "#0B74E8",
        "accent_hover": "#0861C4",
        "accent_tint": "#E6F1FF",
        "accent_border": "#B2D1FB",
        "pill_fg": "#2457B2",
        "pill_tint": "#EBF2FF",
        "pill_border": "#BDD3FA",
        "ok": "#197B57",
        "ok_tint": "#E1F5EC",
        "ok_border": "#A5DFC8",
        "amber": "#9A5B00",
        "amber_tint": "#FFF4DC",
        "amber_border": "#E5C682",
        "error": "#B82E2A",
        "error_bg": "#FDECEC",
        "error_hover": "#FADADA",
        "error_border": "#EEB4B2",
        "popup_bg": "#FFFFFF",
        "popup_sel": "#E8EDF5",
        "scroll_handle": "#C4CEDD",
        "scroll_hover": "#9EADC3",
        "progress_bg": "#E1E7F0",
        "check_bg_disabled": "#E7ECF3",
        "check_border_disabled": "#CDD6E3",
        "check_svg": "check-light.svg",
        "check_disabled_svg": "check-disabled-light.svg",
        "icon": "#303B4D",
        "icon_muted": "#66758B",
        "hero_hot": "#0B74E8",
        "chart_secondary": "#536379",
        "tier_vram": "#365580",
        "tier_peer": "#6F5AC7",
        "tier_ram": "#9AA8BE",
        "tier_warn": "#C47D12",
    },
    "magi": {
        "name": "magi",
        "is_dark": "1",
        "page": "#0B0908",
        "surface": "rgba(18, 15, 13, 232)",
        "subsurface": "rgba(12, 10, 9, 238)",
        "input": "#090807",
        "input_disabled": "#12100E",
        "button": "#201B18",
        "button_hover": "#2C241F",
        "button_press": "#171310",
        "button_disabled": "#151210",
        "ghost_hover": "rgba(255, 134, 25, 34)",
        "line": "#3D3126",
        "line_subtle": "#2A221B",
        "line_strong": "#69503A",
        "bright": "#FFF4E4",
        "strong": "#F3E5D0",
        "text": "#DFCBB1",
        "secondary": "#B69F83",
        "muted": "#87745E",
        "disabled_text": "#5E5144",
        # Glowing NERV phosphor amber CTA + crimson emergency stop
        "cta_bg": "#FF7E14",
        "cta_hover": "#FF9838",
        "cta_ink": "#160A02",
        "accent": "#FF881C",
        "accent_hover": "#FFA347",
        "accent_tint": "#2D1A09",
        "accent_border": "#7A4514",
        "pill_fg": "#FF9F42",
        "pill_tint": "#2E1A0A",
        "pill_border": "#8A4D16",
        "ok": "#48DE72",
        "ok_tint": "#102818",
        "ok_border": "#246638",
        "amber": "#FF9F38",
        "amber_tint": "#2D1B09",
        "amber_border": "#7D4914",
        "error": "#FF564B",
        "error_bg": "#381210",
        "error_hover": "#4F1A17",
        "error_border": "#8F2A24",
        "popup_bg": "#171310",
        "popup_sel": "#36200D",
        "scroll_handle": "#4A3A2C",
        "scroll_hover": "#7A5B3E",
        "progress_bg": "#211B16",
        "check_bg_disabled": "#241E19",
        "check_border_disabled": "#3B3027",
        "check_svg": "check-magi.svg",
        "check_disabled_svg": "check-disabled-dark.svg",
        "icon": "#F2DFC6",
        "icon_muted": "#A99177",
        "hero_hot": "#FF881C",
        "chart_secondary": "#DFCBB1",
        "tier_vram": "#DFCBB1",
        "tier_peer": "#B388EB",
        "tier_ram": "#5E4B3B",
        "tier_warn": "#FFB84D",
    },
    "eva01": {
        "name": "eva01",
        "is_dark": "1",
        "page": "#08060E",
        "surface": "rgba(18, 12, 30, 224)",
        "subsurface": "rgba(12, 8, 21, 232)",
        "input": "#090611",
        "input_disabled": "#120D1D",
        "button": "#22153B",
        "button_hover": "#2F1D52",
        "button_press": "#180F2B",
        "button_disabled": "#140E21",
        "ghost_hover": "rgba(107, 255, 46, 28)",
        "line": "#442C70",
        "line_subtle": "#2C1D4A",
        "line_strong": "#6D46B3",
        "bright": "#F6F2FF",
        "strong": "#EAE2FC",
        "text": "#D4C6F0",
        "secondary": "#A794CC",
        "muted": "#7A6A9C",
        "disabled_text": "#584B73",
        # Unit-01 bio-green CTA + restraint orange + berserk crimson
        "cta_bg": "#63F02B",
        "cta_hover": "#84FF52",
        "cta_ink": "#071704",
        "accent": "#6BFF2E",
        "accent_hover": "#92FF63",
        "accent_tint": "#142B10",
        "accent_border": "#3A8F20",
        "pill_fg": "#C39EFF",
        "pill_tint": "#261647",
        "pill_border": "#6F43BF",
        "ok": "#6BFF2E",
        "ok_tint": "#132B0E",
        "ok_border": "#358A1E",
        "amber": "#FF942E",
        "amber_tint": "#2E1A0B",
        "amber_border": "#874D17",
        "error": "#FF455E",
        "error_bg": "#3A101B",
        "error_hover": "#521626",
        "error_border": "#99243D",
        "popup_bg": "#150E24",
        "popup_sel": "#2E1C54",
        "scroll_handle": "#4A317A",
        "scroll_hover": "#6D46B3",
        "progress_bg": "#1E1433",
        "check_bg_disabled": "#211636",
        "check_border_disabled": "#38265C",
        "check_svg": "check-eva01.svg",
        "check_disabled_svg": "check-disabled-dark.svg",
        "icon": "#E6DCFA",
        "icon_muted": "#9D8AC4",
        "hero_hot": "#6BFF2E",
        "chart_secondary": "#C39EFF",
        "tier_vram": "#C5A9FF",
        "tier_peer": "#FF942E",
        "tier_ram": "#573D8C",
        "tier_warn": "#FF942E",
    },
    "eva02": {
        "name": "eva02",
        "is_dark": "1",
        "page": "#0B0D12",
        "surface": "rgba(18, 21, 29, 228)",
        "subsurface": "rgba(12, 15, 21, 234)",
        "input": "#0A0C11",
        "input_disabled": "#13161F",
        "button": "#1C212D",
        "button_hover": "#272E3D",
        "button_press": "#141822",
        "button_disabled": "#141820",
        "ghost_hover": "rgba(216, 38, 46, 32)",
        "line": "#592228",
        "line_subtle": "#292E3B",
        "line_strong": "#D8262E",
        "bright": "#F5F7FA",
        "strong": "#E8EDF5",
        "text": "#D2DAE6",
        "secondary": "#A0AAB9",
        "muted": "#727D90",
        "disabled_text": "#50596A",
        # Canon Unit-02: EV-08 Mandarin Orange CTA, EV-06 Scarlet Red trim, Optical Emerald-Teal sensors
        "cta_bg": "#F78A18",
        "cta_hover": "#FFA03A",
        "cta_ink": "#0E0A06",
        "accent": "#F78A18",
        "accent_hover": "#FFA33D",
        "accent_tint": "#2E1A08",
        "accent_border": "#B85F10",
        "pill_fg": "#F5F7FA",
        "pill_tint": "#3B1217",
        "pill_border": "#D8262E",
        "ok": "#1CE8B5",
        "ok_tint": "#092922",
        "ok_border": "#148066",
        "amber": "#F78A18",
        "amber_tint": "#2E1A08",
        "amber_border": "#9E5310",
        "error": "#E8323A",
        "error_bg": "#3A1015",
        "error_hover": "#4F151C",
        "error_border": "#C4222A",
        "popup_bg": "#151923",
        "popup_sel": "#3A151A",
        "scroll_handle": "#4A242B",
        "scroll_hover": "#D8262E",
        "progress_bg": "#1F2430",
        "check_bg_disabled": "#1E2330",
        "check_border_disabled": "#343B4D",
        "check_svg": "check-eva02.svg",
        "check_disabled_svg": "check-disabled-dark.svg",
        "icon": "#E8EDF5",
        "icon_muted": "#9AA5B8",
        "hero_hot": "#F78A18",
        "chart_secondary": "#1CE8B5",
        "tier_vram": "#1CE8B5",
        "tier_peer": "#F78A18",
        "tier_ram": "#5E2B33",
        "tier_warn": "#FFA03A",
    },
    "minimal": {
        "name": "minimal",
        "is_dark": "1",
        "page": "#0D0E11",
        "surface": "#13151A",
        "subsurface": "#101216",
        "input": "#0B0C0F",
        "input_disabled": "#111318",
        "button": "#1B1E25",
        "button_hover": "#242832",
        "button_press": "#15171D",
        "button_disabled": "#13151A",
        "ghost_hover": "#1A1D24",
        "line": "#252932",
        "line_subtle": "#1C1F27",
        "line_strong": "#3B414F",
        "bright": "#EFF3F8",
        "strong": "#E2E7EF",
        "text": "#C9D0DC",
        "secondary": "#929BA9",
        "muted": "#6C7484",
        "disabled_text": "#4F5664",
        "cta_bg": "#E6EBF2",
        "cta_hover": "#FFFFFF",
        "cta_ink": "#0D0E11",
        "accent": "#C8D3E3",
        "accent_hover": "#E6EBF2",
        "accent_tint": "#1D222B",
        "accent_border": "#465063",
        "pill_fg": "#E6EBF2",
        "pill_tint": "#20252F",
        "pill_border": "#4E576A",
        "ok": "#7AA18B",
        "ok_tint": "#131716",
        "ok_border": "#262D2A",
        "amber": "#C89B52",
        "amber_tint": "#1A1713",
        "amber_border": "#3A3226",
        "error": "#E06363",
        "error_bg": "#2B1517",
        "error_hover": "#3A1C1F",
        "error_border": "#632D32",
        "popup_bg": "#15181F",
        "popup_sel": "#232833",
        "scroll_handle": "#2C313D",
        "scroll_hover": "#434A5B",
        "progress_bg": "#1D2028",
        "check_bg_disabled": "#1B1E26",
        "check_border_disabled": "#2C313D",
        "check_svg": "check-minimal.svg",
        "check_disabled_svg": "check-disabled-dark.svg",
        "icon": "#CFD6E2",
        "icon_muted": "#8790A0",
        "hero_hot": "#D9A441",
        "chart_secondary": "#A9B4C6",
        "tier_vram": "#B6C2D4",
        "tier_peer": "#8C84D6",
        "tier_ram": "#444C5C",
        "tier_warn": "#D9A441",
    },
}

HEAT_RAMPS: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "minimal": (
        (0.00, (30, 34, 43)),
        (0.30, (48, 56, 72)),
        (0.48, (82, 98, 124)),
        (0.66, (152, 134, 86)),
        (0.84, (217, 164, 65)),
        (1.00, (247, 232, 190)),
    ),
    "dark": (
        (0.00, (27, 34, 48)),
        (0.30, (30, 53, 84)),
        (0.48, (40, 100, 173)),
        (0.66, (78, 161, 255)),
        (0.84, (130, 200, 255)),
        (1.00, (234, 245, 255)),
    ),
    "light": (
        (0.00, (220, 228, 239)),
        (0.30, (176, 200, 232)),
        (0.48, (106, 164, 236)),
        (0.66, (11, 116, 232)),
        (0.84, (8, 84, 176)),
        (1.00, (13, 17, 23)),
    ),
    "magi": (
        (0.00, (36, 28, 22)),
        (0.30, (82, 43, 18)),
        (0.48, (168, 74, 12)),
        (0.66, (255, 136, 28)),
        (0.84, (255, 184, 77)),
        (1.00, (255, 244, 228)),
    ),
    "eva01": (
        (0.00, (29, 19, 51)),
        (0.30, (56, 30, 102)),
        (0.48, (92, 50, 168)),
        (0.66, (72, 201, 36)),
        (0.84, (107, 255, 46)),
        (1.00, (230, 255, 217)),
    ),
    "eva02": (
        (0.00, (30, 34, 46)),
        (0.30, (89, 26, 32)),
        (0.48, (184, 34, 43)),
        (0.66, (232, 50, 58)),
        (0.84, (247, 138, 24)),
        (1.00, (255, 240, 214)),
    ),
}


def heat_ramp(theme_name: str = "minimal") -> tuple[tuple[float, tuple[int, int, int]], ...]:
    return HEAT_RAMPS.get(theme_name, HEAT_RAMPS["minimal"])

_FONTS_LOADED = False
_SANS_FAMILY = "Segoe UI"
_MONO_FAMILY = "Consolas"
_MAGI_PIX_CACHE: dict[str, QPixmap] = {}


def ui_resource_dir(sub: str) -> Path:
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "ui" / sub)
    here = Path(__file__).resolve().parent
    candidates.append(here / sub)
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "ui" / sub)
    for cand in candidates:
        if cand.is_dir():
            return cand
    return here / sub


def load_fonts() -> tuple[str, str]:
    """Load bundled Tunnel Sans (Inter) and Tunnel Mono (JetBrains Mono) fonts."""
    global _FONTS_LOADED, _SANS_FAMILY, _MONO_FAMILY
    if _FONTS_LOADED:
        return _SANS_FAMILY, _MONO_FAMILY
    if QGuiApplication.instance() is None:
        return _SANS_FAMILY, _MONO_FAMILY

    font_dir = ui_resource_dir("fonts")
    sans_found = None
    mono_found = None
    for fname in ("TunnelSans-Regular.ttf", "TunnelSans-SemiBold.ttf", "TunnelMono-SemiBold.ttf"):
        fp = font_dir / fname
        if not fp.is_file():
            continue
        fid = QFontDatabase.addApplicationFont(str(fp))
        if fid >= 0:
            fams = QFontDatabase.applicationFontFamilies(fid)
            if fams:
                if "Mono" in fname:
                    mono_found = fams[0]
                else:
                    sans_found = fams[0]

    if sans_found:
        _SANS_FAMILY = sans_found
    if mono_found:
        _MONO_FAMILY = mono_found
    _FONTS_LOADED = True
    return _SANS_FAMILY, _MONO_FAMILY


def font_families() -> tuple[str, str]:
    return load_fonts()


def palette(theme_name: str = "dark") -> dict[str, str]:
    return THEMES.get(theme_name, THEMES["dark"])


def icon(name: str, color: str = "#D6DCE8", size: int = 20) -> QIcon:
    stroke = "none" if name in ("logo", "logo_min") else color
    raw = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        f'viewBox="0 0 24 24" fill="none" stroke="{stroke}" stroke-width="1.75" '
        f'stroke-linecap="round" stroke-linejoin="round">{SHAPES[name]}</svg>'
    )
    p = QPixmap(size * 2, size * 2)
    p.fill(Qt.transparent)
    paint = QPainter(p)
    QSvgRenderer(raw.encode()).render(paint)
    paint.end()
    p.setDevicePixelRatio(2)
    return QIcon(p)


def clear_theme_pixmap_cache(low_vram: bool = False) -> None:
    """Release cached high-res theme bitmaps and tighten Qt's pixmap cache in minimal mode."""
    _MAGI_PIX_CACHE.clear()
    if QGuiApplication.instance() is not None:
        QPixmapCache.clear()
        QPixmapCache.setCacheLimit(1024 if low_vram else 10240)


def theme_asset_pixmap(folder: str, filename: str) -> QPixmap:
    """Load and cache a Blender/Nano Banana PNG asset from ui/assets/<folder>/."""
    key = f"{folder}/{filename}"
    cached = _MAGI_PIX_CACHE.get(key)
    if cached is not None:
        return cached
    p = ui_resource_dir("assets") / folder / filename
    pix = QPixmap(str(p)) if p.is_file() else QPixmap()
    _MAGI_PIX_CACHE[key] = pix
    return pix


def magi_asset_pixmap(filename: str) -> QPixmap:
    return theme_asset_pixmap("magi", filename)


def logo_pixmap(size: int = 36, theme_name: str = "dark") -> QPixmap:
    """Return crisp HiDPI Strata Studio logo pixmap matching the active theme."""
    if theme_name == "minimal":
        return icon("logo_min", size=size).pixmap(size, size)
    if theme_name == "magi":
        logo_path = ui_resource_dir("assets") / "magi" / "strata-logo-magi.png"
    elif theme_name == "eva01":
        logo_path = ui_resource_dir("assets") / "eva01" / "strata-logo-eva01.png"
    elif theme_name == "eva02":
        logo_path = ui_resource_dir("assets") / "eva02" / "strata-logo-eva02.png"
    else:
        logo_path = ui_resource_dir("assets") / "strata-logo.png"
    if not logo_path.is_file():
        logo_path = ui_resource_dir("assets") / "strata-logo.png"
    if logo_path.is_file():
        src = QPixmap(str(logo_path))
        if not src.isNull():
            scaled = src.scaled(
                size * 2,
                size * 2,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(2)
            return scaled
    return icon("logo", size=size).pixmap(size, size)


def logo_icon(theme_name: str = "dark") -> QIcon:
    if theme_name == "minimal":
        return icon("logo_min", size=32)
    if theme_name == "magi":
        p = ui_resource_dir("assets") / "magi" / "strata-logo-magi.png"
        if p.is_file():
            ic = QIcon(str(p))
            if not ic.isNull():
                return ic
    elif theme_name == "eva01":
        p = ui_resource_dir("assets") / "eva01" / "strata-logo-eva01.png"
        if p.is_file():
            ic = QIcon(str(p))
            if not ic.isNull():
                return ic
    elif theme_name == "eva02":
        p = ui_resource_dir("assets") / "eva02" / "strata-logo-eva02.png"
        if p.is_file():
            ic = QIcon(str(p))
            if not ic.isNull():
                return ic
    logo_path = ui_resource_dir("assets") / "strata-logo.png"
    if logo_path.is_file():
        ic = QIcon(str(logo_path))
        if not ic.isNull():
            return ic
    return icon("logo", size=64)


def set_windows_titlebar_theme(widget, dark: bool) -> None:
    """Sync Windows 10/11 DWM titlebar frame with Dark/Light mode."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        val = ctypes.c_int(1 if dark else 0)
        dwmapi = ctypes.windll.dwmapi
        for attr in (20, 19):
            res = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(val),
                ctypes.sizeof(val),
            )
            if res == 0:
                break
    except Exception:
        pass


def _qss_asset_url(rel_path: str) -> str:
    p = ui_resource_dir("assets") / rel_path
    return p.resolve().as_posix()


def build_stylesheet(theme_name: str = "dark") -> str:
    t = palette(theme_name)
    sans, mono = load_fonts()
    is_magi = theme_name == "magi"
    is_eva01 = theme_name == "eva01"
    is_eva02 = theme_name == "eva02"
    is_minimal = theme_name == "minimal"
    is_hw = is_magi or is_eva01 or is_eva02
    check_url = _qss_asset_url(t["check_svg"])
    check_dis_url = _qss_asset_url(t["check_disabled_svg"])

    card_r = "4px" if is_minimal else ("5px" if is_hw else "14px")
    sub_r = "3px" if is_minimal else ("4px" if is_hw else "12px")
    ctrl_r = "3px" if is_minimal else ("4px" if is_hw else "9px")
    pill_r = "3px" if (is_hw or is_minimal) else "8px"
    chk_r = "2px" if (is_hw or is_minimal) else "5px"

    hw_overrides = ""
    if is_magi:
        key_amber = _qss_asset_url("magi/magi-key-amber.png")
        key_crimson = _qss_asset_url("magi/magi-key-crimson.png")
        key_dark = _qss_asset_url("magi/magi-key-dark.png")
        hw_overrides = f"""
/* MAGI 3D Blender Hardware Surfaces & Tactical Framing */
QFrame#headerRail {{
    background: transparent;
    border: none;
    border-radius: 5px;
}}
QFrame#tray, QFrame#tray[loaded="true"], QFrame#footDeck {{
    background: transparent;
    border: none;
    border-radius: 5px;
}}
QFrame#card {{
    background: {t['surface']};
    border: 1px solid #4A3929;
    border-top: 2px solid #754A1D;
    border-radius: 5px;
}}
QFrame#subcard {{
    background: {t['subsurface']};
    border: 1px solid #33271D;
    border-left: 2px solid #59391A;
    border-radius: 4px;
}}
QLabel#brand {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #FFF4E4;
}}
QLabel#brandSlash {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 16px;
    font-weight: 700;
    color: #FF881C;
}}
QLabel#brandSub {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #FF9A3C;
}}
QLabel#sectionTitle {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.6px;
    color: #FF9A3C;
}}
QLabel#metaChip {{
    color: #FF9A3C;
    background: rgba(14, 11, 9, 230);
    border: 1px solid #573B1E;
    border-radius: 3px;
}}
QPushButton {{
    border-image: url("{key_dark}") 8 12 8 12 stretch stretch;
    border-width: 8px 12px 8px 12px;
    padding: 0px 6px;
    background: transparent;
    color: #F3E5D0;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton:hover {{
    color: #FFFFFF;
}}
QPushButton:disabled {{
    border-image: none;
    background: #171310;
    color: #5E5144;
    border: 1px solid #2A221B;
    border-radius: 4px;
    padding: 6px 12px;
}}
QPushButton#primary {{
    border-image: url("{key_amber}") 8 36 8 36 stretch stretch;
    border-width: 8px 36px 8px 36px;
    padding: 1px 6px;
    background: transparent;
    color: #1A0B02;
    font-weight: 700;
    font-size: 13px;
    min-height: 22px;
}}
QPushButton#primary:hover {{
    color: #000000;
}}
QPushButton#primary:disabled {{
    border-image: none;
    background: #1E1813;
    color: #5E5144;
    border: 1px solid #2E241C;
    border-radius: 4px;
    padding: 8px 18px;
}}
QPushButton#stop {{
    border-image: url("{key_crimson}") 8 36 8 36 stretch stretch;
    border-width: 8px 36px 8px 36px;
    padding: 1px 6px;
    background: transparent;
    color: #FFF4EC;
    font-weight: 700;
    font-size: 13px;
    min-height: 22px;
}}
QPushButton#ghost {{
    border-image: none;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 6px 10px;
    background: transparent;
    color: #DFCBB1;
}}
QPushButton#ghost:hover {{
    background: rgba(255, 134, 25, 32);
    border-color: #6B4119;
    color: #FFF4E4;
}}
QPushButton#iconBtn, QPushButton#dangerIconBtn {{
    border-image: none;
    background: #1D1814;
    border: 1px solid #443528;
    border-radius: 4px;
    padding: 0px;
}}
QPushButton#iconBtn:hover {{
    background: #2C231C;
    border-color: #FF881C;
}}
QPushButton#dangerIconBtn:hover {{
    background: #3B1513;
    border-color: #FF564B;
}}
QPushButton#themeBtn {{
    border-image: none;
    background: rgba(16, 13, 11, 220);
    border: 1px solid #6E461E;
    border-radius: 4px;
    padding: 5px 10px;
    color: #FFA347;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 700;
}}
QPushButton#themeBtn:hover {{
    background: #2D1B0A;
    border-color: #FF881C;
    color: #FFF4E4;
}}
QPushButton#engineChip {{
    border-image: none;
    border-radius: 4px;
    padding: 5px 10px;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
}}
QPushButton#endpointBtn {{
    border-image: none;
    background: #0C0A09;
    border: 1px solid #3D3024;
    border-radius: 4px;
    padding: 7px 11px;
    color: #F3E5D0;
}}
QPushButton#endpointBtn:hover {{
    background: #1C1510;
    border-color: #FF881C;
    color: #FFF4E4;
}}
QPushButton#pill, QPushButton#modePill {{
    border-image: none;
    background: #120F0D;
    border: 1px solid #3B2E23;
    border-radius: 3px;
    padding: 5px 11px;
    color: #B69F83;
}}
QPushButton#pill:hover, QPushButton#modePill:hover {{
    background: #241C16;
    border-color: #704A24;
    color: #FFF4E4;
}}
QPushButton#pill:checked, QPushButton#modePill:checked {{
    background: #331C08;
    border: 1px solid #FF881C;
    color: #FF9F42;
}}
QPushButton#tabBtn {{
    border-image: none;
    border: 0;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 10px 14px 9px 14px;
    background: transparent;
    color: #B69F83;
}}
QPushButton#tabBtn:hover {{
    color: #FFF4E4;
    background: rgba(255, 134, 25, 22);
}}
QPushButton#tabBtn:checked {{
    color: #FF881C;
    border-bottom: 2px solid #FF881C;
    background: rgba(255, 134, 25, 16);
}}
"""
    elif is_eva01:
        key_green = _qss_asset_url("eva01/eva01-key-green.png")
        key_crimson = _qss_asset_url("eva01/eva01-key-crimson.png")
        key_purple = _qss_asset_url("eva01/eva01-key-purple.png")
        hw_overrides = f"""
/* EVA-01 Unit-01 3D Blender Armor Surfaces & Bio-Sync Glow Framing */
QFrame#headerRail {{
    background: transparent;
    border: none;
    border-radius: 5px;
}}
QFrame#tray, QFrame#tray[loaded="true"], QFrame#footDeck {{
    background: transparent;
    border: none;
    border-radius: 5px;
}}
QFrame#card {{
    background: {t['surface']};
    border: 1px solid #4A2D80;
    border-top: 2px solid #63F02B;
    border-radius: 5px;
}}
QFrame#subcard {{
    background: {t['subsurface']};
    border: 1px solid #321F57;
    border-left: 2px solid #7545CF;
    border-radius: 4px;
}}
QLabel#brand {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #F6F2FF;
}}
QLabel#brandSlash {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 16px;
    font-weight: 700;
    color: #6BFF2E;
}}
QLabel#brandSub {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #7CFF48;
}}
QLabel#sectionTitle {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.6px;
    color: #7CFF48;
}}
QLabel#metaChip {{
    color: #7CFF48;
    background: rgba(14, 9, 24, 232);
    border: 1px solid #3C8A22;
    border-radius: 3px;
}}
QPushButton {{
    border-image: url("{key_purple}") 8 12 8 12 stretch stretch;
    border-width: 8px 12px 8px 12px;
    padding: 0px 6px;
    background: transparent;
    color: #F0E9FF;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton:hover {{
    color: #FFFFFF;
}}
QPushButton:disabled {{
    border-image: none;
    background: #140E22;
    color: #584B73;
    border: 1px solid #2B1D47;
    border-radius: 4px;
    padding: 6px 12px;
}}
QPushButton#primary {{
    border-image: url("{key_green}") 8 36 8 36 stretch stretch;
    border-width: 8px 36px 8px 36px;
    padding: 1px 6px;
    background: transparent;
    color: #061703;
    font-weight: 700;
    font-size: 13px;
    min-height: 22px;
}}
QPushButton#primary:hover {{
    color: #000000;
}}
QPushButton#primary:disabled {{
    border-image: none;
    background: #171026;
    color: #584B73;
    border: 1px solid #2D1F4A;
    border-radius: 4px;
    padding: 8px 18px;
}}
QPushButton#stop {{
    border-image: url("{key_crimson}") 8 36 8 36 stretch stretch;
    border-width: 8px 36px 8px 36px;
    padding: 1px 6px;
    background: transparent;
    color: #FFF0F3;
    font-weight: 700;
    font-size: 13px;
    min-height: 22px;
}}
QPushButton#ghost {{
    border-image: none;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 6px 10px;
    background: transparent;
    color: #DFD2FA;
}}
QPushButton#ghost:hover {{
    background: rgba(107, 255, 46, 26);
    border-color: #469E24;
    color: #FFFFFF;
}}
QPushButton#iconBtn, QPushButton#dangerIconBtn {{
    border-image: none;
    background: #1B1130;
    border: 1px solid #4A2E7D;
    border-radius: 4px;
    padding: 0px;
}}
QPushButton#iconBtn:hover {{
    background: #2B1B4D;
    border-color: #6BFF2E;
}}
QPushButton#dangerIconBtn:hover {{
    background: #401220;
    border-color: #FF455E;
}}
QPushButton#themeBtn {{
    border-image: none;
    background: rgba(15, 9, 26, 224);
    border: 1px solid #49A826;
    border-radius: 4px;
    padding: 5px 10px;
    color: #7CFF48;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 700;
}}
QPushButton#themeBtn:hover {{
    background: #162E11;
    border-color: #7CFF48;
    color: #FFFFFF;
}}
QPushButton#engineChip {{
    border-image: none;
    border-radius: 4px;
    padding: 5px 10px;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
}}
QPushButton#endpointBtn {{
    border-image: none;
    background: #0A0712;
    border: 1px solid #422A6E;
    border-radius: 4px;
    padding: 7px 11px;
    color: #EAE2FC;
}}
QPushButton#endpointBtn:hover {{
    background: #1D1233;
    border-color: #6BFF2E;
    color: #FFFFFF;
}}
QPushButton#pill, QPushButton#modePill {{
    border-image: none;
    background: #120B21;
    border: 1px solid #3C2666;
    border-radius: 3px;
    padding: 5px 11px;
    color: #A794CC;
}}
QPushButton#pill:hover, QPushButton#modePill:hover {{
    background: #23163D;
    border-color: #7245C4;
    color: #F6F2FF;
}}
QPushButton#pill:checked, QPushButton#modePill:checked {{
    background: #142E0F;
    border: 1px solid #6BFF2E;
    color: #7CFF48;
}}
QPushButton#tabBtn {{
    border-image: none;
    border: 0;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 10px 14px 9px 14px;
    background: transparent;
    color: #A794CC;
}}
QPushButton#tabBtn:hover {{
    color: #F6F2FF;
    background: rgba(117, 69, 207, 36);
}}
QPushButton#tabBtn:checked {{
    color: #7CFF48;
    border-bottom: 2px solid #6BFF2E;
    background: rgba(107, 255, 46, 18);
}}
"""
    elif is_eva02:
        key_amber = _qss_asset_url("eva02/eva02-key-amber.png")
        key_crimson = _qss_asset_url("eva02/eva02-key-crimson.png")
        key_redmetal = _qss_asset_url("eva02/eva02-key-redmetal.png")
        hw_overrides = f"""
/* EVA-02 Canon Unit-02: EV-06 Scarlet Red, EV-08 Mandarin Orange, Stark White, Optical Teal & Gunmetal */
QFrame#headerRail {{
    background: transparent;
    border: none;
    border-radius: 5px;
}}
QFrame#tray, QFrame#tray[loaded="true"], QFrame#footDeck {{
    background: transparent;
    border: none;
    border-radius: 5px;
}}
QFrame#card {{
    background: {t['surface']};
    border: 1px solid #8A1E26;
    border-top: 2px solid #D8262E;
    border-radius: 5px;
}}
QFrame#subcard {{
    background: {t['subsurface']};
    border: 1px solid #2A303E;
    border-left: 2px solid #F78A18;
    border-radius: 4px;
}}
QLabel#brand {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #F5F7FA;
}}
QLabel#brandSlash {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 16px;
    font-weight: 700;
    color: #D8262E;
}}
QLabel#brandSub {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #F78A18;
}}
QLabel#sectionTitle {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.6px;
    color: #F78A18;
}}
QLabel#metaChip {{
    color: #1CE8B5;
    background: rgba(11, 14, 20, 232);
    border: 1px solid #167A62;
    border-radius: 3px;
}}
QLabel#profileLabel {{
    color: #F5F7FA;
    background: rgba(14, 17, 24, 230);
    border: 1px solid #8A1E26;
    border-radius: 3px;
    padding: 4px 9px;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 700;
}}
QPushButton {{
    border-image: url("{key_redmetal}") 8 12 8 12 stretch stretch;
    border-width: 8px 12px 8px 12px;
    padding: 0px 6px;
    background: transparent;
    color: #F2F5FA;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton:hover {{
    color: #FFFFFF;
}}
QPushButton:disabled {{
    border-image: none;
    background: #141820;
    color: #545E70;
    border: 1px solid #262C38;
    border-radius: 4px;
    padding: 6px 12px;
}}
QPushButton#primary {{
    border-image: url("{key_amber}") 8 36 8 36 stretch stretch;
    border-width: 8px 36px 8px 36px;
    padding: 1px 6px;
    background: transparent;
    color: #0E0A06;
    font-weight: 700;
    font-size: 13px;
    min-height: 22px;
}}
QPushButton#primary:hover {{
    color: #000000;
}}
QPushButton#primary:disabled {{
    border-image: none;
    background: #181C26;
    color: #545E70;
    border: 1px solid #29303E;
    border-radius: 4px;
    padding: 8px 18px;
}}
QPushButton#stop {{
    border-image: url("{key_crimson}") 8 36 8 36 stretch stretch;
    border-width: 8px 36px 8px 36px;
    padding: 1px 6px;
    background: transparent;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 13px;
    min-height: 22px;
}}
QPushButton#ghost {{
    border-image: none;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 6px 10px;
    background: transparent;
    color: #E2E8F2;
}}
QPushButton#ghost:hover {{
    background: rgba(216, 38, 46, 32);
    border-color: #D8262E;
    color: #FFFFFF;
}}
QPushButton#iconBtn, QPushButton#dangerIconBtn {{
    border-image: none;
    background: #181C26;
    border: 1px solid #6E2027;
    border-radius: 4px;
    padding: 0px;
}}
QPushButton#iconBtn:hover {{
    background: #232938;
    border-color: #F78A18;
}}
QPushButton#dangerIconBtn:hover {{
    background: #471419;
    border-color: #E8323A;
}}
QPushButton#themeBtn {{
    border-image: none;
    background: rgba(14, 17, 24, 228);
    border: 1px solid #D8262E;
    border-radius: 4px;
    padding: 5px 10px;
    color: #F78A18;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 700;
}}
QPushButton#themeBtn:hover {{
    background: #331418;
    border-color: #F78A18;
    color: #FFFFFF;
}}
QPushButton#engineChip {{
    border-image: none;
    border-radius: 4px;
    padding: 5px 10px;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
}}
QPushButton#endpointBtn {{
    border-image: none;
    background: #0B0E14;
    border: 1px solid #303747;
    border-radius: 4px;
    padding: 7px 11px;
    color: #EDF2FA;
}}
QPushButton#endpointBtn:hover {{
    background: #1A1F2B;
    border-color: #F78A18;
    color: #FFFFFF;
}}
QPushButton#pill, QPushButton#modePill {{
    border-image: none;
    background: #11141C;
    border: 1px solid #303747;
    border-radius: 3px;
    padding: 5px 11px;
    color: #A0AAB9;
}}
QPushButton#pill:hover, QPushButton#modePill:hover {{
    background: #1E2330;
    border-color: #D8262E;
    color: #F5F7FA;
}}
QPushButton#pill:checked, QPushButton#modePill:checked {{
    background: #2E1A08;
    border: 1px solid #F78A18;
    color: #FFA03A;
}}
QPushButton#tabBtn {{
    border-image: none;
    border: 0;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 10px 14px 9px 14px;
    background: transparent;
    color: #9AA5B8;
}}
QPushButton#tabBtn:hover {{
    color: #F5F7FA;
    background: rgba(216, 38, 46, 28);
}}
QPushButton#tabBtn:checked {{
    color: #F78A18;
    border-bottom: 2px solid #D8262E;
    background: rgba(216, 38, 46, 20);
}}
"""
    elif is_minimal:
        hw_overrides = f"""
/* Minimal Ultra-Low-VRAM Theme: zero textures, zero alpha layers, flat opaque surfaces */
QLabel#brand {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 16px;
    font-weight: 700;
    color: #EFF3F8;
}}
QLabel#brandSlash {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 15px;
    color: #545D6E;
}}
QLabel#brandSub {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 15px;
    font-weight: 600;
    color: #9AA5B8;
}}
QLabel#sectionTitle {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.4px;
    color: #AEB8C9;
}}
QLabel#metaChip {{
    font-family: '{mono}', 'Consolas', monospace;
    color: #B4BECE;
    background: #13151A;
    border: 1px solid #2A2F3A;
    border-radius: 3px;
}}
QPushButton#themeBtn {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    background: #15181F;
    border: 1px solid #353C4A;
    color: #CFD6E2;
}}
QPushButton#themeBtn:hover {{
    background: #1F242E;
    border-color: #6B778F;
    color: #FFFFFF;
}}
QPushButton#tabBtn {{
    padding: 8px 12px 7px 12px;
    font-size: 12px;
}}
QPushButton#tabBtn:checked {{
    color: #EFF3F8;
    border-bottom: 2px solid #E6EBF2;
    background: #181B22;
}}
"""

    return f"""
QWidget {{
    background: transparent;
    color: {t['strong']};
    font-family: '{sans}', 'Segoe UI', sans-serif;
    font-size: 13px;
}}
QWidget#main, QDialog, QMessageBox {{
    background: {t['page']};
}}
QFrame#headerRail {{
    background: transparent;
    border: none;
}}
QFrame#card, QFrame#footDeck {{
    background: {t['surface']};
    border: 1px solid {t['line']};
    border-radius: {card_r};
}}
QFrame#subcard {{
    background: {t['subsurface']};
    border: 1px solid {t['line_subtle']};
    border-radius: {sub_r};
}}
QFrame#tray {{
    background: {t['surface']};
    border: 1px dashed {t['line_strong']};
    border-radius: {card_r};
}}
QFrame#tray[loaded="true"] {{
    background: {t['surface']};
    border: 1px solid {t['line']};
}}
QFrame#iconBadge {{
    background: {t['accent_tint']};
    border: 1px solid {t['accent_border']};
    border-radius: {ctrl_r};
}}
QFrame#rule {{
    background: {t['line_subtle']};
    max-height: 1px;
    min-height: 1px;
}}
QFrame#vrule {{
    background: {t['line_subtle']};
    max-width: 1px;
    min-width: 1px;
}}

/* Typography */
QLabel#brand {{
    font-size: 19px;
    font-weight: 600;
    color: {t['bright']};
}}
QLabel#brandSlash {{
    font-size: 19px;
    font-weight: 400;
    color: {t['muted']};
}}
QLabel#brandSub {{
    font-size: 19px;
    font-weight: 600;
    color: {t['secondary']};
}}
QLabel#h {{
    font-size: 15px;
    font-weight: 600;
    color: {t['bright']};
}}
QLabel#h2 {{
    font-size: 13px;
    font-weight: 600;
    color: {t['bright']};
}}
QLabel#sectionTitle {{
    font-size: 13px;
    font-weight: 600;
    color: {t['bright']};
}}
QLabel#fieldLabel, QLabel#profileLabel {{
    font-size: 12px;
    font-weight: 600;
    color: {t['secondary']};
}}
QLabel#muted {{
    color: {t['secondary']};
    font-size: 13px;
}}
QLabel#hint {{
    color: {t['muted']};
    font-size: 12px;
}}
QLabel#folderTag {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    color: {t['muted']};
}}
QLabel#mono {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    color: {t['text']};
}}
QLabel#notice {{
    color: {t['amber']};
    background: {t['amber_tint']};
    border: 1px solid {t['amber_border']};
    border-radius: {ctrl_r};
    padding: 7px 12px;
    font-size: 12px;
}}

/* Status & Info Pills */
QLabel#status {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 500;
    color: {t['muted']};
    background: transparent;
    border: 1px solid {t['line_subtle']};
    border-radius: {ctrl_r};
    padding: 4px 9px;
}}
QLabel#status[state="running"] {{
    color: {t['bright']};
    background: {t['subsurface']};
    border: 1px solid {t['line_strong']};
}}
QLabel#status[state="loading"] {{
    color: {t['amber']};
    background: {t['subsurface']};
    border: 1px solid {t['amber_border']};
}}
QLabel#status[state="error"] {{
    color: {t['error']};
    background: {t['error_bg']};
    border: 1px solid {t['error_border']};
}}
QLabel#metaChip {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    color: {t['secondary']};
    background: {t['subsurface']};
    border: 1px solid {t['line']};
    border-radius: {pill_r};
    padding: 4px 9px;
}}

/* Buttons */
QPushButton {{
    background: {t['button']};
    color: {t['strong']};
    border: 1px solid {t['line']};
    border-radius: {ctrl_r};
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 600;
    min-height: 20px;
}}
QPushButton:hover {{
    background: {t['button_hover']};
    border-color: {t['line_strong']};
}}
QPushButton:pressed {{
    background: {t['button_press']};
}}
QPushButton:disabled {{
    background: {t['button_disabled']};
    color: {t['disabled_text']};
    border-color: {t['line_subtle']};
}}
QPushButton#primary {{
    background: {t['cta_bg']};
    color: {t['cta_ink']};
    border: 1px solid {t['cta_bg']};
    font-size: 13px;
    font-weight: 600;
    padding: 8px 18px;
}}
QPushButton#primary:hover {{
    background: {t['cta_hover']};
    border-color: {t['cta_hover']};
}}
QPushButton#primary:disabled {{
    background: {t['button_disabled']};
    color: {t['disabled_text']};
    border-color: {t['line_subtle']};
}}
QPushButton#stop {{
    background: {t['error_bg']};
    color: {t['error']};
    border: 1px solid {t['error_border']};
    font-size: 13px;
    font-weight: 600;
    padding: 8px 18px;
}}
QPushButton#stop:hover {{
    background: {t['error_hover']};
    border-color: {t['error']};
}}
QPushButton#ghost {{
    background: transparent;
    color: {t['secondary']};
    border: 1px solid transparent;
    padding: 6px 10px;
}}
QPushButton#ghost:hover {{
    background: {t['ghost_hover']};
    color: {t['bright']};
}}
QPushButton#themeBtn {{
    background: {t['button']};
    color: {t['strong']};
    border: 1px solid {t['line']};
    border-radius: {ctrl_r};
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 600;
    min-height: 20px;
}}
QPushButton#themeBtn:hover {{
    background: {t['button_hover']};
    border-color: {t['line_strong']};
}}
QPushButton#iconBtn {{
    background: {t['button']};
    border: 1px solid {t['line']};
    border-radius: {ctrl_r};
    padding: 0px;
}}
QPushButton#iconBtn:hover {{
    background: {t['button_hover']};
    border-color: {t['line_strong']};
}}
QPushButton#iconBtn:disabled {{
    background: {t['button_disabled']};
    border-color: {t['line_subtle']};
}}
QPushButton#dangerIconBtn {{
    background: {t['button']};
    border: 1px solid {t['line']};
    border-radius: {ctrl_r};
    padding: 0px;
}}
QPushButton#dangerIconBtn:hover {{
    background: {t['error_bg']};
    border-color: {t['error_border']};
}}
QPushButton#dangerIconBtn:disabled {{
    background: {t['button_disabled']};
    border-color: {t['line_subtle']};
}}

/* Engine Status Chip Button */
QPushButton#engineChip {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 500;
    border-radius: {ctrl_r};
    padding: 4px 10px;
    min-height: 18px;
}}
QPushButton#engineChip[ok="true"] {{
    color: {t['secondary']};
    background: transparent;
    border: 1px solid {t['line_subtle']};
}}
QPushButton#engineChip[ok="true"]:hover {{
    color: {t['bright']};
    border-color: {t['line_strong']};
}}
QPushButton#engineChip[ok="false"] {{
    color: {t['amber']};
    background: {t['subsurface']};
    border: 1px solid {t['amber_border']};
}}
QPushButton#engineChip[ok="false"]:hover {{
    border-color: {t['amber']};
}}

/* Endpoint Copy Buttons */
QPushButton#endpointBtn {{
    background: {t['subsurface']};
    border: 1px solid {t['line']};
    border-radius: {ctrl_r};
    padding: 7px 11px;
    text-align: left;
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 600;
    color: {t['text']};
}}
QPushButton#endpointBtn:hover {{
    background: {t['button']};
    border-color: {t['accent']};
    color: {t['bright']};
}}

/* Pills & Segmented Controls */
QPushButton#pill {{
    background: {t['subsurface']};
    border: 1px solid {t['line']};
    border-radius: {pill_r};
    padding: 5px 12px;
    color: {t['secondary']};
    font-weight: 600;
    font-size: 12px;
    min-height: 18px;
}}
QPushButton#pill:hover {{
    background: {t['button']};
    color: {t['bright']};
}}
QPushButton#pill:checked {{
    background: {t['pill_tint']};
    border: 1px solid {t['pill_border']};
    color: {t['pill_fg']};
}}
QPushButton#modePill {{
    background: {t['input']};
    border: 1px solid {t['line']};
    border-radius: {pill_r};
    padding: 5px 11px;
    color: {t['secondary']};
    font-weight: 600;
    font-size: 12px;
    min-height: 18px;
}}
QPushButton#modePill:hover {{
    background: {t['button']};
    color: {t['bright']};
}}
QPushButton#modePill:checked {{
    background: {t['accent_tint']};
    border: 1px solid {t['accent_border']};
    color: {t['accent']};
}}

/* Navigation Tabs */
QPushButton#tabBtn {{
    background: transparent;
    border: 0;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 10px 14px 9px 14px;
    color: {t['secondary']};
    font-weight: 600;
    font-size: 13px;
}}
QPushButton#tabBtn:hover {{
    color: {t['bright']};
    background: {t['ghost_hover']};
    border-top-left-radius: {pill_r};
    border-top-right-radius: {pill_r};
}}
QPushButton#tabBtn:checked {{
    color: {t['accent']};
    border-bottom: 2px solid {t['accent']};
    background: transparent;
}}

/* Inputs */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
    border: 1px solid {t['line']};
    border-radius: {ctrl_r};
    padding: 6px 10px;
    background: {t['input']};
    color: {t['bright']};
    min-height: 20px;
    selection-background-color: {t['accent_border']};
    selection-color: {t['bright']};
}}
QLineEdit#monoInput {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
}}
QComboBox {{
    font-size: 13px;
    font-weight: 600;
    padding-right: 28px;
}}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {t['line_strong']};
}}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {t['disabled_text']};
    background: {t['input_disabled']};
    border-color: {t['line_subtle']};
}}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{
    border: 1px solid {t['accent']};
}}
QComboBox::drop-down {{
    border: none;
    width: 28px;
}}
QComboBox QAbstractItemView {{
    background: {t['popup_bg']};
    selection-background-color: {t['popup_sel']};
    selection-color: {t['bright']};
    color: {t['strong']};
    border: 1px solid {t['line_strong']};
    border-radius: {pill_r};
    padding: 4px;
    outline: 0;
}}
QSpinBox, QDoubleSpinBox {{
    padding-right: 8px;
}}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 0px;
    border: none;
}}
QPlainTextEdit {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    padding: 10px 12px;
}}
QPlainTextEdit#envbox {{
    min-height: 98px;
    max-height: 140px;
}}
QPlainTextEdit#cmdbox {{
    min-height: 136px;
}}

/* Checkboxes with real SVG tick & proper disabled state */
QCheckBox {{
    spacing: 8px;
    color: {t['text']};
    font-size: 13px;
}}
QCheckBox:disabled {{
    color: {t['disabled_text']};
}}
QCheckBox::indicator {{
    width: 17px;
    height: 17px;
    border-radius: {chk_r};
    border: 1px solid {t['line_strong']};
    background: {t['input']};
}}
QCheckBox::indicator:hover {{
    border-color: {t['accent']};
}}
QCheckBox::indicator:checked {{
    background: {t['accent']};
    border-color: {t['accent']};
    image: url("{check_url}");
}}
QCheckBox::indicator:disabled {{
    background: {t['input_disabled']};
    border-color: {t['line_subtle']};
}}
QCheckBox::indicator:checked:disabled {{
    background: {t['check_bg_disabled']};
    border-color: {t['check_border_disabled']};
    image: url("{check_dis_url}");
}}

/* Scrollbars & Progress */
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {t['scroll_handle']};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {t['scroll_hover']};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {t['scroll_handle']};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QProgressBar {{
    border: 0;
    border-radius: 3px;
    background: {t['progress_bg']};
    min-height: 5px;
    max-height: 5px;
}}
QProgressBar::chunk {{
    background: {t['accent']};
    border-radius: 3px;
}}
QToolTip {{
    color: {t['bright']};
    background: {t['popup_bg']};
    padding: 6px 9px;
    border: 1px solid {t['line_strong']};
    border-radius: {pill_r};
    font-size: 12px;
}}

/* Basalt-style Console Shell, Hairline Surfaces & Dense Telemetry Typography */
QFrame#topBar {{
    background: {t['page']};
    border: none;
    border-bottom: 1px solid {t['line_subtle']};
}}
QPushButton#navBtn {{
    border-image: none;
    background: transparent;
    border: none;
    border-radius: 4px;
    padding: 6px 10px;
    color: {t['muted']};
    font-size: 13px;
    font-weight: 500;
    min-height: 20px;
}}
QPushButton#navBtn:hover {{
    color: {t['bright']};
    background: transparent;
}}
QPushButton#navBtn:checked {{
    color: {t['bright']};
    font-weight: 700;
    background: transparent;
}}
QPushButton#modelPill {{
    border-image: none;
    background: {t['subsurface']};
    border: 1px solid {t['line']};
    border-radius: 5px;
    padding: 4px 10px;
    color: {t['bright']};
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton#modelPill:hover {{
    border-color: {t['line_strong']};
}}
QPushButton#modelPill[state="running"] {{
    border-color: {t['ok_border']};
}}
QPushButton#modelPill[state="loading"] {{
    border-color: {t['amber_border']};
}}
QPushButton#modelPill[state="error"] {{
    border-color: {t['error_border']};
}}
QPushButton#outlineCta {{
    border-image: none;
    background: {t['cta_bg']};
    border: 1px solid {t['cta_bg']};
    border-radius: 5px;
    padding: 5px 14px;
    color: {t['cta_ink']};
    font-size: 12px;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton#outlineCta:hover {{
    background: {t['cta_hover']};
    border-color: {t['cta_hover']};
    color: {t['cta_ink']};
}}
QPushButton#outlineCta:disabled {{
    background: {t['button_disabled']};
    border-color: {t['line_subtle']};
    color: {t['disabled_text']};
}}
QPushButton#outlineStop {{
    border-image: none;
    background: {t['button']};
    border: 1px solid {t['error_border']};
    border-radius: 5px;
    padding: 5px 14px;
    color: {t['bright']};
    font-size: 12px;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton#outlineStop:hover {{
    background: {t['error_bg']};
    border-color: {t['error']};
    color: {t['bright']};
}}
QFrame#heroBand {{
    background: transparent;
    border: none;
}}
QFrame#hairlineCard {{
    background: transparent;
    border: none;
    border-top: 1px solid {t['line_subtle']};
}}
QFrame#sourceStrip {{
    background: transparent;
    border: none;
    border-bottom: 1px solid {t['line_subtle']};
}}
QLabel#heroKicker {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
    color: {t['secondary']};
}}
QLabel#heroMeta {{
    font-size: 11px;
    color: {t['muted']};
}}
QLabel#heroValue {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 40px;
    font-weight: 600;
    letter-spacing: -1px;
    color: {t['bright']};
}}
QLabel#heroValueHot {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 40px;
    font-weight: 600;
    letter-spacing: -1px;
    color: {t['hero_hot']};
}}
QLabel#heroUnit {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 13px;
    color: {t['muted']};
}}
QLabel#heroCaption {{
    font-size: 11px;
    color: {t['muted']};
}}
QPushButton#panelTabBtn {{
    border-image: none;
    background: transparent;
    border: 0;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 9px 12px 8px 12px;
    color: {t['muted']};
    font-size: 13px;
    font-weight: 500;
    min-height: 18px;
}}
QPushButton#panelTabBtn:hover {{
    color: {t['bright']};
    background: transparent;
}}
QPushButton#panelTabBtn:checked {{
    color: {t['bright']};
    font-weight: 600;
    border-bottom: 2px solid {t['hero_hot']};
    background: transparent;
}}
QFrame#slotHeaderBar {{
    background: transparent;
    border: none;
    border-bottom: 1px solid {t['line_subtle']};
}}
QLabel#slotTitle {{
    font-size: 13px;
    font-weight: 600;
    color: {t['bright']};
}}
QLabel#slotApiHot {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 600;
    color: {t['hero_hot']};
}}
QLabel#slotApiDim {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    color: {t['muted']};
}}
QLabel#slotSecKicker {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.9px;
    color: {t['secondary']};
}}
QLabel#slotBigNum {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 20px;
    font-weight: 600;
    color: {t['bright']};
}}
QLabel#slotBigHot {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 20px;
    font-weight: 600;
    color: {t['hero_hot']};
}}
QLabel#slotMedVal {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 600;
    color: {t['bright']};
}}
QLabel#kvKey {{
    font-size: 12px;
    color: {t['muted']};
}}
QLabel#kvVal {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    color: {t['bright']};
}}
QLabel#kvValHot {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 600;
    color: {t['hero_hot']};
}}
QLabel#kvValOk {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    font-weight: 600;
    color: {t['ok']};
}}
QLabel#kvValWarn {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    color: {t['amber']};
}}
QLabel#kvValDim {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    color: {t['muted']};
}}
QFrame#consoleFooter {{
    background: {t['page']};
    border: none;
    border-top: 1px solid {t['line_subtle']};
}}
QLabel#footerTicker {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    color: {t['secondary']};
}}
QLabel#footerTotals {{
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 11px;
    color: {t['muted']};
}}
QTableWidget#consoleTable {{
    background: transparent;
    border: none;
    gridline-color: {t['line_subtle']};
    color: {t['text']};
    font-family: '{mono}', 'Consolas', monospace;
    font-size: 12px;
    selection-background-color: {t['popup_sel']};
    selection-color: {t['bright']};
}}
QTableWidget#consoleTable::item {{
    padding: 5px 8px;
    border-bottom: 1px solid {t['line_subtle']};
}}
QTableWidget#consoleTable QHeaderView::section {{
    background: transparent;
    color: {t['muted']};
    border: none;
    border-bottom: 1px solid {t['line']};
    padding: 5px 8px;
    font-family: '{sans}', 'Segoe UI', sans-serif;
    font-size: 11px;
    font-weight: 500;
    text-align: left;
}}
{hw_overrides}
"""


STYLE = build_stylesheet("dark")
