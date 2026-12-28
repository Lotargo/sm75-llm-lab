"""Unit tests for shared Basalt-style telemetry widgets and server telemetry poller."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication

from core.telemetry_poller import build_expert_hex_grid
from ui.art import THEME_ORDER, build_stylesheet, heat_ramp, palette
from ui.telemetry import (
    HexMapWidget,
    HexSwatchWidget,
    MetricKVList,
    MiniHistogramWidget,
    SegmentedBarWidget,
    SparklineWidget,
    fmt_compact,
    fmt_dur,
    fmt_tick,
    heat_color,
    nice_ceiling,
)


class TelemetryUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_theme_tokens_and_stylesheets_for_all_themes(self) -> None:
        for theme in THEME_ORDER:
            t = palette(theme)
            for key in ("hero_hot", "chart_secondary", "tier_vram", "tier_peer", "tier_ram", "tier_warn"):
                self.assertIn(key, t, f"Missing token {key} in theme {theme}")
            ramp = heat_ramp(theme)
            self.assertEqual(len(ramp), 6)
            c0 = heat_color(0.0, theme)
            c1 = heat_color(1.0, theme)
            self.assertTrue(c0.isValid() and c1.isValid())
            qss = build_stylesheet(theme)
            self.assertIn("QFrame#topBar", qss)
            self.assertIn("QPushButton#panelTabBtn", qss)
            self.assertIn("QFrame#consoleFooter", qss)

    def test_formatters_and_axis_scaling(self) -> None:
        self.assertEqual(nice_ceiling(0, floor=40), 50.0)
        self.assertEqual(nice_ceiling(97.6, floor=40), 120.0)
        self.assertEqual(nice_ceiling(1167, floor=40), 1500.0)
        self.assertEqual(fmt_tick(1500), "1.5k")
        self.assertEqual(fmt_tick(600), "600")
        self.assertEqual(fmt_compact(133_000), "133K")
        self.assertEqual(fmt_compact(16_500_000), "16.5M")
        self.assertEqual(fmt_dur(0.49), "0.49 s")
        self.assertEqual(fmt_dur(125.0), "2 min")

    def test_expert_hex_grid_from_strp_ranks(self) -> None:
        eh = {
            "layers": 8,
            "experts": 32,
            "ranked": 180,
            "rank": [i if i < 180 else -1 for i in range(8 * 32)],
        }
        tiers, heats, tips, per_cell = build_expert_hex_grid(
            eh, vram_ratio=0.75, is_active=True, activity_level=0.8, cols=16, rows=4
        )
        self.assertEqual(len(tiers), 64)
        self.assertEqual(len(heats), 64)
        self.assertEqual(len(tips), 64)
        self.assertEqual(per_cell, 4)
        self.assertGreater(max(heats), 0.3)
        self.assertIn(0, tiers)
        self.assertIn(2, tiers)

    def test_widgets_paint_and_retheme(self) -> None:
        sp = SparklineWidget(theme_name="minimal")
        sp.set_series([None, 50.0, 92.5, 104.2, None, 88.0], shown_hint=104.2)
        sp.resize(320, 120)
        self.assertFalse(sp.grab().isNull())

        hm = HexMapWidget(theme_name="minimal", cols=12, rows=4)
        hm.set_idle_pattern(0.75)
        hm.resize(280, 110)
        self.assertFalse(hm.grab().isNull())

        sw = HexSwatchWidget(theme_name="minimal", hollow=True)
        self.assertFalse(sw.grab().isNull())

        sb = SegmentedBarWidget(theme_name="minimal")
        sb.set_segments([(0.4, "bright", "cached"), (0.3, "hero_hot", "prompt")])
        sb.resize(200, 6)
        self.assertFalse(sb.grab().isNull())

        mh = MiniHistogramWidget(theme_name="minimal")
        mh.set_values([0.2, 0.5, 0.8, 0.9, 0.6], highlight_last=True)
        mh.resize(160, 28)
        self.assertFalse(mh.grab().isNull())

        kv = MetricKVList([("a", "Output"), ("b", "TTFT")])
        kv.set_value("a", "12 038", "kvValHot")
        kv.set_value("b", "0.49 s")
        for theme in THEME_ORDER:
            sp.set_theme(theme)
            hm.set_theme(theme)
            sb.set_theme(theme)
            mh.set_theme(theme)


if __name__ == "__main__":
    unittest.main()
