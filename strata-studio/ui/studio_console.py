"""Basalt-structured live telemetry Console view for Strata Studio.

Follows Basalt's exact visual hierarchy (Hero 3-col telemetry -> underline panel
tabs -> dense 4-col slot card / requests / stats / hardware / logs) while using
Strata Studio's active theme palette (minimal default + dark/light/magi/eva01/eva02).
"""
# Yes, I know this design looks like Basalt. So what?!

from __future__ import annotations

import datetime
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.i18n import tr
from core.telemetry_poller import build_expert_hex_grid
from ui.art import palette
from ui.telemetry import (
    HexMapWidget,
    HexSwatchWidget,
    MetricKVList,
    MiniHistogramWidget,
    SegmentedBarWidget,
    SparklineWidget,
    fmt_compact,
    fmt_dur,
    fmt_spaced_int,
    fmt_tick,
)


def _lbl(text: str = "", obj: str = "", wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    if obj:
        w.setObjectName(obj)
    w.setWordWrap(wrap)
    return w


def _rule() -> QFrame:
    f = QFrame()
    f.setObjectName("rule")
    return f


class StudioConsoleView(QWidget):
    """Full Basalt-layout telemetry console for Strata Studio."""

    def __init__(self, log_widget: QWidget, theme_name: str = "minimal", lang: str = "en", parent: QWidget | None = None):
        super().__init__(parent)
        self._theme = theme_name
        self._lang = lang
        self._decode_hist: list[float | None] = [None] * 60
        self._prefill_hist: list[float | None] = [None] * 60
        self._gpu_hist: list[float | None] = [None] * 60
        self._cpu_hist: list[float | None] = [None] * 60
        self._draft_bars: list[float] = [0.0] * 10
        self._peak_decode: float = 0.0
        self._pulse: float = 0.0
        self._last_expert_heat: dict[str, Any] | None = None
        self._last_snapshot: dict[str, Any] | None = None
        self._last_state: str = "stopped"
        self._log_count: int = 0
        self._warn_count: int = 0
        self._gpu_count: int = 0
        self._req_count: int = 0
        self._slots_busy: int = 0
        self._slots_total: int = 1
        self._max_ctx_cfg: int = 32768
        self._build_ui(log_widget)
        self.set_theme(theme_name)
        self.retranslate(lang)

    def _build_ui(self, log_widget: QWidget) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 10)
        root.setSpacing(10)

        # ==================== 1. HERO 3-COLUMN BAND ====================
        hero = QFrame()
        hero.setObjectName("heroBand")
        hg = QGridLayout(hero)
        hg.setContentsMargins(0, 2, 0, 6)
        hg.setHorizontalSpacing(34)
        hg.setVerticalSpacing(4)
        hg.setColumnStretch(0, 11)
        hg.setColumnStretch(1, 10)
        hg.setColumnStretch(2, 11)
        hg.setRowStretch(3, 1)

        # Row 0: Section Kickers + context meta
        self.dec_kicker = _lbl("DECODE", "heroKicker")
        self.dec_meta = _lbl("", "heroMeta")
        dec_hd = QHBoxLayout()
        dec_hd.setContentsMargins(0, 0, 0, 0)
        dec_hd.setSpacing(8)
        dec_hd.addWidget(self.dec_kicker)
        dec_hd.addWidget(self.dec_meta)
        dec_hd.addStretch(1)
        hg.addLayout(dec_hd, 0, 0)

        self.pre_kicker = _lbl("PREFILL", "heroKicker")
        self.pre_meta = _lbl("", "heroMeta")
        pre_hd = QHBoxLayout()
        pre_hd.setContentsMargins(0, 0, 0, 0)
        pre_hd.setSpacing(8)
        pre_hd.addWidget(self.pre_kicker)
        pre_hd.addWidget(self.pre_meta)
        pre_hd.addStretch(1)
        hg.addLayout(pre_hd, 0, 1)

        self.exp_kicker = _lbl("EXPERTS", "heroKicker")
        self.exp_meta = _lbl("", "heroMeta")
        exp_hd = QHBoxLayout()
        exp_hd.setContentsMargins(0, 0, 0, 0)
        exp_hd.setSpacing(8)
        exp_hd.addWidget(self.exp_kicker)
        exp_hd.addWidget(self.exp_meta)
        exp_hd.addStretch(1)
        hg.addLayout(exp_hd, 0, 2)

        # Row 1: Huge Hero Figures
        self.dec_val = _lbl("0.0", "heroValueHot")
        self.dec_unit = _lbl("tok/s", "heroUnit")
        self.dec_unit.setContentsMargins(0, 0, 0, 5)
        dec_num = QHBoxLayout()
        dec_num.setContentsMargins(0, 2, 0, 0)
        dec_num.setSpacing(8)
        dec_num.addWidget(self.dec_val, 0, Qt.AlignBottom)
        dec_num.addWidget(self.dec_unit, 0, Qt.AlignBottom)
        dec_num.addStretch(1)
        hg.addLayout(dec_num, 1, 0)

        self.pre_val = _lbl("-", "heroValue")
        self.pre_unit = _lbl("tok/s", "heroUnit")
        self.pre_unit.setContentsMargins(0, 0, 0, 5)
        pre_num = QHBoxLayout()
        pre_num.setContentsMargins(0, 2, 0, 0)
        pre_num.setSpacing(8)
        pre_num.addWidget(self.pre_val, 0, Qt.AlignBottom)
        pre_num.addWidget(self.pre_unit, 0, Qt.AlignBottom)
        pre_num.addStretch(1)
        hg.addLayout(pre_num, 1, 1)

        self.exp_val = _lbl("-", "heroValue")
        self.exp_unit = _lbl("VRAM", "heroUnit")
        self.exp_unit.setContentsMargins(0, 0, 0, 5)
        exp_num = QHBoxLayout()
        exp_num.setContentsMargins(0, 2, 0, 0)
        exp_num.setSpacing(8)
        exp_num.addWidget(self.exp_val, 0, Qt.AlignBottom)
        exp_num.addWidget(self.exp_unit, 0, Qt.AlignBottom)
        exp_num.addStretch(1)
        hg.addLayout(exp_num, 1, 2)

        # Row 2: Sublines / legend swatches
        self.dec_sub = _lbl("", "heroMeta")
        hg.addWidget(self.dec_sub, 2, 0)

        self.pre_sub = _lbl("", "heroMeta")
        hg.addWidget(self.pre_sub, 2, 1)

        exp_leg = QHBoxLayout()
        exp_leg.setContentsMargins(0, 0, 0, 0)
        exp_leg.setSpacing(6)
        self.exp_leg_vram_dot = HexSwatchWidget(theme_name=self._theme, color_role="tier_vram", hollow=False)
        self.exp_leg_vram = _lbl("VRAM -", "heroMeta")
        self.exp_leg_cpu_dot = HexSwatchWidget(theme_name=self._theme, color_role="tier_ram", hollow=True)
        self.exp_leg_cpu = _lbl("CPU/RAM -", "heroMeta")
        exp_leg.addWidget(self.exp_leg_vram_dot, 0, Qt.AlignVCenter)
        exp_leg.addWidget(self.exp_leg_vram)
        exp_leg.addSpacing(12)
        exp_leg.addWidget(self.exp_leg_cpu_dot, 0, Qt.AlignVCenter)
        exp_leg.addWidget(self.exp_leg_cpu)
        exp_leg.addStretch(1)
        hg.addLayout(exp_leg, 2, 2)

        # Row 3: Charts & Hex Map
        self.dec_chart = SparklineWidget(
            theme_name=self._theme,
            color_role="hero_hot",
            capacity=60,
            floor_max=100.0,
            show_tick=True,
            unit="tok/s",
        )
        self.dec_chart.setMinimumHeight(105)
        hg.addWidget(self.dec_chart, 3, 0)

        self.pre_chart = SparklineWidget(
            theme_name=self._theme,
            color_role="chart_secondary",
            capacity=60,
            floor_max=200.0,
            show_tick=True,
            unit="tok/s",
        )
        self.pre_chart.setMinimumHeight(105)
        hg.addWidget(self.pre_chart, 3, 1)

        exp_wrap = QVBoxLayout()
        exp_wrap.setContentsMargins(0, 4, 0, 0)
        exp_wrap.setSpacing(4)
        self.exp_hex = HexMapWidget(theme_name=self._theme, cols=18, rows=8)
        self.exp_hex.setMinimumHeight(105)
        self.exp_hex.set_idle_pattern(0.74)
        self.exp_caption = _lbl("", "heroCaption")
        exp_wrap.addWidget(self.exp_hex, 1)
        exp_wrap.addWidget(self.exp_caption)
        hg.addLayout(exp_wrap, 3, 2)

        root.addWidget(hero, 5)

        # ==================== 2. PANEL TABS ====================
        tab_row = QHBoxLayout()
        tab_row.setContentsMargins(0, 4, 0, 0)
        tab_row.setSpacing(4)
        self.panel_tabs: list[QPushButton] = []
        for idx in range(5):
            btn = QPushButton("")
            btn.setObjectName("panelTabBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self.select_panel_tab(i))
            self.panel_tabs.append(btn)
            tab_row.addWidget(btn)
        tab_row.addStretch(1)
        root.addLayout(tab_row)
        root.addWidget(_rule())

        # ==================== 3. PANEL BODY ====================
        self.panel_stack = QStackedWidget()
        self.panel_stack.addWidget(self._build_requests_pane())  # 0
        self.panel_stack.addWidget(self._build_stats_pane())     # 1
        self.panel_stack.addWidget(self._build_slots_pane())     # 2 (default!)
        self.panel_stack.addWidget(self._build_hardware_pane())  # 3
        self.panel_stack.addWidget(log_widget)                   # 4
        root.addWidget(self.panel_stack, 5)

        self.select_panel_tab(2)  # Slots active by default, matching Basalt screenshot!

    # ---- Panel 0: Requests ----
    def _build_requests_pane(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 10, 0, 0)
        lay.setSpacing(6)

        self.req_empty = _lbl("", "heroMeta")
        lay.addWidget(self.req_empty)

        self.req_table = QTableWidget(0, 7)
        self.req_table.setObjectName("consoleTable")
        self.req_table.setShowGrid(False)
        self.req_table.verticalHeader().setVisible(False)
        self.req_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.req_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.req_table.setFocusPolicy(Qt.NoFocus)
        hdr = self.req_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in range(2, 7):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        lay.addWidget(self.req_table, 1)
        return page

    # ---- Panel 1: Stats ----
    def _build_stats_pane(self) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 12, 0, 0)
        grid.setHorizontalSpacing(36)
        grid.setColumnStretch(0, 14)
        grid.setColumnStretch(1, 10)
        grid.setColumnStretch(2, 10)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(6)
        self.stats_chart_title = _lbl("DECODE", "slotSecKicker")
        self.stats_chart = SparklineWidget(
            theme_name=self._theme,
            color_role="hero_hot",
            capacity=60,
            floor_max=100.0,
            show_tick=True,
            show_baseline_ticks=True,
            unit="tok/s",
        )
        left.addWidget(self.stats_chart_title)
        left.addWidget(self.stats_chart, 1)
        grid.addLayout(left, 0, 0)

        mid = QVBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(8)
        self.stats_sess_title = _lbl("SESSION TOTALS", "slotSecKicker")
        self.stats_sess_kv = MetricKVList(
            [
                ("reqs", "Requests"),
                ("in_tok", "Prompt tokens"),
                ("out_tok", "Output tokens"),
                ("reused", "Reused prefix"),
            ]
        )
        mid.addWidget(self.stats_sess_title)
        mid.addWidget(self.stats_sess_kv)
        mid.addStretch(1)
        grid.addLayout(mid, 0, 1)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(8)
        self.stats_perf_title = _lbl("THROUGHPUT & CACHE", "slotSecKicker")
        self.stats_perf_kv = MetricKVList(
            [
                ("avg_dec", "Mean decode"),
                ("peak_dec", "Peak decode"),
                ("draft_acc", "Draft accept"),
                ("parked", "Parked convs"),
            ]
        )
        right.addWidget(self.stats_perf_title)
        right.addWidget(self.stats_perf_kv)
        right.addStretch(1)
        grid.addLayout(right, 0, 2)
        return page

    # ---- Panel 2: Slots (1:1 Basalt dense 4-column telemetry card + bottom 60s strip) ----
    def _build_slots_pane(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 10, 0, 0)
        lay.setSpacing(8)

        # Slot header row
        sh = QFrame()
        sh.setObjectName("slotHeaderBar")
        shl = QHBoxLayout(sh)
        shl.setContentsMargins(0, 0, 0, 6)
        shl.setSpacing(8)
        self.slot_title = _lbl("Slot 1", "slotTitle")
        self.slot_api = _lbl("OpenAI · Anthropic", "slotApiHot")
        self.slot_state_lbl = _lbl("stopped", "slotApiDim")
        shl.addWidget(self.slot_title)
        shl.addWidget(self.slot_api)
        shl.addWidget(_lbl("·", "slotApiDim"))
        shl.addWidget(self.slot_state_lbl)
        shl.addStretch(1)
        lay.addWidget(sh)

        # 4 dense aligned telemetry columns
        cols = QGridLayout()
        cols.setContentsMargins(0, 2, 0, 2)
        cols.setHorizontalSpacing(26)
        cols.setVerticalSpacing(6)
        for c in range(4):
            cols.setColumnStretch(c, 1)

        # Row 0: Section kickers
        self.sk_req = _lbl("CURRENT REQUEST", "slotSecKicker")
        self.sk_ctx = _lbl("CONTEXT", "slotSecKicker")
        self.sk_dft = _lbl("DRAFTS", "slotSecKicker")
        self.sk_exp = _lbl("EXPERT ACCESS", "slotSecKicker")
        cols.addWidget(self.sk_req, 0, 0)
        cols.addWidget(self.sk_ctx, 0, 1)
        cols.addWidget(self.sk_dft, 0, 2)
        cols.addWidget(self.sk_exp, 0, 3)

        # Row 1: Headline numbers
        req_fig = QHBoxLayout()
        req_fig.setContentsMargins(0, 0, 0, 0)
        req_fig.setSpacing(5)
        self.slot_rate_val = _lbl("-", "slotBigHot")
        self.slot_rate_unit = _lbl("tok/s", "heroMeta")
        req_fig.addWidget(self.slot_rate_val, 0, Qt.AlignBottom)
        req_fig.addWidget(self.slot_rate_unit, 0, Qt.AlignBottom)
        req_fig.addStretch(1)
        cols.addLayout(req_fig, 1, 0)

        self.slot_ctx_big = _lbl("0 / 32K · 0%", "slotMedVal")
        cols.addWidget(self.slot_ctx_big, 1, 1, Qt.AlignVCenter)

        self.slot_dft_big = _lbl("-", "slotMedVal")
        cols.addWidget(self.slot_dft_big, 1, 2, Qt.AlignVCenter)

        self.slot_exp_big = _lbl("-", "slotMedVal")
        cols.addWidget(self.slot_exp_big, 1, 3, Qt.AlignVCenter)

        # Row 2: Visual micro-graphics (Spacer | Context SegmentedBar | Draft Histogram | Mini Hex Cluster)
        cols.addWidget(QWidget(), 2, 0)

        ctx_bar_wrap = QVBoxLayout()
        ctx_bar_wrap.setContentsMargins(0, 10, 0, 10)
        self.slot_ctx_bar = SegmentedBarWidget(theme_name=self._theme, height_px=6)
        ctx_bar_wrap.addWidget(self.slot_ctx_bar)
        cols.addLayout(ctx_bar_wrap, 2, 1)

        self.slot_dft_hist = MiniHistogramWidget(theme_name=self._theme, bars=10)
        cols.addWidget(self.slot_dft_hist, 2, 2)

        self.slot_exp_mini = HexMapWidget(theme_name=self._theme, cols=12, rows=3, compact=True, align_left=True)
        self.slot_exp_mini.setFixedHeight(28)
        self.slot_exp_mini.set_idle_pattern(0.75)
        cols.addWidget(self.slot_exp_mini, 2, 3)

        # Row 3: Dense KV rows (4 rows each, aligned horizontally!)
        self.slot_req_kv = MetricKVList(
            [
                ("out", "Output"),
                ("prompt", "Prompt"),
                ("ttft", "TTFT"),
                ("elapsed", "Elapsed"),
            ]
        )
        self.slot_ctx_kv = MetricKVList(
            [
                ("hit", "Cache hit"),
                ("prefix", "Prefix cache"),
                ("read", "Prompt read"),
                ("read_t", "Read time"),
            ]
        )
        self.slot_dft_kv = MetricKVList(
            [
                ("avg_win", "Avg window"),
                ("drafts", "Drafts"),
                ("tok_step", "Tok / step"),
                ("rej", "Rejected"),
            ]
        )
        self.slot_exp_kv = MetricKVList(
            [
                ("vram", "GPU VRAM"),
                ("ram", "System RAM"),
                ("ranked", "Ranked pairs"),
                ("layers", "Layers / Exp"),
            ]
        )
        cols.addWidget(self.slot_req_kv, 3, 0)
        cols.addWidget(self.slot_ctx_kv, 3, 1)
        cols.addWidget(self.slot_dft_kv, 3, 2)
        cols.addWidget(self.slot_exp_kv, 3, 3)
        lay.addLayout(cols)

        # Bottom 60s decode strip (separated by hairline)
        lay.addWidget(_rule())
        strip_hd = QHBoxLayout()
        strip_hd.setContentsMargins(0, 2, 0, 0)
        self.slot_strip_left = _lbl("", "heroMeta")
        self.slot_strip_right = _lbl("", "heroMeta")
        strip_hd.addWidget(self.slot_strip_left)
        strip_hd.addStretch(1)
        strip_hd.addWidget(self.slot_strip_right)
        lay.addLayout(strip_hd)

        self.slot_strip_chart = SparklineWidget(
            theme_name=self._theme,
            color_role="hero_hot",
            capacity=60,
            floor_max=100.0,
            show_tick=False,
            show_baseline_ticks=True,
            unit="tok/s",
        )
        self.slot_strip_chart.setMinimumHeight(44)
        lay.addWidget(self.slot_strip_chart, 1)
        return page

    # ---- Panel 3: Hardware ----
    def _build_hardware_pane(self) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 12, 0, 0)
        grid.setHorizontalSpacing(40)
        grid.setColumnStretch(0, 12)
        grid.setColumnStretch(1, 10)

        # Left: GPU
        gpu_col = QVBoxLayout()
        gpu_col.setContentsMargins(0, 0, 0, 0)
        gpu_col.setSpacing(8)
        gh = QHBoxLayout()
        gh.setContentsMargins(0, 0, 0, 0)
        self.hw_gpu_title = _lbl("GPU ACCELERATOR", "slotSecKicker")
        self.hw_gpu_name = _lbl("-", "slotTitle")
        gh.addWidget(self.hw_gpu_title)
        gh.addStretch(1)
        gh.addWidget(self.hw_gpu_name)
        gpu_col.addLayout(gh)

        self.hw_vram_bar = SegmentedBarWidget(theme_name=self._theme, height_px=6)
        gpu_col.addWidget(self.hw_vram_bar)

        self.hw_gpu_kv = MetricKVList(
            [
                ("vram", "VRAM"),
                ("util", "GPU Util"),
                ("temp", "Temp"),
                ("power", "Power"),
            ]
        )
        gpu_col.addWidget(self.hw_gpu_kv)

        self.hw_gpu_chart = SparklineWidget(
            theme_name=self._theme,
            color_role="hero_hot",
            capacity=60,
            floor_max=100.0,
            show_tick=True,
            unit="%",
        )
        self.hw_gpu_chart.setMinimumHeight(56)
        gpu_col.addWidget(self.hw_gpu_chart, 1)
        grid.addLayout(gpu_col, 0, 0)

        # Right: Host System
        sys_col = QVBoxLayout()
        sys_col.setContentsMargins(0, 0, 0, 0)
        sys_col.setSpacing(8)
        self.hw_sys_title = _lbl("HOST SYSTEM", "slotSecKicker")
        sys_col.addWidget(self.hw_sys_title)

        self.hw_ram_bar = SegmentedBarWidget(theme_name=self._theme, height_px=6)
        sys_col.addWidget(self.hw_ram_bar)

        self.hw_sys_kv = MetricKVList(
            [
                ("cpu", "CPU Load"),
                ("ram", "RAM Used"),
                ("cores", "Cores / Threads"),
                ("state", "Engine"),
            ]
        )
        sys_col.addWidget(self.hw_sys_kv)

        self.hw_cpu_chart = SparklineWidget(
            theme_name=self._theme,
            color_role="chart_secondary",
            capacity=60,
            floor_max=100.0,
            show_tick=True,
            unit="%",
        )
        self.hw_cpu_chart.setMinimumHeight(56)
        sys_col.addWidget(self.hw_cpu_chart, 1)
        grid.addLayout(sys_col, 0, 1)
        return page

    # ==================== PUBLIC API ====================
    def select_panel_tab(self, idx: int) -> None:
        idx = max(0, min(len(self.panel_tabs) - 1, idx))
        self.panel_stack.setCurrentIndex(idx)
        for i, b in enumerate(self.panel_tabs):
            b.setChecked(i == idx)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        t = palette(theme_name)
        for w in (
            self.dec_chart,
            self.pre_chart,
            self.exp_hex,
            self.exp_leg_vram_dot,
            self.exp_leg_cpu_dot,
            self.stats_chart,
            self.slot_ctx_bar,
            self.slot_dft_hist,
            self.slot_exp_mini,
            self.slot_strip_chart,
            self.hw_vram_bar,
            self.hw_gpu_chart,
            self.hw_ram_bar,
            self.hw_cpu_chart,
        ):
            w.set_theme(theme_name)

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.dec_kicker.setText(tr("hero.decode", lang))
        self.dec_meta.setText(tr("hero.decode_meta", lang))
        self.pre_kicker.setText(tr("hero.prefill", lang))
        self.pre_meta.setText(tr("hero.prefill_meta", lang))
        self.exp_kicker.setText(tr("hero.experts", lang))
        self.exp_meta.setText(tr("hero.experts_meta", lang))

        self.slot_title.setText(tr("slot.named", lang, n=1))
        self.sk_req.setText(tr("slot.sec_req", lang))
        self.sk_ctx.setText(tr("slot.sec_ctx", lang))
        self.sk_dft.setText(tr("slot.sec_draft", lang))
        self.sk_exp.setText(tr("slot.sec_exp", lang))

        for k, key in (
            ("out", "slot.kv_out"),
            ("prompt", "slot.kv_prompt"),
            ("ttft", "slot.kv_ttft"),
            ("elapsed", "slot.kv_elapsed"),
        ):
            self.slot_req_kv.set_label(k, tr(key, lang))
        for k, key in (
            ("hit", "slot.kv_hit"),
            ("prefix", "slot.kv_prefix"),
            ("read", "slot.kv_read"),
            ("read_t", "slot.kv_read_t"),
        ):
            self.slot_ctx_kv.set_label(k, tr(key, lang))
        for k, key in (
            ("avg_win", "slot.kv_avg_win"),
            ("drafts", "slot.kv_drafts"),
            ("tok_step", "slot.kv_tok_step"),
            ("rej", "slot.kv_rej"),
        ):
            self.slot_dft_kv.set_label(k, tr(key, lang))
        for k, key in (
            ("vram", "slot.kv_vram"),
            ("ram", "slot.kv_ram"),
            ("ranked", "slot.kv_ranked"),
            ("layers", "slot.kv_layers"),
        ):
            self.slot_exp_kv.set_label(k, tr(key, lang))

        self.req_empty.setText(tr("req.empty", lang))
        self.req_table.setHorizontalHeaderLabels(
            [
                tr("req.col_time", lang),
                tr("req.col_ep", lang),
                tr("req.col_prompt", lang),
                tr("req.col_cached", lang),
                tr("req.col_out", lang),
                tr("req.col_rate", lang),
                tr("req.col_dur", lang),
            ]
        )

        self.stats_chart_title.setText(tr("hero.decode", lang))
        self.stats_sess_title.setText(tr("stats.session", lang))
        self.stats_perf_title.setText(tr("stats.perf", lang))
        for k, key in (
            ("reqs", "stats.kv_reqs"),
            ("in_tok", "stats.kv_in"),
            ("out_tok", "stats.kv_out"),
            ("reused", "stats.kv_reused"),
        ):
            self.stats_sess_kv.set_label(k, tr(key, lang))
        for k, key in (
            ("avg_dec", "stats.kv_avg_dec"),
            ("peak_dec", "stats.kv_peak_dec"),
            ("draft_acc", "stats.kv_draft_acc"),
            ("parked", "stats.kv_parked"),
        ):
            self.stats_perf_kv.set_label(k, tr(key, lang))

        self.hw_gpu_title.setText(tr("hw.gpu_sec", lang))
        self.hw_sys_title.setText(tr("hw.sys_sec", lang))
        for k, key in (
            ("vram", "hw.kv_vram"),
            ("util", "hw.kv_util"),
            ("temp", "hw.kv_temp"),
            ("power", "hw.kv_power"),
        ):
            self.hw_gpu_kv.set_label(k, tr(key, lang))
        for k, key in (
            ("cpu", "hw.kv_cpu"),
            ("ram", "hw.kv_ram"),
            ("cores", "hw.kv_cores"),
            ("state", "hw.kv_state"),
        ):
            self.hw_sys_kv.set_label(k, tr(key, lang))

        self._refresh_tab_badges()
        if self._last_snapshot is not None:
            self.apply_snapshot(self._last_snapshot, self._last_state, self._max_ctx_cfg)
        else:
            self.set_stopped_state(self._max_ctx_cfg)

    def set_log_counts(self, total_lines: int, warn_lines: int) -> None:
        self._log_count = total_lines
        self._warn_count = warn_lines
        self._refresh_tab_badges()

    def _refresh_tab_badges(self) -> None:
        lang = self._lang
        req_t = f"{tr('ctab.requests', lang)}  {self._req_count}" if self._req_count else tr("ctab.requests", lang)
        stat_t = tr("ctab.stats", lang)
        if lang == "ru":
            slot_t = f"{tr('ctab.slots', lang)}  {self._slots_busy} из {self._slots_total}"
        else:
            slot_t = f"{tr('ctab.slots', lang)}  {self._slots_busy}/{self._slots_total}"
        hw_t = f"{tr('ctab.hardware', lang)}  {self._gpu_count} GPU" if self._gpu_count else tr("ctab.hardware", lang)
        if self._warn_count:
            w_sfx = f"{self._warn_count} пред." if lang == "ru" else f"{self._warn_count} warn"
            log_t = f"{tr('ctab.logs', lang)}  {w_sfx}"
        elif self._log_count:
            log_t = f"{tr('ctab.logs', lang)}  {self._log_count}"
        else:
            log_t = tr("ctab.logs", lang)

        for btn, txt in zip(self.panel_tabs, (req_t, stat_t, slot_t, hw_t, log_t)):
            if btn.text() != txt:
                btn.setText(txt)

    def set_stopped_state(self, max_ctx: int = 32768) -> None:
        self._last_state = "stopped"
        self._max_ctx_cfg = max(1, int(max_ctx or 32768))
        self._slots_busy = 0
        self._slots_total = 1
        self.dec_val.setText("-")
        self.dec_sub.setText(tr("hero.decode_sub_stopped", self._lang))
        self.pre_val.setText("-")
        self.pre_sub.setText(tr("hero.prefill_sub_empty", self._lang))
        self.exp_val.setText("-")
        self.exp_leg_vram.setText(tr("hero.experts_leg_vram", self._lang, pct="-"))
        self.exp_leg_cpu.setText(tr("hero.experts_leg_cpu", self._lang, pct="-"))
        self.exp_caption.setText(tr("hero.experts_cap", self._lang, n=16))
        self.exp_hex.set_idle_pattern(0.68)
        self.slot_state_lbl.setText(tr("status.stopped", self._lang).lower())
        self.slot_rate_val.setText("-")
        self.slot_ctx_big.setText(f"0 / {fmt_compact(self._max_ctx_cfg)} · 0%")
        self.slot_ctx_bar.set_segments([])
        self.slot_dft_big.setText("-")
        self.slot_exp_big.setText("-")
        self.slot_strip_left.setText(
            tr("slot.strip_hdr", self._lang, max=fmt_tick(self.slot_strip_chart.current_max()))
        )
        self.slot_strip_right.setText("")
        self.hw_sys_kv.set_value("state", tr("status.stopped", self._lang), "kvValDim")
        self._refresh_tab_badges()

    def apply_snapshot(self, snap: dict[str, Any], server_state: str, max_ctx_cfg: int = 32768) -> tuple[str, str]:
        """Update all console widgets from a background snapshot. Returns (footer_ticker, footer_totals)."""
        self._last_snapshot = snap
        self._last_state = server_state
        self._max_ctx_cfg = max(1, int(max_ctx_cfg or 32768))
        self._pulse += 0.55

        metrics = snap.get("metrics") or {}
        if snap.get("expert_heat") is not None:
            self._last_expert_heat = snap["expert_heat"]
        local_hw = snap.get("local_hw") or {}
        lang = self._lang

        # ---------- 1. Hardware (prefer Strata metrics hardware, fallback to local nvidia-smi + psutil) ----------
        hw_now = metrics.get("hardware") or {}
        hw_stat = metrics.get("hardware_static") or {}
        gpus = local_hw.get("gpus") or []

        gpu_name = hw_stat.get("gpu_name") or (gpus[0]["name"] if gpus else "")
        vram_used_mib = (
            (hw_now["gpu_mem_used"] / (1024 ** 2))
            if isinstance(hw_now.get("gpu_mem_used"), (int, float))
            else (gpus[0]["mem_used_mib"] if gpus else None)
        )
        vram_total_mib = (
            (hw_now["gpu_mem_total"] / (1024 ** 2))
            if isinstance(hw_now.get("gpu_mem_total"), (int, float))
            else (gpus[0]["mem_total_mib"] if gpus else None)
        )
        gpu_util = (
            hw_now.get("gpu_util")
            if isinstance(hw_now.get("gpu_util"), (int, float))
            else (gpus[0]["util_pct"] if gpus else None)
        )
        gpu_temp = (
            hw_now.get("gpu_temp")
            if isinstance(hw_now.get("gpu_temp"), (int, float))
            else (gpus[0]["temp_c"] if gpus else None)
        )
        gpu_power = (
            hw_now.get("gpu_power")
            if isinstance(hw_now.get("gpu_power"), (int, float))
            else (gpus[0]["power_w"] if gpus else None)
        )
        self._gpu_count = len(gpus) if gpus else (1 if gpu_name else 0)

        if gpu_name:
            self.hw_gpu_name.setText(str(gpu_name))
            if vram_used_mib is not None and vram_total_mib and vram_total_mib > 0:
                v_frac = max(0.0, min(1.0, vram_used_mib / vram_total_mib))
                self.hw_vram_bar.set_segments(
                    [(v_frac, "hero_hot", f"VRAM {vram_used_mib / 1024:.1f} / {vram_total_mib / 1024:.1f} GiB")]
                )
                self.hw_gpu_kv.set_value(
                    "vram",
                    f"{vram_used_mib / 1024:.1f} / {vram_total_mib / 1024:.1f} GiB ({int(round(v_frac * 100))}%)",
                    "kvValHot" if v_frac > 0.90 else "kvVal",
                )
            else:
                self.hw_gpu_kv.set_value("vram", "-")
            self.hw_gpu_kv.set_value("util", f"{gpu_util:.0f}%" if gpu_util is not None else "-")
            self.hw_gpu_kv.set_value(
                "temp",
                f"{gpu_temp:.0f} °C" if gpu_temp is not None else "-",
                "kvValWarn" if (gpu_temp is not None and gpu_temp >= 80) else "kvVal",
            )
            self.hw_gpu_kv.set_value("power", f"{gpu_power:.0f} W" if gpu_power is not None else "-")
            self._gpu_hist.append(float(gpu_util) if gpu_util is not None else None)
            self._gpu_hist = self._gpu_hist[-60:]
            self.hw_gpu_chart.set_series(self._gpu_hist, shown_hint=100.0)
        else:
            self.hw_gpu_name.setText(tr("hw.no_gpu", lang))
            self.hw_vram_bar.set_segments([])

        ram_used = hw_now.get("ram_used") or local_hw.get("ram_used") or 0
        ram_total = hw_now.get("ram_total") or local_hw.get("ram_total") or 0
        cpu_pct = local_hw.get("cpu_pct")
        if ram_total > 0:
            r_frac = max(0.0, min(1.0, ram_used / ram_total))
            self.hw_ram_bar.set_segments(
                [(r_frac, "chart_secondary", f"RAM {ram_used / 1024**3:.1f} / {ram_total / 1024**3:.1f} GiB")]
            )
            self.hw_sys_kv.set_value(
                "ram",
                f"{ram_used / 1024**3:.1f} / {ram_total / 1024**3:.1f} GiB ({int(round(r_frac * 100))}%)",
            )
        self.hw_sys_kv.set_value("cpu", f"{cpu_pct:.0f}%" if cpu_pct is not None else "-")
        cores = local_hw.get("cpu_cores") or 0
        threads = local_hw.get("cpu_threads") or 0
        self.hw_sys_kv.set_value("cores", f"{cores}C / {threads}T" if cores else "-")
        st_map = {
            "stopped": "остановлен" if lang == "ru" else "stopped",
            "loading": "загрузка" if lang == "ru" else "loading",
            "running": "live",
            "error": "ошибка" if lang == "ru" else "error",
        }
        st_lbl = st_map.get(server_state, server_state)
        self.hw_sys_kv.set_value("state", st_lbl, "kvValOk" if server_state == "running" else "kvValDim")
        self._cpu_hist.append(float(cpu_pct) if cpu_pct is not None else None)
        self._cpu_hist = self._cpu_hist[-60:]
        self.hw_cpu_chart.set_series(self._cpu_hist, shown_hint=100.0)

        # ---------- 2. Live Inference Telemetry (if server answered /metrics) ----------
        now_s = datetime.datetime.now().strftime("%H:%M:%S")
        if not metrics:
            vram_txt = (
                f" | VRAM {vram_used_mib / 1024:.1f}/{vram_total_mib / 1024:.1f} GiB"
                if (vram_used_mib is not None and vram_total_mib)
                else ""
            )
            self._refresh_tab_badges()
            return f"{now_s}  {st_lbl.lower()}{vram_txt}", ""

        engine = metrics.get("engine") or {}
        live = metrics.get("live") or {}
        reqs = metrics.get("requests") or []
        totals = metrics.get("totals") or {}
        conv_cache = metrics.get("conversation_cache") or {}

        live_state = str(live.get("state") or "idle")
        is_busy = live_state in ("generating", "reading")
        self._slots_total = max(1, int(live.get("parallel") or 1))
        self._slots_busy = int(live.get("running") or (1 if is_busy else 0))

        # Decode hero KPI + 60s history
        live_tok_s = live.get("tok_s")
        last_req = reqs[0] if reqs else None
        last_dec = (last_req or {}).get("decode_tok_s") or (last_req or {}).get("predicted_per_second")
        shown_dec = live_tok_s if isinstance(live_tok_s, (int, float)) else last_dec
        if isinstance(live_tok_s, (int, float)):
            self._decode_hist.append(float(live_tok_s))
            self._peak_decode = max(self._peak_decode, float(live_tok_s))
        else:
            self._decode_hist.append(0.0 if server_state == "running" else None)
        self._decode_hist = self._decode_hist[-60:]

        if isinstance(shown_dec, (int, float)):
            self._peak_decode = max(self._peak_decode, float(shown_dec))
            self.dec_val.setText(f"{shown_dec:.1f}")
        else:
            self.dec_val.setText("0.0")
        self.dec_sub.setText(tr("hero.decode_sub_idle", lang, total=self._slots_total, busy=self._slots_busy))
        self.dec_chart.set_series(self._decode_hist, shown_hint=float(shown_dec or 0.0))
        self.stats_chart.set_series(self._decode_hist, shown_hint=float(shown_dec or 0.0))
        self.slot_strip_chart.set_series(self._decode_hist, shown_hint=float(shown_dec or 0.0))

        # Prefill hero KPI + sparkline
        pre_rate = live.get("prefill_tok_s_mean")
        last_ptok = (last_req or {}).get("prompt_tokens")
        last_reused = (last_req or {}).get("reused") or 0
        last_pms = (last_req or {}).get("prompt_ms")
        if pre_rate is None and last_ptok and last_pms and last_pms > 0:
            read_n = max(1, int(last_ptok) - int(last_reused))
            pre_rate = read_n / (float(last_pms) / 1000.0)
        if isinstance(pre_rate, (int, float)) and pre_rate > 0:
            self.pre_val.setText(fmt_spaced_int(pre_rate))
            self._prefill_hist.append(float(pre_rate))
        else:
            self.pre_val.setText("-")
            self._prefill_hist.append(None)
        self._prefill_hist = self._prefill_hist[-60:]
        self.pre_chart.set_series(self._prefill_hist, shown_hint=float(pre_rate or 0.0))

        if last_ptok:
            hit_pct = int(round(100.0 * int(last_reused) / max(1, int(last_ptok))))
            sec_s = f"{float(last_pms) / 1000.0:.2f}" if isinstance(last_pms, (int, float)) else "0.00"
            self.pre_sub.setText(
                tr("hero.prefill_sub", lang, prompt=fmt_spaced_int(last_ptok), sec=sec_s, hit=hit_pct)
            )
        else:
            self.pre_sub.setText(tr("hero.prefill_sub_empty", lang))

        # Experts / VRAM residency hero + Hex Honeycomb Map
        eh = self._last_expert_heat
        vram_pct_val: float | None = None
        if isinstance(vram_used_mib, (int, float)) and isinstance(vram_total_mib, (int, float)) and vram_total_mib > 0:
            vram_pct_val = max(0.0, min(100.0, 100.0 * vram_used_mib / vram_total_mib))
        if isinstance(eh, dict) and eh.get("layers") and eh.get("experts") and eh.get("ranked"):
            tot_pairs = max(1, int(eh["layers"]) * int(eh["experts"]))
            exp_ratio = min(1.0, int(eh["ranked"]) / float(tot_pairs))
        else:
            exp_ratio = (vram_pct_val / 100.0) if vram_pct_val is not None else 0.72

        shown_vram_pct = exp_ratio * 100.0
        self.exp_val.setText(f"{shown_vram_pct:.1f}%")
        self.exp_leg_vram.setText(tr("hero.experts_leg_vram", lang, pct=f"{shown_vram_pct:.1f}"))
        self.exp_leg_cpu.setText(tr("hero.experts_leg_cpu", lang, pct=f"{max(0.0, 100.0 - shown_vram_pct):.1f}"))

        act_lvl = min(1.0, float(live_tok_s or 0.0) / max(80.0, self._peak_decode or 120.0)) if is_busy else 0.0
        tiers, heats, tips, per_cell = build_expert_hex_grid(
            eh,
            vram_ratio=exp_ratio,
            is_active=is_busy,
            activity_level=act_lvl,
            cols=18,
            rows=8,
            pulse_phase=self._pulse,
        )
        self.exp_hex.set_grid(18, 8, tiers, heats, tips)
        self.exp_caption.setText(tr("hero.experts_cap", lang, n=per_cell))

        # Mini hex inside Slot 1
        m_tiers, m_heats, _, _ = build_expert_hex_grid(
            eh,
            vram_ratio=exp_ratio,
            is_active=is_busy,
            activity_level=act_lvl,
            cols=12,
            rows=3,
            pulse_phase=self._pulse,
        )
        self.slot_exp_mini.set_grid(12, 3, m_tiers, m_heats)

        # ---------- 3. Slot 1 Dense 4-Column Telemetry ----------
        self.slot_state_lbl.setText(live_state)
        self.slot_rate_val.setText(f"{shown_dec:.1f}" if isinstance(shown_dec, (int, float)) else "-")

        out_tok = live.get("generated") if is_busy else (last_req or {}).get("output_tokens")
        max_tok = live.get("max_tokens") if is_busy else None
        p_tok = live.get("prompt_tokens") if is_busy else last_ptok
        reused_tok = live.get("reused") if is_busy else last_reused
        elapsed_s = live.get("elapsed_s") if is_busy else (last_req or {}).get("elapsed_s")
        ttft_s = (last_req or {}).get("first_token_s")

        out_str = fmt_spaced_int(out_tok) if out_tok is not None else "-"
        if out_tok is not None and max_tok:
            out_str = f"{fmt_spaced_int(out_tok)} / {fmt_compact(max_tok)}"
        self.slot_req_kv.set_value("out", out_str)
        self.slot_req_kv.set_value("prompt", f"{fmt_spaced_int(p_tok)} tok" if p_tok else "-")
        self.slot_req_kv.set_value("ttft", fmt_dur(ttft_s) if ttft_s is not None else "-")
        self.slot_req_kv.set_value("elapsed", fmt_dur(elapsed_s) if elapsed_s is not None else "-")

        # Context column
        n_ctx = max(1, int(engine.get("max_context") or self._max_ctx_cfg))
        ctx_used = int(p_tok or 0) + int(out_tok or 0)
        ctx_pct = min(100, int(round(100.0 * ctx_used / n_ctx)))
        self.slot_ctx_big.setText(f"{fmt_compact(ctx_used)} / {fmt_compact(n_ctx)} · {ctx_pct}%")
        reused_f = min(1.0, int(reused_tok or 0) / float(n_ctx))
        fresh_f = min(1.0 - reused_f, max(0, int(p_tok or 0) - int(reused_tok or 0)) / float(n_ctx))
        out_f = min(1.0 - reused_f - fresh_f, int(out_tok or 0) / float(n_ctx))
        self.slot_ctx_bar.set_segments(
            [
                (reused_f, "bright", f"Cached {fmt_compact(reused_tok or 0)}"),
                (fresh_f, "hero_hot", f"Prompt {fmt_compact(max(0, int(p_tok or 0) - int(reused_tok or 0)))}"),
                (out_f, "tier_vram", f"Output {fmt_compact(out_tok or 0)}"),
            ]
        )
        p_hit = int(round(100.0 * int(reused_tok or 0) / max(1, int(p_tok or 1)))) if p_tok else None
        self.slot_ctx_kv.set_value("hit", f"{p_hit}%" if p_hit is not None else "-", "kvValOk" if (p_hit or 0) >= 80 else "kvVal")
        self.slot_ctx_kv.set_value("prefix", fmt_compact(reused_tok) if reused_tok else "-")
        self.slot_ctx_kv.set_value("read", fmt_spaced_int(max(0, int(p_tok or 0) - int(reused_tok or 0))) if p_tok else "-")
        self.slot_ctx_kv.set_value("read_t", f"{float(last_pms) / 1000.0:.2f} s" if isinstance(last_pms, (int, float)) else "-")

        # Drafts column
        d_off = int(totals.get("drafts_offered") or 0)
        d_acc = int(totals.get("drafts_accepted") or 0)
        d_rej = max(0, d_off - d_acc)
        if d_off > 0:
            acc_pct = int(round(100.0 * d_acc / d_off))
            self.slot_dft_big.setText(tr("slot.accepted_pct", lang, pct=acc_pct))
            acc_frac = d_acc / float(d_off)
            self._draft_bars.append(acc_frac)
            self._draft_bars = self._draft_bars[-10:]
            self.slot_dft_hist.set_values(self._draft_bars, highlight_last=is_busy)
            tok_step = 1.0 + acc_frac * 3.0
            self.slot_dft_kv.set_value("avg_win", f"{min(8.0, 1.0 + acc_frac * 4.0):.1f}")
            self.slot_dft_kv.set_value("drafts", f"{fmt_spaced_int(d_acc)} / {fmt_spaced_int(d_off)}")
            self.slot_dft_kv.set_value("tok_step", f"{tok_step:.2f}")
            self.slot_dft_kv.set_value("rej", fmt_spaced_int(d_rej))
            self.slot_strip_right.setText(tr("slot.strip_right", lang, n=f"{tok_step:.2f}"))
        else:
            self.slot_dft_big.setText("-")
            self.slot_dft_hist.set_values([0.0] * 10)
            for k in ("avg_win", "drafts", "tok_step", "rej"):
                self.slot_dft_kv.set_value(k, "-")
            self.slot_strip_right.setText("")

        # Expert access column
        self.slot_exp_big.setText(tr("slot.in_vram_pct", lang, pct=f"{shown_vram_pct:.1f}"))
        self.slot_exp_kv.set_value(
            "vram",
            f"{vram_used_mib / 1024:.1f} GiB" if isinstance(vram_used_mib, (int, float)) else "-",
        )
        self.slot_exp_kv.set_value("ram", f"{ram_used / 1024**3:.1f} GiB" if ram_used else "-")
        if isinstance(eh, dict) and eh.get("layers") and eh.get("experts"):
            self.slot_exp_kv.set_value("ranked", fmt_spaced_int(eh.get("ranked")))
            self.slot_exp_kv.set_value("layers", f"{eh['layers']} × {eh['experts']}")
        else:
            self.slot_exp_kv.set_value("ranked", "-")
            self.slot_exp_kv.set_value("layers", "-")

        self.slot_strip_left.setText(
            tr("slot.strip_hdr", lang, max=fmt_tick(self.slot_strip_chart.current_max()))
        )

        # ---------- 4. Requests Table & Session Stats ----------
        self._req_count = int(totals.get("requests") or len(reqs))
        self.req_empty.setVisible(len(reqs) == 0)
        self.req_table.setUpdatesEnabled(False)
        self.req_table.setRowCount(len(reqs))
        t = palette(self._theme)
        hot_col = QColor(t["hero_hot"])
        dim_col = QColor(t["muted"])
        for row_idx, r in enumerate(reqs):
            ts_val = r.get("at") or r.get("started_at")
            t_str = datetime.datetime.fromtimestamp(ts_val).strftime("%H:%M:%S") if isinstance(ts_val, (int, float)) else "-"
            ep_str = str(r.get("path") or r.get("api") or "/v1/chat/completions")
            pt = r.get("prompt_tokens")
            rc = r.get("reused") or 0
            ot = r.get("output_tokens")
            rt = r.get("decode_tok_s") or r.get("predicted_per_second")
            dur_s = r.get("elapsed_s") or ((r.get("decode_ms") or 0) / 1000.0 if r.get("decode_ms") else None)
            cells = (
                t_str,
                ep_str,
                fmt_spaced_int(pt) if pt is not None else "-",
                fmt_spaced_int(rc) if rc else "-",
                fmt_spaced_int(ot) if ot is not None else "-",
                f"{rt:.1f} t/s" if isinstance(rt, (int, float)) else "-",
                fmt_dur(dur_s),
            )
            for c_idx, txt in enumerate(cells):
                item = QTableWidgetItem(txt)
                if c_idx >= 2:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c_idx == 5 and isinstance(rt, (int, float)):
                    item.setForeground(hot_col)
                elif c_idx in (0, 3):
                    item.setForeground(dim_col)
                self.req_table.setItem(row_idx, c_idx, item)
        self.req_table.setUpdatesEnabled(True)

        # Stats KV
        tot_reqs = int(totals.get("requests") or 0)
        tot_in = int(totals.get("prompt_tokens") or 0)
        tot_out = int(totals.get("output_tokens") or 0)
        tot_reused = int(totals.get("reused") or 0)
        tot_dec_ms = float(totals.get("decode_ms") or 0.0)
        mean_dec = (tot_out / (tot_dec_ms / 1000.0)) if (tot_out > 0 and tot_dec_ms > 0) else None

        self.stats_sess_kv.set_value("reqs", fmt_spaced_int(tot_reqs))
        self.stats_sess_kv.set_value("in_tok", fmt_compact(tot_in))
        self.stats_sess_kv.set_value("out_tok", fmt_compact(tot_out))
        reused_pct = f" ({int(round(100 * tot_reused / max(1, tot_in)))}%)" if tot_in > 0 else ""
        self.stats_sess_kv.set_value("reused", f"{fmt_compact(tot_reused)}{reused_pct}")

        self.stats_perf_kv.set_value("avg_dec", f"{mean_dec:.1f} tok/s" if mean_dec else "-", "kvValHot" if mean_dec else "kvVal")
        self.stats_perf_kv.set_value("peak_dec", f"{self._peak_decode:.1f} tok/s" if self._peak_decode > 0 else "-")
        self.stats_perf_kv.set_value("draft_acc", f"{int(round(100 * d_acc / d_off))}%" if d_off > 0 else "-")
        self.stats_perf_kv.set_value("parked", str(conv_cache.get("parked", 0)))

        self._refresh_tab_badges()

        # Footer ticker & totals
        rate_part = f" | s1 {shown_dec:.1f} t/s" if isinstance(shown_dec, (int, float)) else ""
        vram_part = (
            f" | VRAM {vram_used_mib / 1024:.1f}/{vram_total_mib / 1024:.1f} GiB"
            if (isinstance(vram_used_mib, (int, float)) and isinstance(vram_total_mib, (int, float)) and vram_total_mib > 0)
            else ""
        )
        ticker = f"{now_s}  {live_state}{rate_part}{vram_part}"
        totals_txt = tr(
            "footer.totals",
            lang,
            reqs=fmt_spaced_int(tot_reqs),
            inp=fmt_compact(tot_in),
            out=fmt_compact(tot_out),
        )
        return ticker, totals_txt
