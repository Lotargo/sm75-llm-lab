"""Basalt-structured Hero 3-Column Telemetry Band for Strata Forge.

Displays live conversion & planning telemetry in Basalt's open hairline style
using Strata's active theme palette:
  Col 1: OUTPUT & RATIO  (hero size + compression ratio + segmented dtype bar + layer histogram)
  Col 2: THROUGHPUT      (live MiB/s + tensor count + 60-sample area sparkline)
  Col 3: TENSOR MAP      (avg bpw / progress % + quantized vs FP legend + hexagonal tensor map)
"""
# Yes, I know this design looks like Basalt. So what?!

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from gguf_forge import ConversionPlan, DiffusionPlan, format_bytes
from gui_i18n import tr
from ui.telemetry import (
    HexMapWidget,
    HexSwatchWidget,
    MiniHistogramWidget,
    SegmentedBarWidget,
    SparklineWidget,
    fmt_spaced_int,
)

_DTYPE_HEAT = {
    "IQ2_XXS": 0.96,
    "IQ2_XS": 0.94,
    "IQ2_S": 0.90,
    "IQ2_M": 0.88,
    "IQ3_XXS": 0.85,
    "IQ3_XS": 0.82,
    "IQ3_S": 0.80,
    "IQ3_M": 0.78,
    "IQ4_XS": 0.75,
    "IQ4_NL": 0.72,
    "W4A4": 0.85,
    "W4A4_CONVROT": 0.85,
    "Q4_0": 0.70,
    "Q4_K": 0.68,
    "Q4_K_S": 0.68,
    "Q4_K_M": 0.66,
    "Q5_0": 0.56,
    "Q5_K": 0.54,
    "Q5_K_S": 0.54,
    "Q5_K_M": 0.52,
    "Q6_K": 0.44,
    "Q8_0": 0.34,
    "INT8": 0.36,
    "INT8_CONVROT": 0.38,
    "FP8": 0.36,
    "BF16": 0.0,
    "F16": 0.0,
    "FP16": 0.0,
    "F32": 0.0,
    "FP32": 0.0,
}

_DTYPE_BAR_COLORS = (
    "hero_hot",
    "bright",
    "tier_vram",
    "chart_secondary",
    "muted",
    "tier_ram",
)


def _lbl(text: str = "", obj: str = "") -> QLabel:
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    if obj:
        w.setObjectName(obj)
    return w


def _dtype_heat(dt: str) -> float:
    u = dt.upper()
    if u in _DTYPE_HEAT:
        return _DTYPE_HEAT[u]
    if "4" in u:
        return 0.72
    if "5" in u or "6" in u:
        return 0.50
    if "8" in u:
        return 0.34
    if "2" in u or "3" in u:
        return 0.86
    return 0.0


def _is_quantized_dtype(dt: str) -> bool:
    return dt.upper() not in ("F32", "FP32", "F16", "FP16", "BF16")


class ForgeHeroBand(QFrame):
    """Basalt-style 3-column hero telemetry band for Strata Forge."""

    def __init__(self, theme_name: str = "minimal", lang: str = "en", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("heroBand")
        self._theme = theme_name
        self._lang = lang
        self._speed_hist: list[float | None] = [None] * 60
        self._plan_entries: list[tuple[str, str, int, bool]] = []  # (name, dst_dtype, dst_bytes, is_fallback)
        self._src_bytes: int = 0
        self._dst_bytes: int = 0
        self._profile_name: str = "-"
        self._total_params: int = 0
        self._converting_idx: int = -1
        self._converting_total: int = 0
        self._build_ui()
        self.set_theme(theme_name)
        self.retranslate(lang)

    def _build_ui(self) -> None:
        hg = QGridLayout(self)
        hg.setContentsMargins(20, 12, 20, 10)
        hg.setHorizontalSpacing(34)
        hg.setVerticalSpacing(4)
        hg.setColumnStretch(0, 11)
        hg.setColumnStretch(1, 10)
        hg.setColumnStretch(2, 11)
        hg.setRowStretch(3, 1)

        # Row 0: Kickers
        self.out_kicker = _lbl("OUTPUT & RATIO", "heroKicker")
        self.out_meta = _lbl("", "heroMeta")
        ohd = QHBoxLayout()
        ohd.setContentsMargins(0, 0, 0, 0)
        ohd.setSpacing(8)
        ohd.addWidget(self.out_kicker)
        ohd.addWidget(self.out_meta)
        ohd.addStretch(1)
        hg.addLayout(ohd, 0, 0)

        self.spd_kicker = _lbl("THROUGHPUT", "heroKicker")
        self.spd_meta = _lbl("", "heroMeta")
        shd = QHBoxLayout()
        shd.setContentsMargins(0, 0, 0, 0)
        shd.setSpacing(8)
        shd.addWidget(self.spd_kicker)
        shd.addWidget(self.spd_meta)
        shd.addStretch(1)
        hg.addLayout(shd, 0, 1)

        self.map_kicker = _lbl("TENSOR MAP", "heroKicker")
        self.map_meta = _lbl("", "heroMeta")
        mhd = QHBoxLayout()
        mhd.setContentsMargins(0, 0, 0, 0)
        mhd.setSpacing(8)
        mhd.addWidget(self.map_kicker)
        mhd.addWidget(self.map_meta)
        mhd.addStretch(1)
        hg.addLayout(mhd, 0, 2)

        # Row 1: Huge Hero Figures
        self.out_val = _lbl("-", "heroValueHot")
        self.out_unit = _lbl("", "heroUnit")
        self.out_unit.setContentsMargins(0, 0, 0, 5)
        onum = QHBoxLayout()
        onum.setContentsMargins(0, 2, 0, 0)
        onum.setSpacing(8)
        onum.addWidget(self.out_val, 0, Qt.AlignBottom)
        onum.addWidget(self.out_unit, 0, Qt.AlignBottom)
        onum.addStretch(1)
        hg.addLayout(onum, 1, 0)

        self.spd_val = _lbl("-", "heroValue")
        self.spd_unit = _lbl("MiB/s", "heroUnit")
        self.spd_unit.setContentsMargins(0, 0, 0, 5)
        snum = QHBoxLayout()
        snum.setContentsMargins(0, 2, 0, 0)
        snum.setSpacing(8)
        snum.addWidget(self.spd_val, 0, Qt.AlignBottom)
        snum.addWidget(self.spd_unit, 0, Qt.AlignBottom)
        snum.addStretch(1)
        hg.addLayout(snum, 1, 1)

        self.map_val = _lbl("-", "heroValue")
        self.map_unit = _lbl("bpw", "heroUnit")
        self.map_unit.setContentsMargins(0, 0, 0, 5)
        mnum = QHBoxLayout()
        mnum.setContentsMargins(0, 2, 0, 0)
        mnum.setSpacing(8)
        mnum.addWidget(self.map_val, 0, Qt.AlignBottom)
        mnum.addWidget(self.map_unit, 0, Qt.AlignBottom)
        mnum.addStretch(1)
        hg.addLayout(mnum, 1, 2)

        # Row 2: Sublines & legend swatches
        self.out_sub = _lbl("", "heroMeta")
        hg.addWidget(self.out_sub, 2, 0)

        self.spd_sub = _lbl("", "heroMeta")
        hg.addWidget(self.spd_sub, 2, 1)

        mleg = QHBoxLayout()
        mleg.setContentsMargins(0, 0, 0, 0)
        mleg.setSpacing(6)
        self.leg_q_dot = HexSwatchWidget(theme_name=self._theme, color_role="hero_hot", hollow=False)
        self.leg_q_lbl = _lbl("Quantized -", "heroMeta")
        self.leg_fp_dot = HexSwatchWidget(theme_name=self._theme, color_role="tier_ram", hollow=True)
        self.leg_fp_lbl = _lbl("F16/F32 -", "heroMeta")
        mleg.addWidget(self.leg_q_dot, 0, Qt.AlignVCenter)
        mleg.addWidget(self.leg_q_lbl)
        mleg.addSpacing(12)
        mleg.addWidget(self.leg_fp_dot, 0, Qt.AlignVCenter)
        mleg.addWidget(self.leg_fp_lbl)
        mleg.addStretch(1)
        hg.addLayout(mleg, 2, 2)

        # Row 3: Visualizations
        # Col 0: Segmented dtype byte distribution + layer size histogram + compact dtype legend
        out_vis = QVBoxLayout()
        out_vis.setContentsMargins(0, 8, 0, 0)
        out_vis.setSpacing(8)
        self.dtype_bar = SegmentedBarWidget(theme_name=self._theme, height_px=7)
        self.layer_hist = MiniHistogramWidget(theme_name=self._theme, bars=24)
        self.layer_hist.setFixedHeight(44)
        self.dtype_caption = _lbl("", "heroCaption")
        out_vis.addWidget(self.dtype_bar)
        out_vis.addWidget(self.layer_hist)
        out_vis.addWidget(self.dtype_caption)
        out_vis.addStretch(1)
        hg.addLayout(out_vis, 3, 0)

        # Col 1: Live throughput area sparkline
        self.spd_chart = SparklineWidget(
            theme_name=self._theme,
            color_role="hero_hot",
            capacity=60,
            floor_max=100.0,
            show_tick=True,
            unit="MiB/s",
        )
        self.spd_chart.setMinimumHeight(88)
        hg.addWidget(self.spd_chart, 3, 1)

        # Col 2: Hexagonal Tensor / Layer Map
        map_vis = QVBoxLayout()
        map_vis.setContentsMargins(0, 4, 0, 0)
        map_vis.setSpacing(4)
        self.tensor_hex = HexMapWidget(theme_name=self._theme, cols=18, rows=6, align_left=True)
        self.tensor_hex.setMinimumHeight(82)
        self.tensor_hex.set_idle_pattern(0.65)
        self.map_caption = _lbl("", "heroCaption")
        map_vis.addWidget(self.tensor_hex, 1)
        map_vis.addWidget(self.map_caption)
        hg.addLayout(map_vis, 3, 2)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        for w in (
            self.dtype_bar,
            self.layer_hist,
            self.spd_chart,
            self.tensor_hex,
            self.leg_q_dot,
            self.leg_fp_dot,
        ):
            w.set_theme(theme_name)

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.out_kicker.setText(tr("hero.output", lang))
        self.out_meta.setText(tr("hero.output_meta", lang))
        self.spd_kicker.setText(tr("hero.throughput", lang))
        self.spd_meta.setText(tr("hero.throughput_meta", lang))
        self.map_kicker.setText(tr("hero.tensors", lang))
        self.map_meta.setText(tr("hero.tensors_meta", lang))
        if not self._plan_entries:
            self.clear_plan()
        else:
            self._redraw_plan_summary()

    def clear_plan(self) -> None:
        self._plan_entries = []
        self._src_bytes = 0
        self._dst_bytes = 0
        self._total_params = 0
        self._converting_idx = -1
        self._converting_total = 0
        self.out_val.setText("-")
        self.out_unit.setText("")
        self.out_sub.setText(tr("hero.output_empty", self._lang))
        self.dtype_bar.set_segments([])
        self.layer_hist.set_values([0.0] * 24)
        self.dtype_caption.setText("")
        self.spd_val.setText("-")
        self.spd_unit.setText("MiB/s")
        self.spd_sub.setText(tr("hero.throughput_empty", self._lang))
        self.map_val.setText("-")
        self.map_unit.setText("bpw")
        self.leg_q_lbl.setText(tr("hero.tensors_leg_q", self._lang, pct="-"))
        self.leg_fp_lbl.setText(tr("hero.tensors_leg_fp", self._lang, pct="-"))
        self.tensor_hex.set_idle_pattern(0.65)
        self.map_caption.setText(tr("hero.tensors_cap", self._lang, n=1))

    def set_llm_plan(self, plan: ConversionPlan | None, profile_name: str = "-") -> str:
        """Update hero visualizations from an LLM ConversionPlan. Returns footer summary."""
        if plan is None:
            self.clear_plan()
            return ""
        self._profile_name = profile_name
        self._src_bytes = int(plan.model.source_bytes)
        self._dst_bytes = int(plan.total_bytes)
        self._converting_idx = -1
        self._converting_total = len(plan.entries)
        entries: list[tuple[str, str, int, bool]] = []
        params = 0
        for e in plan.entries:
            entries.append((e.tensor.name, e.dst_dtype, int(e.dst_bytes), bool(e.is_fallback)))
            p = 1
            for d in e.tensor.dims:
                p *= max(1, int(d))
            params += p
        self._plan_entries = entries
        self._total_params = params
        return self._redraw_plan_summary()

    def set_diffusion_plan(self, dp: DiffusionPlan | None) -> str:
        """Update hero visualizations from a DiffusionPlan. Returns footer summary."""
        if dp is None:
            self.clear_plan()
            return ""
        self._profile_name = dp.fmt
        self._src_bytes = int(dp.info.source_bytes)
        self._dst_bytes = int(dp.total_bytes)
        self._converting_idx = -1
        self._converting_total = len(dp.entries)
        entries: list[tuple[str, str, int, bool]] = []
        params = 0
        for e in dp.entries:
            entries.append((e.name, e.out_dtype, int(e.out_bytes), bool(e.is_fallback)))
            p = 1
            for d in e.shape:
                p *= max(1, int(d))
            params += p
        self._plan_entries = entries
        self._total_params = params
        return self._redraw_plan_summary()

    def begin_conversion(self) -> None:
        self._speed_hist = [None] * 60
        self._converting_idx = 0
        self.spd_chart.clear()
        self.spd_val.setText("0.0")
        self.spd_unit.setText("MiB/s")
        self._redraw_hex_map()

    def update_progress(
        self,
        index: int,
        total: int,
        tensor_name: str,
        dtype: str,
        elapsed: float,
        bytes_done: int,
    ) -> None:
        self._converting_idx = index
        self._converting_total = max(1, total)
        mib_s = (bytes_done / max(0.05, elapsed)) / (1024.0 ** 2)
        self._speed_hist.append(mib_s)
        self._speed_hist = self._speed_hist[-60:]
        self.spd_val.setText(f"{mib_s:.1f}" if mib_s < 1000 else fmt_spaced_int(mib_s))
        self.spd_unit.setText("MiB/s")
        self.spd_sub.setText(
            tr(
                "hero.throughput_sub_run",
                self._lang,
                cur=index,
                total=total,
                elapsed=f"{elapsed:.1f}",
                dtype=dtype,
            )
        )
        self.spd_chart.set_series(self._speed_hist, shown_hint=mib_s)

        pct = min(100.0, 100.0 * index / max(1, total))
        self.map_val.setText(f"{pct:.0f}%")
        self.map_unit.setText(f"{index}/{total}")
        self._redraw_hex_map()

    def finish_conversion(self) -> None:
        if self._plan_entries:
            self._converting_idx = len(self._plan_entries)
            self._redraw_hex_map()

    def _redraw_plan_summary(self) -> str:
        lang = self._lang
        out_str = format_bytes(self._dst_bytes)
        src_str = format_bytes(self._src_bytes)
        saved = max(0, self._src_bytes - self._dst_bytes)
        ratio = (self._src_bytes / float(self._dst_bytes)) if self._dst_bytes > 0 else 1.0
        save_pct = int(round(100.0 * saved / max(1, self._src_bytes)))

        self.out_val.setText(out_str)
        self.out_unit.setText(f"{ratio:.2f}×")
        self.out_sub.setText(
            tr("hero.output_sub", lang, src=src_str, saved=format_bytes(saved), pct=save_pct)
        )

        # Quant dtype byte distribution bar
        by_dt: dict[str, int] = {}
        q_bytes = 0
        for _, dt, b, _ in self._plan_entries:
            by_dt[dt] = by_dt.get(dt, 0) + b
            if _is_quantized_dtype(dt):
                q_bytes += b
        tot_b = max(1, sum(by_dt.values()))
        ranked_dt = sorted(by_dt.items(), key=lambda kv: -kv[1])
        segs: list[tuple[float, str, str]] = []
        cap_parts: list[str] = []
        for idx, (dt, b) in enumerate(ranked_dt[:6]):
            col = _DTYPE_BAR_COLORS[idx % len(_DTYPE_BAR_COLORS)]
            pct = int(round(100.0 * b / tot_b))
            segs.append((b / float(tot_b), col, f"{dt} {pct}% ({format_bytes(b)})"))
            if idx < 4:
                cap_parts.append(f"{dt} {pct}%")
        self.dtype_bar.set_segments(segs)
        self.dtype_caption.setText(" · ".join(cap_parts))

        # Layer byte-size histogram (24 buckets across tensors)
        n_b = 24
        buckets = [0] * n_b
        n_e = max(1, len(self._plan_entries))
        for i, (_, _, b, _) in enumerate(self._plan_entries):
            bi = min(n_b - 1, int(i * n_b / n_e))
            buckets[bi] += b
        peak_b = max(1, max(buckets))
        self.layer_hist.set_values([b / float(peak_b) for b in buckets], highlight_last=False)

        # Middle KPI (idle = tensor count, running = live MiB/s)
        if self._converting_idx < 0:
            self.spd_val.setText(fmt_spaced_int(len(self._plan_entries)))
            self.spd_unit.setText("tensors" if lang == "en" else "тенз.")
            self.spd_sub.setText(
                tr("hero.throughput_sub_idle", lang, count=len(self._plan_entries), profile=self._profile_name)
            )

        # Right KPI: avg bits-per-weight + quantized share
        bpw = (self._dst_bytes * 8.0 / float(self._total_params)) if self._total_params > 0 else 0.0
        q_pct = 100.0 * q_bytes / float(tot_b)
        if self._converting_idx < 0:
            self.map_val.setText(f"{bpw:.2f}" if bpw > 0 else "-")
            self.map_unit.setText("bpw")
        self.leg_q_lbl.setText(tr("hero.tensors_leg_q", lang, pct=f"{q_pct:.0f}"))
        self.leg_fp_lbl.setText(tr("hero.tensors_leg_fp", lang, pct=f"{max(0.0, 100.0 - q_pct):.0f}"))
        self._redraw_hex_map()

        return tr(
            "hero.footer_plan",
            lang,
            count=fmt_spaced_int(len(self._plan_entries)),
            src=src_str,
            dst=out_str,
        )

    def _redraw_hex_map(self) -> None:
        cols, rows = 18, 6
        n_cells = cols * rows
        n_e = len(self._plan_entries)
        if n_e == 0:
            self.tensor_hex.set_idle_pattern(0.65)
            self.map_caption.setText(tr("hero.tensors_cap", self._lang, n=1))
            return

        per_cell = max(1, int(math.ceil(n_e / float(n_cells))))
        tiers: list[int] = []
        heats: list[float] = []
        tips: list[str] = []
        in_run = self._converting_idx >= 0

        for cell in range(n_cells):
            s = cell * per_cell
            e = min(n_e, s + per_cell)
            if s >= n_e:
                tiers.append(2)
                heats.append(0.0)
                tips.append("")
                continue
            chunk = self._plan_entries[s:e]
            has_fb = any(x[3] for x in chunk)
            avg_h = sum(_dtype_heat(x[1]) for x in chunk) / max(1, len(chunk))
            quant_cnt = sum(1 for x in chunk if _is_quantized_dtype(x[1]))
            tier = 3 if has_fb else (0 if quant_cnt * 2 >= len(chunk) else 2)
            chunk_bytes = sum(x[2] for x in chunk)
            dts = sorted({x[1] for x in chunk})
            dt_str = ", ".join(dts[:3])

            if in_run:
                if e <= self._converting_idx:
                    heat = max(0.35, min(0.95, 0.45 + 0.50 * avg_h))
                elif s <= self._converting_idx < e:
                    heat = 1.0  # Active tensor cluster white-hot!
                else:
                    heat = 0.0
            else:
                heat = avg_h * 0.78 if quant_cnt > 0 else 0.0

            tiers.append(tier)
            heats.append(heat)
            tips.append(f"#{s + 1}..#{e} · {chunk[0][0]} · {dt_str} · {format_bytes(chunk_bytes)}")

        self.tensor_hex.set_grid(cols, rows, tiers, heats, tips)
        self.map_caption.setText(tr("hero.tensors_cap", self._lang, n=per_cell))
