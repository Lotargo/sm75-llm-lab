"""EVA-01 and EVA-02 decorative live HUD widgets ported from Strata Studio."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from ui.art import font_families, theme_asset_pixmap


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

        p.fillRect(visor_rect, QColor(7, 5, 11))
        pix = theme_asset_pixmap("eva01", "eva01-visor.png")
        if not pix.isNull():
            p.drawPixmap(visor_rect.toRect(), pix)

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

        fy = visor_rect.top() + visor_rect.height() * 0.51
        fg = QLinearGradient(visor_rect.left(), fy, visor_rect.right(), fy)
        fc = QColor(eye_color)
        fc.setAlpha(int(110 * eye_intensity))
        fg.setColorAt(0.0, QColor(fc.red(), fc.green(), fc.blue(), 0))
        fg.setColorAt(0.5, fc)
        fg.setColorAt(1.0, QColor(fc.red(), fc.green(), fc.blue(), 0))
        p.fillRect(QRectF(visor_rect.left(), fy - 1.0, visor_rect.width(), 2.0), fg)

        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        scan_y = visor_rect.top() + ((self._phase * 14.0) % max(1.0, visor_rect.height()))
        p.fillRect(
            QRectF(visor_rect.left() + 1, scan_y, visor_rect.width() - 2, 1.5),
            QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(48 * self._flicker)),
        )

        border_col = QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(125 + 110 * eye_intensity))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#5C37A3"), 1.0))
        p.drawRoundedRect(visor_rect, 3, 3)
        p.setPen(QPen(border_col, 1.5))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top() + 7), QPointF(visor_rect.left(), visor_rect.top()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top()), QPointF(visor_rect.left() + 9, visor_rect.top()))
        p.drawLine(QPointF(visor_rect.right() - 9, visor_rect.bottom()), QPointF(visor_rect.right(), visor_rect.bottom()))
        p.drawLine(QPointF(visor_rect.right(), visor_rect.bottom() - 7), QPointF(visor_rect.right(), visor_rect.bottom()))

        if not self._compact:
            wave_rect = QRectF(visor_w + 6, 1, w - visor_w - 7, h - 2)
            p.fillRect(wave_rect, QColor(9, 6, 16, 232))
            p.setPen(QPen(QColor("#3E276B"), 1.0))
            p.drawRoundedRect(wave_rect, 3, 3)

            mid_y = wave_rect.center().y() + 4.0
            p.setPen(QPen(QColor(107, 255, 46, 35), 1.0, Qt.DotLine))
            p.drawLine(QPointF(wave_rect.left() + 6, mid_y), QPointF(wave_rect.right() - 6, mid_y))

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

            p.setPen(QPen(QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(70 * eye_intensity)), 4.2))
            p.drawPath(path)
            p.setPen(QPen(QColor(eye_color.red(), eye_color.green(), eye_color.blue(), int(205 + 50 * eye_intensity)), 1.4))
            p.drawPath(path)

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

        p.fillRect(visor_rect, QColor(11, 13, 18))
        pix = theme_asset_pixmap("eva02", "eva02-quad-visor.png")
        if not pix.isNull():
            p.drawPixmap(visor_rect.toRect(), pix)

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

        scan_x = visor_rect.left() + ((self._phase * 28.0) % max(1.0, visor_rect.width()))
        sg = QLinearGradient(scan_x - 8, 0, scan_x + 8, 0)
        sc = QColor(primary_col.red(), primary_col.green(), primary_col.blue(), int(82 * self._flicker))
        sg.setColorAt(0.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
        sg.setColorAt(0.5, sc)
        sg.setColorAt(1.0, QColor(sc.red(), sc.green(), sc.blue(), 0))
        p.fillRect(QRectF(scan_x - 8, visor_rect.top() + 1, 16, visor_rect.height() - 2), sg)

        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#B82028"), 1.0))
        p.drawRoundedRect(visor_rect, 3, 3)

        brk_col = QColor(primary_col.red(), primary_col.green(), primary_col.blue(), int(165 + 88 * eye_intensity))
        p.setPen(QPen(brk_col, 1.5))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top() + 7), QPointF(visor_rect.left(), visor_rect.top()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.top()), QPointF(visor_rect.left() + 8, visor_rect.top()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.bottom() - 7), QPointF(visor_rect.left(), visor_rect.bottom()))
        p.drawLine(QPointF(visor_rect.left(), visor_rect.bottom()), QPointF(visor_rect.left() + 8, visor_rect.bottom()))

        p.setPen(QPen(QColor(245, 247, 250, int(150 + 95 * eye_intensity)), 1.4))
        p.drawLine(QPointF(visor_rect.right() - 8, visor_rect.top()), QPointF(visor_rect.right(), visor_rect.top()))
        p.drawLine(QPointF(visor_rect.right(), visor_rect.top()), QPointF(visor_rect.right(), visor_rect.top() + 7))
        p.drawLine(QPointF(visor_rect.right() - 8, visor_rect.bottom()), QPointF(visor_rect.right(), visor_rect.bottom()))
        p.drawLine(QPointF(visor_rect.right(), visor_rect.bottom() - 7), QPointF(visor_rect.right(), visor_rect.bottom()))

        if not self._compact:
            gauge_rect = QRectF(visor_w + 6, 1, w - visor_w - 7, h - 2)
            p.fillRect(gauge_rect, QColor(12, 15, 22, 236))
            p.setPen(QPen(QColor("#8A1E26"), 1.0))
            p.drawRoundedRect(gauge_rect, 3, 3)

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
