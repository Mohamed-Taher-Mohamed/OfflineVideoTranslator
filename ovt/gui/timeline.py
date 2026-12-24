"""Timeline view: original-audio waveform on top, the Arabic dub below with one coloured block per sentence
(colour = speaker). Click a block to select that sentence."""
import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#EECA3B", "#9D755D"]
LANE_H, AXIS_H, PAD = 70, 22, 4
KEEP = object()                                  # "leave this value as it is" (None means "clear it")


class TimelineView(QWidget):
    cue_clicked = Signal(int)                      # row index of the clicked sentence
    cue_shifted = Signal(int, float)               # (row, seconds) the user dragged a block by

    def __init__(self, parent=None):
        super().__init__(parent)
        self.duration = 0.0
        self.orig = None
        self.dub = None
        self.spans = []                            # (start_s, end_s, speaker_index, row)
        self.selected = -1
        self.base_width = 900
        self.zoom = 1.0
        self.labels = ("", "")
        self._drag = None                          # (row, press x) while a block is being dragged
        self.drag_delta = 0.0
        self.setFixedHeight(2 * LANE_H + AXIS_H + 3 * PAD)
        self.setFixedWidth(self.base_width)

    def set_data(self, duration=None, orig=KEEP, dub=KEEP, spans=None):
        if duration is not None:
            self.duration = float(duration)
        if orig is not KEEP:
            self.orig = orig
        if dub is not KEEP:
            self.dub = dub
        if spans is not None:
            self.spans = list(spans)
        self.update()

    def set_zoom(self, z: float):
        self.zoom = max(1.0, min(40.0, float(z)))
        self.setFixedWidth(int(self.base_width * self.zoom))
        self.update()

    def time_at(self, x: float) -> float:
        return 0.0 if self.width() <= 0 else max(0.0, min(self.duration, x / self.width() * self.duration))

    def row_at(self, x: float, y: float = None):
        t = self.time_at(x)
        hits = [s for s in self.spans if s[0] <= t <= s[1]]
        return hits[0][3] if hits else None

    def mousePressEvent(self, e):
        r = self.row_at(e.position().x())
        if r is not None:
            self.selected = r
            if e.button() == Qt.LeftButton and e.position().y() >= 2 * PAD + LANE_H:      # only the DUB lane can be dragged
                self._drag, self.drag_delta = (r, e.position().x()), 0.0
            self.update()
            self.cue_clicked.emit(r)

    def mouseMoveEvent(self, e):
        if self._drag is not None and self.width() > 0:
            d = (e.position().x() - self._drag[1]) / self.width() * self.duration
            self.drag_delta = round(d / 0.05) * 0.05                                      # snap to 50 ms
            self.setCursor(Qt.SizeHorCursor)
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            row, delta = self._drag[0], self.drag_delta
            self._drag, self.drag_delta = None, 0.0
            self.unsetCursor()
            self.update()
            if abs(delta) >= 0.05:
                self.cue_shifted.emit(row, float(delta))

    def _x(self, t):
        return t / self.duration * self.width() if self.duration > 0 else 0.0

    def _draw_env(self, p, env, top, color):
        if env is None or len(env) == 0:
            return
        mid, half = top + LANE_H / 2.0, LANE_H / 2.0 - 3
        p.setPen(QPen(QColor(color), max(1.0, self.width() / len(env))))
        w = self.width() / len(env)
        for i, v in enumerate(env):
            h = float(min(1.0, v)) * half
            if h > 0.3:
                x = (i + 0.5) * w
                p.drawLine(int(x), int(mid - h), int(x), int(mid + h))

    def paintEvent(self, _):
        p = QPainter(self)
        pal = self.palette()
        p.fillRect(self.rect(), pal.base())
        top1, top2 = PAD, 2 * PAD + LANE_H
        for top in (top1, top2):
            p.fillRect(QRectF(0, top, self.width(), LANE_H), pal.alternateBase())
        self._draw_env(p, self.orig, top1, "#8A8F98")
        for s, e, spk, row in self.spans:
            if self._drag is not None and row == self._drag[0]:                          # live preview while dragging
                s, e = s + self.drag_delta, e + self.drag_delta
            c = QColor(PALETTE[spk % len(PALETTE)])
            c.setAlpha(110 if row != self.selected else 200)
            p.fillRect(QRectF(self._x(s), top2 + 2, max(2.0, self._x(e) - self._x(s)), LANE_H - 4), c)
            if row == self.selected:
                p.setPen(QPen(pal.text().color(), 2))
                p.drawRect(QRectF(self._x(s), top2 + 2, max(2.0, self._x(e) - self._x(s)), LANE_H - 4))
        self._draw_env(p, self.dub, top2, "#222222" if pal.base().color().lightness() > 128 else "#E8E8E8")
        p.setPen(pal.text().color())
        for lab, top in zip(self.labels, (top1, top2)):          # lane names, pinned to the left edge of the VISIBLE area
            if lab:
                vis_left = self.visibleRegion().boundingRect().left()
                p.drawText(vis_left + 6, int(top) + 14, lab)
        if self.duration > 0:                       # time axis: a tick about every 80 px
            step = max(1, int(self.duration / max(1, self.width() / 80.0)))
            for nice in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600):
                if nice >= step:
                    step = nice
                    break
            y = 2 * (PAD + LANE_H) + PAD
            t = 0
            while t <= self.duration:
                x = int(self._x(t))
                p.drawLine(x, y, x, y + 5)
                p.drawText(x + 2, y + AXIS_H - 6, "%d:%02d" % (t // 60, t % 60) if self.duration < 3600 else "%d:%02d:%02d" % (t // 3600, t % 3600 // 60, t % 60))
                t += step
        p.end()
