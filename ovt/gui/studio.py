"""Widgets of the editing workspace: a draggable timing strip and the word selector of the current sentence."""
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QAbstractItemView, QListView, QListWidget, QWidget

from ..preview_logic import clock

EDGE = 6          # pixels around a block's edge that grab the start or the end


class CueStrip(QWidget):
    """Time runs left to right. Drag an edge to change start/end, the middle to move, empty space to seek.
    Ctrl+wheel zooms, wheel scrolls."""
    seek = Signal(float)
    picked = Signal(int)
    drag_started = Signal()
    changed = Signal(int)                 # the cue at this index got new times (drag finished)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(76)
        self.setMouseTracking(True)
        self.setLayoutDirection(Qt.LeftToRight)
        self.cues, self.current = [], -1
        self.pos, self.t0, self.pps = 0.0, 0.0, 80.0
        self._drag = None                 # (index, mode, grab_time, start, end, moved)

    def x_of(self, t):
        return (t - self.t0) * self.pps

    def t_of(self, x):
        return self.t0 + x / self.pps

    def set_cues(self, cues, current=-1):
        self.cues, self.current = cues, current
        self.update()

    def show_time(self, t):
        span = self.width() / self.pps
        if not self._drag and not (self.t0 <= t <= self.t0 + span * 0.9):
            self.t0 = max(0.0, t - span * 0.2)
        self.update()

    def set_position(self, t):
        self.pos = t
        self.show_time(t)

    def zoom(self, factor):
        centre = self.t0 + self.width() / self.pps / 2
        self.pps = min(600.0, max(15.0, self.pps * factor))
        self.t0 = max(0.0, centre - self.width() / self.pps / 2)
        self.update()

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            self.zoom(1.25 if e.angleDelta().y() > 0 else 0.8)
        else:
            self.t0 = max(0.0, self.t0 - e.angleDelta().y() / 120.0 * 80.0 / self.pps)
            self.update()

    def hit(self, x, y):
        if y < 20:
            return None, ""
        for i, c in enumerate(self.cues):
            a, b = self.x_of(c.start), self.x_of(c.end)
            if a - EDGE <= x <= b + EDGE:
                edge = min(EDGE, (b - a) / 3)
                return i, "start" if x <= a + edge else "end" if x >= b - edge else "move"
        return None, ""

    def mousePressEvent(self, e):
        x, y = e.position().x(), e.position().y()
        i, mode = self.hit(x, y)
        if i is None:
            self.seek.emit(max(0.0, self.t_of(x)))
            return
        c = self.cues[i]
        self.current = i
        self.picked.emit(i)
        self._drag = (i, mode, self.t_of(x), c.start, c.end, False)
        self.update()

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if not self._drag:
            mode = self.hit(x, e.position().y())[1]
            self.setCursor(Qt.SizeHorCursor if mode in ("start", "end") else Qt.OpenHandCursor if mode else Qt.ArrowCursor)
            return
        i, mode, grab, start, end, moved = self._drag
        d = self.t_of(x) - grab
        if not moved:
            if abs(d) * self.pps < 3:     # a click is not a drag
                return
            self.drag_started.emit()
            self._drag = (i, mode, grab, start, end, True)
        c = self.cues[i]
        if mode == "start":
            c.start = max(0.0, min(end - 0.04, start + d))
        elif mode == "end":
            c.end = max(start + 0.04, end + d)
        else:
            c.start = max(0.0, start + d)
            c.end = c.start + (end - start)
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drag and self._drag[5]:
            i = self._drag[0]
            self._drag = None
            self.changed.emit(i)
        self._drag = None

    def paintEvent(self, ev):
        p = QPainter(self)
        pal = self.palette()
        p.fillRect(self.rect(), pal.base())
        span = self.width() / self.pps
        step = next(s for s in (0.5, 1, 2, 5, 10, 30, 60) if s * self.pps >= 60 or s == 60)
        p.setPen(pal.text().color())
        k = int(self.t0 / step)
        while k * step <= self.t0 + span:
            x = self.x_of(k * step)
            p.drawLine(int(x), 0, int(x), 5)
            p.drawText(int(x) + 3, 14, clock(k * step) + (".5" if (k * step) % 1 else ""))
            k += 1
        for i, c in enumerate(self.cues):
            if c.end < self.t0 or c.start > self.t0 + span:
                continue
            r = QRectF(self.x_of(c.start), 24, max(3.0, self.x_of(c.end) - self.x_of(c.start)), self.height() - 30)
            colour = QColor("#f59e0b" if i == self.current else "#3b82f6")
            colour.setAlpha(210 if i == self.current else 140)
            p.setPen(Qt.NoPen); p.setBrush(colour); p.drawRoundedRect(r, 4, 4)
            p.setPen(QColor("white"))
            p.drawText(r.adjusted(5, 2, -5, -2), int(Qt.AlignCenter | Qt.TextWordWrap), c.text)
        p.setPen(QColor("#ef4444"))
        x = int(self.x_of(self.pos))
        p.drawLine(x, 0, x, self.height())
        p.end()


class WordList(QListWidget):
    """The words of the current sentence as chips; drag or Ctrl+click to choose some of them."""

    def __init__(self):
        super().__init__()
        self.setObjectName("words")
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QListView.Adjust)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setSpacing(3)

    def set_text(self, text):
        self.clear()
        self.addItems(text.split())

    def chosen(self):
        """(first, last) word index of the selection, or None."""
        rows = sorted(self.row(i) for i in self.selectedItems())
        return (rows[0], rows[-1]) if rows else None
