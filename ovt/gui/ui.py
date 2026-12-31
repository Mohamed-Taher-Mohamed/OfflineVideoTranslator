"""Shared look: section colours, drawn icons (no image files), page header, compact fields, responsive columns."""
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QBoxLayout, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

ACCENTS = {"nav_home": "#3b82f6", "nav_editor": "#f59e0b", "nav_preview": "#06b6d4", "nav_models": "#8b5cf6",
           "nav_settings": "#94a3b8", "nav_logs": "#ef4444", "nav_privacy": "#22c55e", "nav_dubbing": "#ec4899"}

# attribute name on a page -> colour role of that button (the colour says what kind of action it is)
ROLES = {"green": ("add_videos", "resume", "b_add", "b_open"), "red": ("remove", "cancel", "b_cancel", "b_del", "b_gpu_rm"),
         "amber": ("edit_result", "pause", "retry", "b_split", "b_merge"), "cyan": ("preview_btn", "open_folder", "b_listen",
         "b_orig", "b_play_result", "b_folder"), "pink": ("dub_result", "b_regen", "b_clone", "b_addref"),
         "violet": ("export_video", "b_dl", "report")}


def icon(kind: str, color: str, size: int = 22) -> QIcon:
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size * 2 / 24.0, size * 2 / 24.0)
    pen = QPen(QColor(color), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    line = lambda *a: p.drawLine(QPointF(a[0], a[1]), QPointF(a[2], a[3]))
    if kind == "nav_home":
        p.drawPolyline(QPolygonF([QPointF(3, 11), QPointF(12, 4), QPointF(21, 11)]))
        p.drawRect(QRectF(6, 11, 12, 9))
    elif kind == "nav_editor":
        for y, x in ((6, 20), (12, 16), (18, 12)):
            line(4, y, x, y)
    elif kind == "nav_preview":
        p.drawRoundedRect(QRectF(3, 5, 18, 14), 3, 3)
        path = QPainterPath(QPointF(10, 9)); path.lineTo(15.5, 12); path.lineTo(10, 15); path.closeSubpath()
        p.fillPath(path, QColor(color))
    elif kind == "nav_models":
        for y in (6, 12, 18):
            p.drawEllipse(QRectF(5, y - 2.5, 14, 5))
    elif kind == "nav_settings":
        for y, x in ((6, 15), (12, 8), (18, 13)):
            line(4, y, 20, y); p.setBrush(QColor(color)); p.drawEllipse(QPointF(x, y), 2.2, 2.2); p.setBrush(Qt.NoBrush)
    elif kind == "nav_logs":
        p.drawPolygon(QPolygonF([QPointF(12, 3), QPointF(22, 20), QPointF(2, 20)])); line(12, 10, 12, 14); p.drawPoint(12, 17)
    elif kind == "nav_privacy":
        p.drawRoundedRect(QRectF(5, 11, 14, 10), 2, 2); p.drawArc(QRectF(8, 3, 8, 14), 0, 180 * 16)
    else:                                          # dubbing: microphone
        p.drawRoundedRect(QRectF(9, 3, 6, 11), 3, 3); p.drawArc(QRectF(5, 6, 14, 12), 180 * 16, 180 * 16); line(12, 18, 12, 21)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


class PageHeader(QWidget):
    def __init__(self):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(16, 10, 16, 4)
        self.mark = QLabel(); self.mark.setFixedSize(34, 34); self.mark.setAlignment(Qt.AlignCenter)
        v = QVBoxLayout(); v.setSpacing(0)
        self.title, self.sub = QLabel(), QLabel()
        self.title.setObjectName("pageTitle"); self.sub.setObjectName("hint")
        self.sub.setMinimumWidth(1)
        v.addWidget(self.title); v.addWidget(self.sub)
        h.addWidget(self.mark); h.addLayout(v, 1)

    def set(self, key: str, title: str, sub: str):
        color = ACCENTS[key]
        self.title.setText(title); self.sub.setText(sub)
        self.mark.setPixmap(icon(key, color, 24).pixmap(24, 24))
        c = QColor(color)
        self.mark.setStyleSheet("background: rgba(%d,%d,%d,40); border-radius:8px;" % (c.red(), c.green(), c.blue()))


class Columns(QWidget):
    """Side by side when there is room, one under the other on a narrow window."""

    def __init__(self, breakpoint: int = 900):
        super().__init__()
        self.breakpoint = breakpoint
        self.box = QBoxLayout(QBoxLayout.TopToBottom, self)
        self.box.setContentsMargins(0, 0, 0, 0)

    def add(self, widget, stretch=1):
        self.box.addWidget(widget, stretch)

    def resizeEvent(self, e):
        want = QBoxLayout.LeftToRight if e.size().width() >= self.breakpoint else QBoxLayout.TopToBottom
        if self.box.direction() != want:
            self.box.setDirection(want)
            self.updateGeometry()
        super().resizeEvent(e)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        widest = max((self.box.itemAt(i).minimumSize().width() for i in range(self.box.count())), default=0)
        hint.setWidth(widest)              # otherwise the side-by-side width would stop the window shrinking
        return hint


class _WidePopup(QObject):
    """The closed list is compact; the opened list is as wide as its longest entry."""

    def eventFilter(self, view, event):
        if event.type() == QEvent.Show and view.model() is not None:
            view.setMinimumWidth(min(view.sizeHintForColumn(0) + 40, 720))
        return False


def polish(page):
    """Compact fields and coloured action buttons for a finished page."""
    keep = page._wide_popup = _WidePopup(page)
    for combo in page.findChildren(QComboBox):
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(8)
        combo.setMaximumWidth(340)
        combo.view().installEventFilter(keep)
    for spin in page.findChildren(QSpinBox) + page.findChildren(QDoubleSpinBox):
        spin.setMaximumWidth(130)
    for label in page.findChildren(QLabel):
        if len(label.text()) > 20:
            label.setWordWrap(True)
    named = dict(getattr(page, "btn", {}))
    named.update({k: v for k, v in vars(page).items() if isinstance(v, QPushButton)})
    for role, names in ROLES.items():
        for name in names:
            button = named.get(name)
            if button is not None and button.objectName() != "primary":
                button.setProperty("role", role)
    for name in ("b_go",):
        if name in named:
            named[name].setObjectName("primary")
