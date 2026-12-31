"""Notices for every finished or failed operation: a card inside the window, a sound, and a Windows notification
when the window is not in front."""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QSystemTrayIcon, QToolButton, QVBoxLayout

from .ui import ACCENTS, icon

COLORS = {"ok": "#22a06b", "error": "#e5484d", "info": "#3b82f6"}


class _Card(QFrame):
    def __init__(self, parent, text, level):
        super().__init__(parent)
        self.setObjectName("toast")
        self.setStyleSheet("QFrame#toast { border:1px solid %s; border-radius:10px; } QFrame#toast QLabel { border:none; }"
                           % COLORS[level])
        h = QHBoxLayout(self)
        dot = QLabel("●"); dot.setStyleSheet("color:%s; font-size:16px;" % COLORS[level])
        self.label = QLabel(text); self.label.setWordWrap(True)
        close = QToolButton(); close.setText("×"); close.clicked.connect(self.hide)
        h.addWidget(dot); h.addWidget(self.label, 1); h.addWidget(close)


class Notifier:
    MAX = 3

    def __init__(self, window, ctx):
        self.window, self.ctx = window, ctx
        self.cards, self.history, self.tray = [], [], None

    def show(self, text: str, level: str = "ok"):
        self.history.append((level, text))
        del self.history[:-100]
        card = _Card(self.window, text if len(text) < 260 else text[:257] + "…", level)
        self.cards.append(card)
        while len(self.cards) > self.MAX:
            self.cards.pop(0).deleteLater()
        card.show(); card.raise_()
        self.place()
        # an error stays until closed; the rest leave by themselves
        if level != "error":
            QTimer.singleShot(7000, card, card.hide)
        if self.ctx.settings.notify_done and level != "info":
            QApplication.beep()
            if not self.window.isActiveWindow():
                QApplication.alert(self.window, 0)
                if QSystemTrayIcon.isSystemTrayAvailable():
                    if self.tray is None:
                        self.tray = QSystemTrayIcon(icon("nav_home", ACCENTS["nav_home"]), self.window)
                    self.tray.show()
                    self.tray.showMessage(self.ctx.t("app_title"), text)
                    QTimer.singleShot(8000, self.tray, self.tray.hide)

    def place(self):
        width = min(440, max(240, self.window.width() - 260))
        y = self.window.height() - 36
        for card in reversed(self.cards):
            card.setFixedWidth(width)
            card.adjustSize()
            y -= card.height() + 8
            card.move(14, max(8, y))


def notify(widget, text: str, level: str = "ok"):
    """Usable from any page or dialog; does nothing when it is not inside the main window (tests)."""
    w = widget
    while w is not None:
        if hasattr(w, "notifier"):
            w.notifier.show(text, level)
            return
        w = w.parentWidget()
