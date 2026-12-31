"""Choose how the burned-in subtitles look, then create the video with a progress bar."""
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QDialog, QFontComboBox, QFormLayout, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QSpinBox)

from .notify import notify
from ..outputs import chosen_folder
from .. import burn
from .workers import FuncThread


class BurnDialog(QDialog):
    def __init__(self, ctx, video, cues, parent=None):
        super().__init__(parent)
        t = ctx.t
        self.ctx, self.video, self.cues, self.thread, self.result_path = ctx, video, cues, None, None
        self.setWindowTitle(t("burn_title"))
        self.setMinimumWidth(460)
        f = QFormLayout(self)
        self.cb_font = QFontComboBox(); self.cb_font.setCurrentFont(QFont("Arial"))
        self.sp_size = QSpinBox(); self.sp_size.setRange(18, 120); self.sp_size.setValue(44)
        self.colors = {"color": "#ffffff", "outline": "#000000"}
        self.b_color, self.b_outline = QPushButton(), QPushButton()
        for key, button in (("color", self.b_color), ("outline", self.b_outline)):
            self._swatch(button, self.colors[key])
            button.clicked.connect(lambda _=False, k=key, b=button: self.pick(k, b))
        self.ck_box, self.ck_top = QCheckBox(t("burn_box")), QCheckBox(t("burn_top"))
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); self.bar.setValue(0)
        self.status = QLabel(t("burn_note")); self.status.setWordWrap(True)
        row = QHBoxLayout()
        self.b_go, self.b_cancel = QPushButton(t("burn_start")), QPushButton(t("setup_close"))
        self.b_go.setObjectName("primary")
        row.addWidget(self.b_go); row.addWidget(self.b_cancel)
        f.addRow(t("burn_font"), self.cb_font); f.addRow(t("burn_size"), self.sp_size)
        f.addRow(t("burn_color"), self.b_color); f.addRow(t("burn_outline"), self.b_outline)
        f.addRow(self.ck_box); f.addRow(self.ck_top); f.addRow(self.bar); f.addRow(self.status); f.addRow(row)
        self.b_go.clicked.connect(self.start)
        self.b_cancel.clicked.connect(self.reject)

    @staticmethod
    def _swatch(button, color):
        button.setText(color)
        button.setStyleSheet("background:%s; color:%s;" % (color, "#000" if QColor(color).lightness() > 128 else "#fff"))

    def pick(self, key, button):
        c = QColorDialog.getColor(QColor(self.colors[key]), self)
        if c.isValid():
            self.colors[key] = c.name()
            self._swatch(button, c.name())

    def style_chosen(self) -> burn.Style:
        return burn.Style(self.cb_font.currentFont().family(), self.sp_size.value(), self.colors["color"],
                          self.colors["outline"], self.ck_box.isChecked(), self.ck_top.isChecked())

    def start(self):
        if self.thread is not None:
            return
        import threading
        from pathlib import Path
        cancel = self.cancel_event = threading.Event()
        style, video, cues = self.style_chosen(), Path(self.video), list(self.cues)
        holder = {}
        out_dir = chosen_folder(self.ctx.settings, "video") or str(video.parent)

        def work():
            def progress(done, total):
                holder["thread"].tick.emit(str(int(1000 * done / total)))
            return burn.burn(self.ctx.ffmpeg_factory(), video, cues, style, out_dir, progress, cancel)
        self.thread = holder["thread"] = FuncThread(work)
        self.thread.tick.connect(lambda v: self.bar.setValue(int(v)))
        self.thread.ok.connect(self.on_ok)
        self.thread.err.connect(self.on_err)
        self.b_go.setEnabled(False); self.b_cancel.setText(self.ctx.t("setup_cancel"))
        self.status.setText(self.ctx.t("burn_working"))
        self.thread.start()

    def _finished(self):
        if self.thread is not None:
            self.thread.wait()
            self.thread = None
        self.b_go.setEnabled(True); self.b_cancel.setText(self.ctx.t("setup_close"))

    def on_ok(self, path):
        self._finished()
        self.result_path = path
        self.bar.setValue(1000)
        self.status.setText("%s: %s" % (self.ctx.t("e_saved"), path))
        notify(self, "%s\n%s" % (self.ctx.t("e_saved"), path))

    def on_err(self, *error):
        self._finished()
        self.bar.setValue(0)
        self.status.setText(str(error[-1]) if error else "")
        if error and not self.cancel_event.is_set():
            notify(self, str(error[-1]), "error")

    def reject(self):
        if self.thread is not None:            # first press cancels the running job; the window stays
            self.cancel_event.set()
            return
        super().reject()
