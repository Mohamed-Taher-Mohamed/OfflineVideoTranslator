"""First-run / "missing components" window: nothing is downloaded before the button that says so is pressed."""
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QVBoxLayout)

from .. import debuglog
from ..components import components
from ..errors import CancelledError
from .workers import TrackedThread


class SetupThread(TrackedThread):
    started_item = Signal(int)
    amount = Signal(int, object, object)      # row, bytes done, bytes total (object: may exceed 32 bits)
    finished_item = Signal(int, str)          # row, "" = ok, "cancelled", or the error text

    def __init__(self, jobs, parent=None):
        super().__init__(parent)
        self.jobs = jobs                      # [(row, Component)]
        self.cancel_event = threading.Event()

    def run(self):
        for row, comp in self.jobs:
            if self.cancel_event.is_set():
                self.finished_item.emit(row, "cancelled")
                continue
            self.started_item.emit(row)
            last = [-1]

            def progress(done, total, row=row):
                step = int(1000 * done / total) if total else done >> 20
                if step != last[0]:
                    last[0] = step
                    self.amount.emit(row, done, total)
            try:
                comp.install(progress, self.cancel_event)
                self.finished_item.emit(row, "")
            except CancelledError:
                self.finished_item.emit(row, "cancelled")
            except Exception as e:           # one failed item must not stop the others
                debuglog.failure("setup", e)
                self.finished_item.emit(row, str(e) or type(e).__name__)


class SetupDialog(QDialog):
    def __init__(self, ctx, parent=None, items=None):
        super().__init__(parent)
        self.ctx = ctx
        t = ctx.t
        ar = 0 if ctx.i18n.lang == "ar" else 1
        self.items = items if items is not None else components(ctx.paths, ctx.models, ctx.settings)
        self.thread = None
        self.installed_something = False
        self.setWindowTitle(t("setup_title"))
        self.setMinimumWidth(720)
        lay = QVBoxLayout(self)
        note = QLabel(t("setup_note")); note.setWordWrap(True)
        lay.addWidget(note)
        grid = QGridLayout()
        self.checks, self.bars, self.states, self.installed = [], [], [], []
        for row, c in enumerate(self.items):
            here = c.present()
            size = t("setup_size") % c.mb if c.mb else t("setup_size_unknown")
            box = QCheckBox("%s  —  %s" % (c.title[ar], size))
            box.setToolTip(c.license)
            box.setChecked(not here and c.preselected)
            box.setEnabled(not here)
            bar = QProgressBar(); bar.setRange(0, 1000); bar.setValue(1000 if here else 0)
            state = QLabel(t("setup_installed") if here else (t("setup_required") if c.required else ""))
            state.setWordWrap(True)
            grid.addWidget(box, 2 * row, 0, 1, 2)
            grid.addWidget(bar, 2 * row + 1, 0)
            grid.addWidget(state, 2 * row + 1, 1)
            self.checks.append(box); self.bars.append(bar); self.states.append(state); self.installed.append(here)
        grid.setColumnStretch(0, 3); grid.setColumnStretch(1, 2)
        lay.addLayout(grid)
        h = QHBoxLayout()
        self.b_start = QPushButton(t("setup_start")); self.b_cancel = QPushButton(t("setup_cancel"))
        self.b_close = QPushButton(t("setup_close"))
        h.addWidget(self.b_start); h.addWidget(self.b_cancel); h.addStretch(1); h.addWidget(self.b_close)
        lay.addLayout(h)
        self.b_start.clicked.connect(self.start)
        self.b_cancel.clicked.connect(self.cancel)
        self.b_close.clicked.connect(self.reject)
        self.b_cancel.setEnabled(False)

    def start(self):
        if self.thread is not None:
            return
        jobs = [(r, c) for r, c in enumerate(self.items) if self.checks[r].isChecked() and not self.installed[r]]
        if not jobs:
            return
        for r, _ in jobs:
            self.states[r].setText(self.ctx.t("setup_waiting"))
        self.b_start.setEnabled(False); self.b_cancel.setEnabled(True)
        self.thread = SetupThread(jobs)
        self.thread.started_item.connect(lambda r: self.states[r].setText(self.ctx.t("setup_connecting")))
        self.thread.amount.connect(self.on_amount)
        self.thread.finished_item.connect(self.on_item)
        self.thread.finished.connect(self.on_finished)
        self.thread.start()

    def on_amount(self, r, done, total):
        bar = self.bars[r]
        if total:
            bar.setRange(0, 1000)
            bar.setValue(int(1000 * done / total))
            self.states[r].setText("%.1f / %.1f MB" % (done / 2**20, total / 2**20) if done < total
                                   else self.ctx.t("setup_installing"))
        else:
            bar.setRange(0, 0)              # size unknown: moving bar plus the amount received
            self.states[r].setText("%.1f MB" % (done / 2**20))

    def on_item(self, r, error):
        self.bars[r].setRange(0, 1000)
        if not error:
            self.installed[r] = True
            self.installed_something = True
            self.bars[r].setValue(1000)
            self.checks[r].setEnabled(False)
            self.states[r].setText(self.ctx.t("setup_installed"))
        else:
            self.bars[r].setValue(0)
            self.states[r].setText(self.ctx.t("setup_cancelled") if error == "cancelled" else error)

    def on_finished(self):
        self.thread = None
        self.b_start.setEnabled(True); self.b_cancel.setEnabled(False)

    def cancel(self):
        if self.thread is not None:
            self.thread.cancel_event.set()

    def reject(self):
        if self.thread is not None:       # closing while downloading: stop cleanly first
            self.cancel()
            if not self.thread.wait(40000):
                return
        super().reject()
