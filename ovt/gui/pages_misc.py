import socket
import shutil
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QMessageBox, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from .notify import notify
from .flow import FlowLayout
from .. import netguard
from ..errors import OfflineViolation


def read_tail(path: Path, limit=200_000) -> str:
    try:
        data = Path(path).read_bytes()[-limit:]
        return data.decode("utf-8", "replace")
    except OSError:
        return ""


class LogsPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.file = ctx.paths.logs / "errors.log"
        t = ctx.t
        lay = QVBoxLayout(self)
        row = FlowLayout()
        self.b_ref, self.b_exp, self.b_clr = QPushButton(t("l_refresh")), QPushButton(t("l_export")), QPushButton(t("l_clear"))
        self.b_diag = QPushButton(t("l_diag"))
        self.b_report = QPushButton(t("l_report")); self.b_report.setObjectName("primary")
        self.b_open_rep = QPushButton(t("l_open_report")); self.b_open_rep.setEnabled(False)
        self.cb_log = QComboBox(); self.cb_log.addItem(t("l_errors_log"), "errors.log"); self.cb_log.addItem(t("l_debug_log"), "debug.log")
        self.report_path, self._rep_thread, self._rep_stage = None, None, [""]
        for b in (self.b_report, self.b_open_rep, self.b_diag, self.b_ref, self.b_exp, self.b_clr):
            row.addWidget(b)
        row.addWidget(self.cb_log)

        lay.addLayout(row)
        self.view = QPlainTextEdit(); self.view.setReadOnly(True)
        lay.addWidget(self.view, 1)
        self.b_ref.clicked.connect(self.refresh)
        self.b_diag.clicked.connect(self.check_system)
        self.b_report.clicked.connect(lambda: self.make_report(None))
        self.b_open_rep.clicked.connect(self.open_report_folder)
        self.cb_log.currentIndexChanged.connect(self.switch_log)
        self._rep_timer = QTimer(self); self._rep_timer.setInterval(700); self._rep_timer.timeout.connect(self._rep_tick)
        self.b_exp.clicked.connect(self.export)
        self.b_clr.clicked.connect(self.clear)
        self.refresh()

    def refresh(self):
        self.view.setPlainText(read_tail(self.file) or self.ctx.t("l_empty"))

    def switch_log(self):
        self.file = self.ctx.paths.logs / self.cb_log.currentData()
        self.refresh()

    def make_report(self, allow_net=None):
        """The full diagnostic report (zip). Asks before any internet test: the program never goes online without approval."""
        from ..report import build_report
        from .workers import FuncThread
        if self._rep_thread is not None:
            return
        if allow_net is None:                                   # the button: ask first
            a = QMessageBox.question(self, self.ctx.t("l_report"), self.ctx.t("l_report_net"), QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if a == QMessageBox.Cancel:
                return
            allow_net = (a == QMessageBox.Yes)
        self.b_report.setEnabled(False)
        self._rep_stage[0] = ""
        paths, settings, stage = self.ctx.paths, self.ctx.settings, self._rep_stage
        report_dir = settings.dir_report or None

        def work():
            return str(build_report(paths, settings, out_dir=report_dir, allow_net=bool(allow_net), deep=True, progress=lambda n: stage.__setitem__(0, n)))
        self._rep_thread = FuncThread(work)
        self._rep_thread.ok.connect(self._rep_done)
        self._rep_thread.err.connect(self._rep_err)
        self._rep_timer.start()
        self._rep_thread.start()

    def _rep_tick(self):
        self.view.setPlainText(self.ctx.t("l_report_working") + "\n\n" + (self._rep_stage[0] or "…"))

    def _rep_done(self, path):
        self._rep_timer.stop(); self._rep_thread = None
        self.report_path = path
        self.b_report.setEnabled(True); self.b_open_rep.setEnabled(True)
        self.view.setPlainText(self.ctx.t("l_report_done") % path)
        notify(self, self.ctx.t("n_report_done") % path)

    def _rep_err(self, code, msg):
        self._rep_timer.stop(); self._rep_thread = None
        self.b_report.setEnabled(True)
        self.view.setPlainText("[%s] %s" % (code, msg))

    def open_report_folder(self):
        if self.report_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.report_path).parent)))

    def run_diag(self):
        from ..diagnostics import run_diagnostics
        return self.show_diag(run_diagnostics(self.ctx.paths))

    def show_diag(self, checks):
        from ..diagnostics import format_arabic, format_report
        english = format_report(checks)
        arabic = self.ctx.i18n.lang == "ar"
        self.view.setPlainText(format_arabic(checks) if arabic else english)
        try:
            (self.ctx.paths.logs / "diagnostics.txt").write_text(format_arabic(checks) + "\n\n" + english, encoding="utf-8")
        except OSError:
            pass
        return english

    def check_system(self):
        """The button: loading models takes time, so never on the window's own thread."""
        from ..diagnostics import run_diagnostics
        from .workers import FuncThread
        if getattr(self, "_diag", None) is not None:
            return
        paths = self.ctx.paths
        self.view.setPlainText(self.ctx.t("l_checking"))
        self._diag = FuncThread(lambda: run_diagnostics(paths))

        def done(checks):
            self._diag = None
            self.show_diag(checks)
            bad = sum(1 for c in checks if not c[1])
            notify(self, self.ctx.t("l_problems") % bad if bad else self.ctx.t("l_all_ok"), "error" if bad else "ok")

        def failed(*error):
            self._diag = None
            self.view.setPlainText(str(error[-1]))
        self._diag.ok.connect(done)
        self._diag.err.connect(failed)
        self._diag.start()

    def export_to(self, dest):
        shutil.copyfile(self.file, dest) if self.file.exists() else Path(dest).write_text("", encoding="utf-8")

    def export(self):
        f, _ = QFileDialog.getSaveFileName(self, self.ctx.t("l_export"), "ovt-errors.log", "Log (*.log *.txt)")
        if f:
            self.export_to(f)

    def clear(self):
        self.file.unlink(missing_ok=True)
        self.refresh()


class PrivacyPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        t = ctx.t
        lay = QVBoxLayout(self)
        txt = QLabel(t("p_text")); txt.setWordWrap(True)
        self.lbl_off = QLabel()
        lay.addWidget(txt); lay.addWidget(self.lbl_off)
        row = FlowLayout()
        self.b_test = QPushButton(t("p_test")); self.b_jobs = QPushButton(t("p_clear_jobs")); self.b_tmp = QPushButton(t("p_clear_temp"))
        for b in (self.b_test, self.b_jobs, self.b_tmp):
            row.addWidget(b)

        lay.addLayout(row)
        self.res = QLabel(""); lay.addWidget(self.res)
        hint = QLabel(t("p_jobs_note")); hint.setObjectName("hint"); hint.setWordWrap(True); lay.addWidget(hint)
        lay.addWidget(QLabel(t("p_net_log")))
        self.view = QPlainTextEdit(); self.view.setReadOnly(True); lay.addWidget(self.view, 1)
        self.b_test.clicked.connect(self.test_block)
        self.b_jobs.clicked.connect(lambda: self.wipe(ctx.paths.temp / "jobs"))
        self.b_tmp.clicked.connect(lambda: self.wipe(ctx.paths.temp))
        self.refresh()

    def refresh(self):
        off = netguard.is_offline()
        self.lbl_off.setText(self.ctx.t("offline_on") if off else self.ctx.t("offline_off"))
        self.lbl_off.setObjectName("offlineOn" if off else "offlineOff")
        self.lbl_off.style().unpolish(self.lbl_off); self.lbl_off.style().polish(self.lbl_off)
        self.view.setPlainText(read_tail(self.ctx.paths.logs / "network.log"))

    def test_block(self) -> bool:
        """Really tries to open an outside connection; returns True when it was blocked."""
        try:
            socket.create_connection(("93.184.216.34", 80), timeout=2).close()
            self.res.setText(self.ctx.t("p_test_open")); blocked = False
        except OfflineViolation:
            self.res.setText(self.ctx.t("p_test_blocked")); blocked = True
        except OSError:
            self.res.setText(self.ctx.t("p_test_blocked") + " (no route)"); blocked = True
        self.refresh()
        return blocked

    def wipe(self, d: Path):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        self.res.setText(self.ctx.t("p_done"))
