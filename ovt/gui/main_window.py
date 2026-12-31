import sys

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QApplication, QFrame, QListWidgetItem, QHBoxLayout, QScrollArea, QLabel, QListWidget, QMainWindow, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from .. import netguard
from .context import Ctx
from .i18n import I18n
from .pages_editor import EditorPage
from .pages_home import HomePage
from .pages_dubbing import DubbingPage
from .pages_misc import LogsPage, PrivacyPage
from .pages_models import ModelsPage
from .pages_preview import PreviewPage
from .pages_settings import SettingsPage
from .workers import TrackedThread
from .notify import Notifier
from .theme import palette, stylesheet
from .ui import ACCENTS, PageHeader, icon, polish

NAV = [("nav_home", HomePage), ("nav_editor", EditorPage), ("nav_preview", PreviewPage), ("nav_models", ModelsPage), ("nav_settings", SettingsPage),
       ("nav_logs", LogsPage), ("nav_privacy", PrivacyPage), ("nav_dubbing", DubbingPage)]


class PageStack(QStackedWidget):
    """As tall as the page being SHOWN needs, not as the tallest page (which would make every page scroll)."""

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page else super().minimumSizeHint()

    def hasHeightForWidth(self):
        page = self.currentWidget()
        return bool(page and page.hasHeightForWidth())

    def heightForWidth(self, width):
        page = self.currentWidget()
        return page.heightForWidth(width) if page else -1


class MainWindow(QMainWindow):
    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx
        self.resize(1180, 760)
        self.notifier = Notifier(self, ctx)
        self.build()

    def build(self):
        ctx = self.ctx
        ctx.i18n = I18n(ctx.settings.ui_language)
        app = QApplication.instance()
        app.setLayoutDirection(Qt.RightToLeft if ctx.i18n.rtl else Qt.LeftToRight)
        app.setPalette(palette(ctx.settings.theme))      # custom-painted widgets (timeline) use the palette
        app.setStyleSheet(stylesheet(ctx.settings.theme))
        self.setWindowTitle(ctx.t("app_title"))
        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        self.nav = QListWidget(); self.nav.setObjectName("nav"); self.nav.setFixedWidth(200); self.nav.setIconSize(QSize(22, 22))
        self.stack = PageStack()
        self.pages = {}
        for key, cls in NAV:
            self.nav.addItem(QListWidgetItem(icon(key, ACCENTS[key]), ctx.t(key)))
            page = cls(ctx)
            self.pages[key] = page
            polish(page)
            self.stack.addWidget(page)
        right = QVBoxLayout()
        self.banner = QLabel()
        right.addWidget(self.banner)
        self.header = PageHeader()
        right.addWidget(self.header)
        scroll = self.scroll = QScrollArea()         # a small screen scrolls instead of squeezing controls together
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.stack)
        right.addWidget(scroll, 1)
        self.status = QLabel("")
        self.status.setObjectName("hint")
        right.addWidget(self.status)
        h.addWidget(self.nav)
        h.addLayout(right, 1)
        self.setCentralWidget(root)
        self.nav.currentRowChanged.connect(self.on_nav)
        self.nav.setCurrentRow(0)
        home = self.pages["nav_home"]
        home.open_in_editor.connect(self.open_editor)
        home.open_in_dubbing.connect(self.open_dubbing)
        home.open_in_preview.connect(self.open_preview)
        home.status_message.connect(self.status.setText)
        self.pages["nav_settings"].applied.connect(self.on_settings_applied)
        self.update_banner()

    def on_nav(self, row):
        from .. import debuglog
        debuglog.get("gui").info("page -> %s", NAV[row][0] if 0 <= row < len(NAV) else row)
        self.flush_edits()
        self.stack.setCurrentIndex(row)
        self.stack.updateGeometry()
        self.scroll.verticalScrollBar().setValue(0)
        key = NAV[row][0]
        self.header.set(key, self.ctx.t(key), self.ctx.t("sub_" + key))
        if key in ("nav_editor", "nav_dubbing"):
            self.pages[key].reload_if_changed()
        if key == "nav_settings":
            self.pages[key].fill_models()
        elif key == "nav_privacy" or key == "nav_logs":
            self.pages[key].refresh()
        elif key == "nav_models":
            self.pages[key].refresh()
        elif key == "nav_home":
            self.pages[key].refresh()
        elif key == "nav_dubbing":
            self.pages[key].refresh()

    def update_banner(self):
        off = netguard.is_offline()
        self.banner.setText(self.ctx.t("offline_on") if off else self.ctx.t("offline_off"))
        self.banner.setObjectName("offlineOn" if off else "offlineOff")
        self.banner.style().unpolish(self.banner); self.banner.style().polish(self.banner)

    def open_preview(self, video, subs):
        self.pages["nav_preview"].open_preview(video, subs)
        self.nav.setCurrentRow([k for k, _ in NAV].index("nav_preview"))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "notifier"):
            self.notifier.place()

    def open_setup(self):
        from .setup_dialog import SetupDialog
        dlg = SetupDialog(self.ctx, self)
        dlg.exec()
        busy = self.pages["nav_home"].thread is not None or self.pages["nav_dubbing"].thread is not None
        # rebuild so the pages see the new components; never while a job runs or over unsaved work
        if dlg.installed_something and not busy and self.pages["nav_editor"].confirm_discard() and self.flush_edits():
            self.build()

    def flush_edits(self) -> bool:
        ok = True
        for key in ("nav_editor", "nav_dubbing"):
            page = self.pages.get(key)
            if page is not None:
                ok = page.flush() and ok
        return ok

    def open_dubbing(self, path):
        self.pages["nav_dubbing"].load(path)
        self.nav.setCurrentRow([k for k, _ in NAV].index("nav_dubbing"))

    def open_editor(self, path):
        self.pages["nav_editor"].load(path)
        self.nav.setCurrentRow([k for k, _ in NAV].index("nav_editor"))

    def on_settings_applied(self, rebuild):
        if rebuild:
            busy = self.pages["nav_home"].thread is not None
            editor = self.pages["nav_editor"]
            if not busy and editor.confirm_discard() and self.flush_edits():    # rebuilding drops the loaded pages
                self.build()
                self.nav.setCurrentRow([k for k, _ in NAV].index("nav_settings"))
                return
        self.update_banner()

    def closeEvent(self, e):
        if not self.pages["nav_editor"].confirm_discard():
            e.ignore()
            return
        if not self.pages["nav_dubbing"].flush() and QMessageBox.question(
                self, self.ctx.t("e_unsaved_title"), self.ctx.t("e_unsaved")) != QMessageBox.Yes:
            e.ignore()
            return
        pv = self.pages.get("nav_preview")
        if pv is not None and getattr(pv, "player", None) is not None:
            pv.player.stop()
        home = self.pages["nav_home"]
        if home.thread:
            home.stop_current("pause")
            home.thread.wait(5000)
        TrackedThread.stop_all()
        e.accept()
