import os
import logging
import sys

from PySide6.QtCore import QTimer

from PySide6.QtWidgets import QApplication

from .. import netguard
from ..config import Paths, Settings
from ..media import FFmpeg
from ..models import ModelManager
from ..cli import build_pipeline
from .context import Ctx
from .main_window import MainWindow


MAX_FOLDER_CHARS = 120      # Windows fails to load DLLs near 260 characters; the program's own files add up to ~110


def long_path_folder(executable=None, platform=None):
    """The program folder when it is too deep for Windows to load the program's libraries, else ""."""
    if executable is None:
        if not getattr(sys, "frozen", False):
            return ""
        executable = sys.executable
    if (platform or sys.platform) != "win32":
        return ""
    folder = executable.replace("\\", "/").rsplit("/", 1)[0]
    return folder if len(folder) > MAX_FOLDER_CHARS else ""


def main():
    app = QApplication(sys.argv)
    paths = Paths().ensure()
    settings = Settings.load(paths)
    from .. import debuglog, gpu
    debuglog.setup(paths); debuglog.install_hooks(); debuglog.install_qt_handler()
    debuglog.LOGGER.info("GUI starting: offline_mode=%s device=%s ui=%s", settings.offline_mode, settings.device, settings.ui_language)
    gpu.activate(paths)
    if settings.offline_mode:
        netguard.enable_offline(paths.logs / "network.log")
    ctx = Ctx(paths, settings, ModelManager(paths),
              lambda opts, prog, cancel: build_pipeline(paths, settings, opts, prog, cancel),
              lambda: FFmpeg(paths.engines))
    w = MainWindow(ctx)
    w.show()
    quit_ms = os.environ.get("OVT_SMOKE_QUIT_MS")       # smoke tests: start the real GUI, then close it by itself
    if quit_ms:
        QTimer.singleShot(int(quit_ms), app.quit)
    else:
        from ..components import missing_required
        folder = long_path_folder()
        if folder:
            from PySide6.QtWidgets import QMessageBox
            QTimer.singleShot(0, lambda: QMessageBox.warning(w, ctx.t("path_title"),
                                                             ctx.t("path_too_long") % (len(folder), folder)))
        if missing_required(paths, ctx.models, settings):
            QTimer.singleShot(0, w.open_setup)
    code = app.exec()
    from .workers import TrackedThread
    if not TrackedThread.stop_all(2000):      # e.g. stuck inside a native call: leave without tearing Qt down
        logging.shutdown()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
