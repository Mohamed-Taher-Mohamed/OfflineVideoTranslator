import os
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
        if missing_required(paths, ctx.models, settings):
            QTimer.singleShot(0, w.open_setup)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
