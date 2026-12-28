"""One detailed, always-on log (logs/debug.log) so that a problem can be understood AFTER it happened.

What goes in: program start (version, Python, OS, paths), every uncaught exception of any thread (with the full traceback),
every error of a background job (FuncThread / JobThread / DubThread), page navigation, job stages, model operations,
every download (URL, redirects, status, size, errors) and every network window opened or blocked.
It never records media content, transcripts or API keys. Rotating: 3 x 5 MB."""
import datetime
import faulthandler
import logging
import logging.handlers
import os
import platform
import sys
import threading
import traceback
from pathlib import Path

LOGGER = logging.getLogger("ovt")
_state = {"path": None, "hooks": False}
_FMT = "%(asctime)s.%(msecs)03d %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"


def setup(paths, level=logging.DEBUG) -> Path:
    """Idempotent. Returns the log file path (also when the folder is not writable: then logging is a silent no-op)."""
    path = Path(paths.logs) / "debug.log"
    if _state["path"] == str(path):
        return path
    for h in list(LOGGER.handlers):
        if getattr(h, "_ovt", False):
            LOGGER.removeHandler(h)
            h.close()
    LOGGER.setLevel(level)
    LOGGER.propagate = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        h = logging.handlers.RotatingFileHandler(path, maxBytes=5 * 2**20, backupCount=3, encoding="utf-8")
        h.setFormatter(logging.Formatter(_FMT, datefmt="%Y-%m-%d %H:%M:%S"))
        h._ovt = True
        LOGGER.addHandler(h)
    except OSError:
        LOGGER.addHandler(logging.NullHandler())
    _state["path"] = str(path)
    banner(paths)
    return path


def banner(paths) -> None:
    try:
        from . import __version__ as ver
    except Exception:
        ver = "?"
    LOGGER.info("=" * 70)
    LOGGER.info("START version=%s frozen=%s python=%s", ver, bool(getattr(sys, "frozen", False)), sys.version.split()[0])
    LOGGER.info("os=%s machine=%s cpus=%s", platform.platform(), platform.machine(), os.cpu_count())
    LOGGER.info("exe=%s cwd=%s home=%s", sys.executable, os.getcwd(), paths.home)
    LOGGER.info("argv=%s", sys.argv)
    for k in ("OVT_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        if os.environ.get(k):
            LOGGER.info("env %s=%s", k, os.environ[k])


def install_hooks() -> None:
    """Uncaught exceptions (main thread and every other thread) go to the log instead of vanishing (the exe has no console)."""
    if _state["hooks"]:
        return
    _state["hooks"] = True
    prev_exc, prev_thr = sys.excepthook, getattr(threading, "excepthook", None)

    def _exc(tp, val, tb):
        LOGGER.critical("UNCAUGHT %s: %s\n%s", tp.__name__, val, "".join(traceback.format_exception(tp, val, tb)))
        prev_exc(tp, val, tb)

    def _thr(args):
        LOGGER.critical("UNCAUGHT in thread %s: %s: %s\n%s", getattr(args.thread, "name", "?"), args.exc_type.__name__, args.exc_value,
                        "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))
        if prev_thr:
            prev_thr(args)
    sys.excepthook = _exc
    threading.excepthook = _thr


def install_qt_handler() -> None:
    """Qt's own warnings/criticals (missing multimedia backend, style errors...) in the same log."""
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except Exception:
        return
    levels = {QtMsgType.QtDebugMsg: logging.DEBUG, QtMsgType.QtInfoMsg: logging.INFO, QtMsgType.QtWarningMsg: logging.WARNING,
              QtMsgType.QtCriticalMsg: logging.ERROR, QtMsgType.QtFatalMsg: logging.CRITICAL}

    def handler(kind, ctx, msg):
        LOGGER.log(levels.get(kind, logging.INFO), "Qt: %s", msg)
    qInstallMessageHandler(handler)


def get(name: str) -> logging.Logger:
    return logging.getLogger("ovt." + name)


def failure(where: str, exc: BaseException) -> str:
    """Log a caught exception WITH its traceback and return the traceback text (for callers that also show/save it)."""
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    logging.getLogger("ovt." + where).error("%s: %s\n%s", type(exc).__name__, exc, tb)
    return tb


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class HangWatch:
    """If a job reports nothing for `seconds`, write where every thread is standing to logs/hang-stacks.txt.

    A frozen native call (speech model, GPU) raises no error, so this is the only evidence there can be. faulthandler
    runs its own C thread: it still writes when Python itself is stuck."""

    def __init__(self, seconds: float = 300.0):
        self.seconds, self.file = seconds, None
        if _state["path"]:
            try:
                self.file = open(Path(_state["path"]).with_name("hang-stacks.txt"), "w", encoding="utf-8")
            except OSError:
                pass

    def beat(self) -> None:
        if self.file:
            faulthandler.dump_traceback_later(self.seconds, repeat=False, file=self.file)   # re-arms the timer

    def stop(self) -> None:
        if self.file:
            faulthandler.cancel_dump_traceback_later()
            self.file.close()
            self.file = None
