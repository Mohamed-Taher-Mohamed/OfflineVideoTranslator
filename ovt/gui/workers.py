"""Background threads. The GUI thread never runs ffmpeg/ASR/MT itself."""
import threading

from PySide6.QtCore import QThread, Signal

from .. import debuglog
from ..errors import CancelledError, OVTError

_log = debuglog.get("jobs")


class JobThread(QThread):
    progress = Signal(object)          # ovt.pipeline.Progress
    done = Signal(object)              # ovt.pipeline.JobResult
    failed = Signal(str, str)          # code, message
    cancelled = Signal()

    def __init__(self, options, builder, parent=None):
        super().__init__(parent)
        self.options, self.builder = options, builder
        self.cancel_event = threading.Event()

    def request_cancel(self):
        self.cancel_event.set()

    def run(self):
        last = [None]

        watch = debuglog.HangWatch()

        def prog(p):
            watch.beat()
            st = getattr(p, "stage", None)
            if st != last[0]:                                   # one line per stage change, not per tick
                last[0] = st
                _log.info("job stage -> %s (%s)", st, getattr(p, "message", ""))
            self.progress.emit(p)
        try:
            _log.info("job start: %s", getattr(self.options, "path", self.options))
            watch.beat()
            pl = self.builder(self.options, prog, self.cancel_event)
            res = pl.run(self.options)
            _log.info("job done: outputs=%s warnings=%d", sorted(getattr(res, "outputs", {}) or {}), len(getattr(res, "warnings", []) or []))
            self.done.emit(res)
        except CancelledError:
            _log.info("job cancelled")
            self.cancelled.emit()
        except OVTError as e:
            self.error_trace = debuglog.failure("jobs", e)
            self.failed.emit(e.code, str(e))
        except Exception as e:            # never let a thread die silently
            self.error_trace = debuglog.failure("jobs", e)
            self.failed.emit("internal", "%s: %s" % (type(e).__name__, e))
        finally:
            watch.stop()


class FuncThread(QThread):
    """Run any callable (model import / verify / download) off the GUI thread."""
    ok = Signal(object)
    err = Signal(str, str)
    tick = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        name = getattr(self.fn, "__name__", "task")
        _log.info("background task start: %s", name)
        try:
            res = self.fn()
            _log.info("background task ok: %s", name)
            self.ok.emit(res)
        except OVTError as e:
            self.error_trace = debuglog.failure("tasks", e)
            self.err.emit(e.code, str(e))
        except Exception as e:
            self.error_trace = debuglog.failure("tasks", e)
            self.err.emit("internal", "%s: %s" % (type(e).__name__, e))


class DownloadThread(FuncThread):
    """A FuncThread for downloads: fn(progress, cancel). `amount` carries bytes (done, total; total 0 = unknown)."""
    amount = Signal(object, object)

    def __init__(self, fn, parent=None):
        self.cancel_event = threading.Event()
        last = [None]

        def progress(done, total):
            step = int(200 * done / total) if total else done >> 20
            if step != last[0]:
                last[0] = step
                self.amount.emit(done, total)
        super().__init__(lambda: fn(progress, self.cancel_event), parent)

    def watch(self, bar):
        """Show this download in `bar` (hidden again when the download ends)."""
        bar.setRange(0, 0); bar.setFormat(""); bar.setVisible(True)

        def show(done, total):
            bar.setRange(0, 1000 if total else 0)
            if total:
                bar.setValue(int(1000 * done / total))
            bar.setFormat("%.1f / %.1f MB" % (done / 2**20, total / 2**20) if total else "%.1f MB" % (done / 2**20))
        self.amount.connect(show)
        self.finished.connect(lambda: bar.setVisible(False))


class DubThread(QThread):
    """Runs the whole dubbing job (voices -> mix -> new video) off the GUI thread."""
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, paths, project, engine, cast, mode, keep_original, export_video, out_dir=None, regenerate=None, stems=False, original_db=-18.0, device="cpu", lipsync=False, parent=None):
        super().__init__(parent)
        self.args = dict(paths=paths, project=project, engine=engine, cast=cast, mode=mode, keep_original=keep_original,
                         export_video=export_video, out_dir=out_dir, regenerate=regenerate, stems=stems, original_db=original_db, device=device, lipsync=lipsync)
        self.cancel_event = threading.Event()

    def request_cancel(self):
        self.cancel_event.set()

    def run(self):
        from ..dubbing.job import run_dub
        a = self.args
        _log.info("dubbing start: mode=%s lipsync=%s stems=%s keep_original=%s device=%s regenerate=%s", a.get("mode"), a.get("lipsync"),
                  a.get("stems"), a.get("keep_original"), a.get("device"), sorted(a.get("regenerate") or []))
        last = [""]

        def prog(d, t, m):
            if str(m) != last[0]:
                last[0] = str(m)
                _log.info("dubbing: %s (%s/%s)", m, d, t)
            self.progress.emit(int(d), int(t), str(m))
        try:
            res = run_dub(progress=prog, cancel=self.cancel_event, **self.args)
            _log.info("dubbing done: outputs=%s warnings=%s cast=%s", sorted(res.get("outputs", {})), res.get("warning_counts"), res.get("cast"))
            self.done.emit(res)
        except CancelledError:
            _log.info("dubbing cancelled")
            self.cancelled.emit()
        except OVTError as e:
            debuglog.failure("dubbing", e)
            self.failed.emit(e.code, str(e))
        except Exception as e:
            debuglog.failure("dubbing", e)
            self.failed.emit("internal", "%s: %s" % (type(e).__name__, e))
