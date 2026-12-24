"""Background threads. The GUI thread never runs ffmpeg/ASR/MT itself."""
import threading

from PySide6.QtCore import QThread, Signal

from ..errors import CancelledError, OVTError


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
        try:
            pl = self.builder(self.options, self.progress.emit, self.cancel_event)
            self.done.emit(pl.run(self.options))
        except CancelledError:
            self.cancelled.emit()
        except OVTError as e:
            self.failed.emit(e.code, str(e))
        except Exception as e:            # never let a thread die silently
            import traceback
            self.failed.emit("internal", "%s: %s" % (type(e).__name__, e))
            self.error_trace = traceback.format_exc()


class FuncThread(QThread):
    """Run any callable (model import / verify / download) off the GUI thread."""
    ok = Signal(object)
    err = Signal(str, str)
    tick = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.ok.emit(self.fn())
        except OVTError as e:
            self.err.emit(e.code, str(e))
        except Exception as e:
            self.err.emit("internal", "%s: %s" % (type(e).__name__, e))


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
        try:
            self.done.emit(run_dub(progress=lambda d, t, m: self.progress.emit(int(d), int(t), str(m)), cancel=self.cancel_event, **self.args))
        except CancelledError:
            self.cancelled.emit()
        except OVTError as e:
            self.failed.emit(e.code, str(e))
        except Exception as e:
            self.failed.emit("internal", "%s: %s" % (type(e).__name__, e))
