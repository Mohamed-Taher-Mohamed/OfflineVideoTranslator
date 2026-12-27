"""Single entry point for the packaged program.
  OfflineVideoTranslator.exe              -> GUI
  OfflineVideoTranslator.exe --report     -> FULL DIAGNOSTIC REPORT (asks whether internet tests may run), works even when the window cannot open
  OfflineVideoTranslator.exe --report-net -> same, internet tests included without asking
  OfflineVideoTranslator.exe --diag       -> short system check, saved to logs/diagnostics.txt
  ovt-cli.exe <command> ...               -> the test CLI with a console (same code; `ovt-cli.exe report --net` makes the same report)
If the GUI crashes while starting (the exe has no console, so nothing would be visible), the error is written to
logs/startup-error.txt and shown in a message box."""
import os
import sys
import tempfile
import threading
import traceback
from pathlib import Path


def _box(text: str, title: str = "Offline Video Translator", flags: int = 0x40) -> int:
    """Native message box (no Qt needed, so it works even if Qt is what is broken). flags: 0x40 info, 0x10 error, 0x24 yes/no question."""
    try:
        import ctypes
        return ctypes.windll.user32.MessageBoxW(0, text, title, flags | 0x40000)        # MB_TOPMOST
    except Exception:
        try:
            print(title + ": " + text)
        except Exception:
            pass
        return 0


def _paths():
    from ovt.config import Paths
    return Paths().ensure()


def _open_folder(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(str(path.parent))                              # noqa
    except Exception:
        pass


def run_report(allow_net: bool, ask: bool) -> int:
    from ovt import report
    from ovt.config import Settings
    from ovt.cli import force_utf8_console
    force_utf8_console()
    if ask:
        allow_net = _box("هل تسمح للبرنامج بالاتصال بالإنترنت الآن لاختبار روابط التنزيل؟\n\n"
                         "• نعم: يختبر كل رابط تنزيل (أدق تشخيص لمشاكل تحميل النماذج).\n"
                         "• لا: يفحص الجهاز والمكتبات والنماذج فقط.\n\n"
                         "لا يُرسَل شيء لأي جهة: يُنشأ ملف على جهازك فقط.", "تقرير التشخيص", 0x24) == 6
    paths = _paths()
    wait_title = "تقرير التشخيص — انتظر"
    if sys.platform == "win32":
        threading.Thread(target=lambda: _box("جارٍ إنشاء التقرير…\nقد يستغرق من نصف دقيقة إلى بضع دقائق.\nلا تغلق البرنامج.", wait_title, 0x40), daemon=True).start()
    try:
        zpath = report.build_report(paths, Settings.load(paths), allow_net=allow_net, deep=True)
    finally:
        try:
            import ctypes
            h = ctypes.windll.user32.FindWindowW(None, wait_title)
            if h:
                ctypes.windll.user32.PostMessageW(h, 0x0010, 0, 0)           # WM_CLOSE: dismiss the 'please wait' box
        except Exception:
            pass
    msg = "تم إنشاء التقرير:\n%s\n\nأرسل هذا الملف (zip) كما هو.\nهل تريد فتح المجلد؟" % zpath
    if _box(msg, "تقرير التشخيص", 0x24) == 6:
        _open_folder(zpath)
    try:
        print(zpath)
    except Exception:
        pass
    return 0


def startup_failure(exc: BaseException) -> int:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        folder = _paths().logs
    except Exception:
        folder = Path(tempfile.gettempdir())
    f = folder / "startup-error.txt"
    try:
        from ovt import __version__
        f.write_text("Offline Video Translator %s failed to start\npython %s | frozen=%s | exe=%s\n\n%s" % (
            __version__, sys.version.split()[0], bool(getattr(sys, "frozen", False)), sys.executable, tb), encoding="utf-8")
    except Exception:
        pass
    try:
        from ovt import debuglog
        debuglog.LOGGER.critical("STARTUP FAILURE\n%s", tb)
    except Exception:
        pass
    _box("تعذّر تشغيل البرنامج.\n\nالسبب:\n%s: %s\n\nالتفاصيل الكاملة في الملف:\n%s\n\n"
         "لإنشاء تقرير تشخيص كامل شغّل البرنامج بالأمر:\nOfflineVideoTranslator.exe --report" % (type(exc).__name__, str(exc)[:300], f), "خطأ عند التشغيل", 0x10)
    return 3


def run():
    from ovt.cli import force_utf8_console
    force_utf8_console()
    argv = sys.argv
    if "--report" in argv or "--report-net" in argv:
        try:
            return run_report(allow_net="--report-net" in argv, ask="--report-net" not in argv)
        except BaseException as e:
            return startup_failure(e)
    if "--diag" in argv:
        from ovt.diagnostics import format_report, run_diagnostics
        paths = _paths()
        rep = format_report(run_diagnostics(paths))
        (paths.logs / "diagnostics.txt").write_text(rep, encoding="utf-8")
        try:
            print(rep)
        except Exception:
            pass
        return 0 if "0 failed" in rep.splitlines()[-1] else 4
    if len(argv) > 1 and argv[1] == "--cli":
        from ovt.cli import main
        return main(argv[2:])
    try:
        from ovt.gui.__main__ import main
        return main()
    except Exception as e:                       # an import error, a missing DLL, a broken Qt plugin ... would otherwise be invisible
        return startup_failure(e)


if __name__ == "__main__":
    sys.exit(run())
