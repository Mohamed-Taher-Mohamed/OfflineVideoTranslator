"""System self-check. Each check really exercises the component (no 'import succeeded' = OK shortcuts
where a cheap real call is possible). Used by the GUI (Logs page), `ovt diag` and `OfflineVideoTranslator.exe --diag`."""
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Tuple

Check = Tuple[str, bool, str]


def _try(name, fn) -> Check:
    try:
        return (name, True, str(fn()))
    except Exception as e:                       # a failing check must never crash the report
        return (name, False, "%s: %s" % (type(e).__name__, str(e)[:240]))


def run_diagnostics(paths) -> List[Check]:
    out: List[Check] = []

    out.append(("platform", True, "%s | python %s | frozen=%s" % (platform.platform(), platform.python_version(),
                                                                    getattr(sys, "frozen", False))))

    def folders():
        for d in (paths.models, paths.settings, paths.output, paths.logs, paths.temp):
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".write_test"
            probe.write_text("x", encoding="utf-8"); probe.unlink()
        return "all data folders writable under %s" % paths.home
    out.append(_try("writable folders", folders))

    def arabic_path():
        d = Path(tempfile.mkdtemp(prefix="ovt_")) / "مجلد عربي بمسافات"
        d.mkdir(); f = d / "ملف اختبار.txt"
        f.write_text("مرحبا", encoding="utf-8")
        ok = f.read_text(encoding="utf-8") == "مرحبا"
        shutil.rmtree(d.parent, ignore_errors=True)
        if not ok:
            raise RuntimeError("round-trip failed")
        return "Arabic file names with spaces OK"
    out.append(_try("arabic paths", arabic_path))

    def ffmpeg():
        from .media import FFmpeg
        ff = FFmpeg(paths.engines)
        v = subprocess.run([ff.ffmpeg, "-version"], capture_output=True, timeout=30).stdout.decode("utf-8", "replace").splitlines()[0]
        tmp = Path(tempfile.mkdtemp(prefix="ovt_")) / "t.wav"
        r = subprocess.run([ff.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=1", str(tmp)], capture_output=True, timeout=60)
        if r.returncode != 0 or not tmp.exists():
            raise RuntimeError("ffmpeg cannot encode: " + r.stderr.decode("utf-8", "replace")[:150])
        info = ff.probe(tmp)
        shutil.rmtree(tmp.parent, ignore_errors=True)
        return "%s | probe+encode OK (%.1fs)" % (v[:60], info.duration)
    out.append(_try("ffmpeg/ffprobe", ffmpeg))

    def ct2():
        import ctranslate2
        return "ctranslate2 %s | cpu types: %s | cuda devices: %d" % (
            ctranslate2.__version__, ",".join(sorted(ctranslate2.get_supported_compute_types("cpu"))),
            ctranslate2.get_cuda_device_count())
    out.append(_try("ctranslate2 (engine)", ct2))

    def gpu_info():                                   # informational: never a failure (the program runs on the CPU anyway)
        from . import gpu
        d = gpu.describe(paths)
        g = d["gpus"][0] if d["gpus"] else None
        dev, why = gpu.resolve_device("auto", paths)
        return "%s | GPU pack: %s | onnxruntime providers: %s | 'auto' would use: %s (%s)" % (
            ("%s %d MB driver %s" % (g["name"], g["vram_mb"], g["driver"])) if g else "no NVIDIA GPU",
            "ready" if d["pack_ready"] else "not installed", ",".join(d["onnx_providers"]) or "-", dev, why)
    out.append(_try("GPU", gpu_info))

    def spm():
        try:
            import sentencepiece
        except ImportError as e:
            if sys.platform == "win32":
                import importlib.machinery
                from .winlibs import explain_dll_failure
                spec = importlib.machinery.PathFinder.find_spec("sentencepiece", [os.path.join(getattr(sys, "_MEIPASS", ""), "")]
                                                                  + list(sys.path))
                pyds = []
                if spec and spec.submodule_search_locations:
                    for loc in spec.submodule_search_locations:
                        pyds += [os.path.join(loc, f) for f in os.listdir(loc) if f.startswith("_sentencepiece") and f.endswith(".pyd")]
                if pyds:
                    raise ImportError(explain_dll_failure(pyds[0], e)) from e
            raise
        return "sentencepiece %s" % sentencepiece.__version__
    out.append(_try("sentencepiece (tokenizer)", spm))

    def sherpa():
        import sherpa_onnx
        ver = getattr(sherpa_onnx, "__version__", "0")
        if int(ver.split(".")[0]) >= 2:
            raise RuntimeError("sherpa-onnx %s: the Arabic voices need 1.x (2.0 removed the espeak phonemizer); see requirements.txt" % ver)
        return "sherpa-onnx %s (speaker detection + Arabic voices)" % ver
    out.append(_try("sherpa-onnx (speakers)", sherpa))

    def fw():
        import faster_whisper
        return "faster-whisper %s" % faster_whisper.__version__
    out.append(_try("faster-whisper (speech)", fw))

    def guard():
        import socket
        from . import netguard
        was = netguard.is_offline()
        netguard.enable_offline(paths.logs / "network.log")
        try:
            try:
                socket.create_connection(("93.184.216.34", 80), timeout=2).close()
            except Exception as e:
                if e.__class__.__name__ != "OfflineViolation":
                    raise RuntimeError("connection failed for another reason: %r" % e)
                return "external connection blocked by offline guard"
            raise RuntimeError("external connection was NOT blocked")
        finally:
            if not was:
                netguard.disable_offline()
    out.append(_try("offline guard", guard))

    def models():
        from .models import ModelManager
        ms = ModelManager(paths).list()
        asr = [m["id"] for m in ms if m["kind"] == "asr"]
        mt = [m["id"] for m in ms if m["kind"] == "mt"]
        if not asr or not mt:
            raise RuntimeError("missing models -> speech: %s | translation: %s (import them on the Models page)" % (asr or "none", mt or "none"))
        return "speech: %s | translation: %s" % (", ".join(asr), ", ".join(mt))
    out.append(_try("models installed", models))

    from .config import Settings
    from .models import ModelManager
    settings, mm = Settings.load(paths), ModelManager(paths)

    def program_path():
        folder = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else str(paths.home)
        if sys.platform == "win32" and len(folder) > 120:
            raise RuntimeError("the program folder path is %d characters long; Windows fails to load libraries. "
                               "Move it to a short path" % len(folder))
        return "%d characters" % len(folder)
    out.append(_try("program folder path", program_path))

    def video_tools():
        from .media import FFmpeg
        ff = FFmpeg(paths.engines)
        filters = subprocess.run([ff.ffmpeg, "-hide_banner", "-filters"], capture_output=True, timeout=60).stdout.decode("utf-8", "replace")
        if " ass " not in filters:
            raise RuntimeError("this FFmpeg cannot burn subtitles (no libass)")
        return "burned-in subtitles available"
    out.append(_try("subtitle burning", video_tools))

    def model_files():
        bad = []
        for m in mm.list():
            problems = mm.verify(m["kind"], m["id"], full=False)
            if problems:
                bad.append("%s: %s" % (m["id"], problems[0]))
        if bad:
            raise RuntimeError("; ".join(bad)[:220])
        return "%d installed, files complete" % len(mm.list())
    out.append(_try("model files", model_files))

    def translation():
        if settings.mt_engine == "llm":
            return "skipped: the AI server is selected (use 'test connection' in Settings)"
        if not mm.list("mt"):
            return "skipped: no translation model installed"
        from .cli import build_pipeline
        from .pipeline import JobOptions
        translator = build_pipeline(paths, settings, JobOptions(input_path="", mt_model_id=settings.mt_model_id)).translator_factory()
        try:
            text = translator.translate(["Good morning, how are you?"], "en", "ar")[0]
        finally:
            translator.close()
        if not any("\u0621" <= c <= "\u064a" for c in text):
            raise RuntimeError("the translation is not Arabic: %r" % text[:60])
        return "en -> ar works: %s" % text[:50]
    out.append(_try("translation test", translation))

    def speech():
        if not mm.list("asr"):
            return "skipped: no speech model installed"
        from .cli import build_pipeline
        from .pipeline import JobOptions
        model = settings.asr_model_id or mm.list("asr")[0]["id"]
        backend = build_pipeline(paths, settings, JobOptions(input_path="", asr_model_id=model)).asr_factory()
        return "%s loads on %s" % (model, getattr(backend, "device", "cpu"))
    out.append(_try("speech model loads", speech))

    def voice():
        if not mm.list("tts"):
            return "skipped: no Arabic voice installed"
        from .dubbing.engines.multi import default_engine
        engine = default_engine(paths, mm)
        voices = engine.voices()
        if not voices:
            raise RuntimeError("a voice is installed but none can be loaded")
        samples = engine.synthesize("مرحبا", voices[0].id)
        if not len(samples) or float(abs(samples).max()) < 0.01:
            raise RuntimeError("the voice produced silence")
        return "%d voices; test sentence spoken" % len(voices)
    out.append(_try("Arabic voice test", voice))

    def destinations():
        from .outputs import KINDS, chosen_folder
        for kind in KINDS:
            d = chosen_folder(settings, kind)
            if d:
                probe = Path(d) / ".ovt_write_test"
                Path(d).mkdir(parents=True, exist_ok=True)
                probe.write_text("x", encoding="utf-8"); probe.unlink()
        return "chosen save folders are writable"
    out.append(_try("save folders", destinations))

    def disk():
        free = shutil.disk_usage(str(paths.home)).free
        return "%.1f GB free where the program lives" % (free / 2**30)
    out.append(_try("disk space", disk))
    return out


# check name -> (Arabic title, what the user can do when it fails)
ADVICE = {
    "writable folders": ("الكتابة في فولدرات البرنامج", "انقل البرنامج خارج Program Files أو القرص المحمي."),
    "arabic paths": ("الأسماء العربية", "جرّب فولدر باسم إنجليزي."),
    "ffmpeg/ffprobe": ("FFmpeg (قراءة الفيديو)", "من «إدارة النماذج» اضغط «تحميل المكونات الناقصة»."),
    "sentencepiece (tokenizer)": ("مكتبة الترجمة", "انقل البرنامج إلى مسار قصير مثل C:\\OVT، وثبّت Visual C++ Redistributable."),
    "offline guard": ("وضع Offline", "أرسل التقرير الكامل."),
    "models installed": ("النماذج الأساسية", "حمّل نموذج كلام ونموذج ترجمة من «إدارة النماذج»."),
    "disk space": ("مساحة القرص", "فرّغ مساحة على القرص."),
    "program folder path": ("طول مسار البرنامج", "اقفل البرنامج وانقل فولدره كله إلى C:\\OVT."),
    "subtitle burning": ("حرق الترجمة في الفيديو", "احذف مجلد engines ثم حمّل FFmpeg من «تحميل المكونات الناقصة»."),
    "model files": ("سلامة ملفات النماذج", "احذف النموذج المذكور وحمّله من جديد."),
    "translation test": ("تجربة ترجمة حقيقية", "راجع طول مسار البرنامج، أو أعد تحميل نموذج الترجمة."),
    "speech model loads": ("تحميل نموذج الكلام", "اختر نموذجًا أصغر (whisper-small)، أو أعد تحميله."),
    "Arabic voice test": ("تجربة صوت عربي", "احذف الصوت وحمّله من جديد."),
    "save folders": ("أماكن الحفظ", "غيّر المجلد من «الإعدادات ← أماكن حفظ الملفات»."),
}


def format_arabic(checks: List[Check]) -> str:
    bad = [c for c in checks if not c[1]]
    lines = ["وُجدت %d مشكلة — تظهر أولًا" % len(bad) if bad else "كل الفحوص سليمة", ""]
    for name, ok, detail in bad + [c for c in checks if c[1]]:
        title, advice = ADVICE.get(name, (name, ""))
        lines.append("%s %s" % ("✔" if ok else "✖", title))
        if not ok:
            lines.append("    الحل: %s" % advice)
            lines.append("    التفاصيل: %s" % detail)
    return "\n".join(lines)


def format_report(checks: List[Check]) -> str:
    lines = []
    for name, ok, detail in checks:
        lines.append("[%s] %-26s %s" % ("PASS" if ok else "FAIL", name, detail))
    bad = sum(1 for _, ok, _ in checks if not ok)
    lines.append("")
    lines.append("RESULT: %d passed, %d failed" % (len(checks) - bad, bad))
    return "\n".join(lines)
