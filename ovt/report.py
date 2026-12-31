"""The diagnostic report: ONE zip (REPORT.txt + report.json + logs) that tells where a problem is.

Run it from the program (Logs page -> 'Create diagnostic report'), from the command line (`ovt report`), or by double-clicking
the exe with `--report` (works even when the window cannot open). It checks: the machine, folders and permissions, every
library and DLL, ffmpeg (a real encode into an Arabic-named folder), models and their integrity, settings, the network step by
step for EVERY real download URL (DNS -> TCP -> TLS -> HTTP, redirect chains, clock skew) through the program's own download
code, and a real mini job. Each section is isolated: a crash inside one never stops the others.
Privacy: no media or transcripts; user/computer names and API keys are masked; internet tests run only if the user allows."""
import base64
import ctypes
import datetime
import importlib
import json
import locale
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

from . import __version__, debuglog, gpu, netcheck, netguard

PASS, WARN, FAIL, INFO, SKIP = "PASS", "WARN", "FAIL", "INFO", "SKIP"
MARK = {PASS: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]", INFO: "[INFO]", SKIP: "[SKIP]"}
_NO_WINDOW = {"creationflags": 0x08000000} if sys.platform == "win32" else {}

# the identity ONNX model (x:[1,4] -> y) used to prove that onnxruntime and each execution provider really work
_TINY_ONNX = base64.b64decode("CAg6PwoQCgF4EgF5IghJZGVudGl0eRIBdFoTCgF4Eg4KDAgBEggKAggBCgIIBGITCgF5Eg4KDAgBEggKAggBCgIIBEIECgAQDQ==")


# ------------------------------------------------------------------ helpers
def sanitize(text: str) -> str:
    """Mask the Windows/Linux user name, the computer name and secrets. Applied to EVERYTHING that goes into the zip."""
    s = re.sub(r"(?i)([A-Z]:(?:\\\\|\\)Users(?:\\\\|\\)|/home/|/Users/)([^\\/\s\"']+)", lambda m: m.group(1) + "<user>", text)
    for secret in {os.environ.get("USERNAME", ""), os.environ.get("USER", ""), platform.node()}:
        if secret and len(secret) > 2 and secret.lower() not in ("root", "user", "admin", "localhost"):
            s = re.sub(re.escape(secret), "<name>", s, flags=re.I)
    s = re.sub(r'(?i)\b(authorization\s*[:=]\s*)(?:bearer\s+|basic\s+|token\s+)?[^\s,}"\']+', r'\1<hidden>', s)      # whole header value, scheme included
    s = re.sub(r'(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=\-]{6,}', r'\1 <hidden>', s)                              # a bare "Bearer xyz"
    s = re.sub(r'(?i)("?(?:api[_-]?key|token|password|passwd|secret|access[_-]?key)"?\s*[:=]\s*)("[^"]*"|[^\s,}]+)', r'\1"<hidden>"', s)
    return s


def sanitize_obj(o):
    """Sanitize every string INSIDE a data structure (never regex the serialized JSON: that corrupts it and misses escaped paths)."""
    if isinstance(o, str):
        return sanitize(o)
    if isinstance(o, dict):
        return {sanitize(str(k)): sanitize_obj(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize_obj(v) for v in o]
    return o


def rss_mb() -> float:
    try:
        if sys.platform == "win32":
            class PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC(); c.cb = ctypes.sizeof(PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return c.WorkingSetSize / 2**20
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except Exception:
        return 0.0


def total_ram_gb() -> Optional[float]:
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2**30
        with open("/proc/meminfo") as f:
            return int(f.readline().split()[1]) / 2**20
    except Exception:
        return None


def mb(n) -> str:
    return "%.1f MB" % (n / 2**20)


class Report:
    def __init__(self):
        self.sections: List[Dict] = []
        self.started = time.time()

    def add(self, name, status, lines=None, data=None, seconds=0.0):
        self.sections.append({"name": name, "status": status, "lines": list(lines or []), "data": data or {}, "seconds": round(seconds, 2)})

    def counts(self) -> Dict[str, int]:
        c = {PASS: 0, WARN: 0, FAIL: 0, INFO: 0, SKIP: 0}
        for s in self.sections:
            c[s["status"]] += 1
        return c


def run_section(rep: Report, name: str, fn: Callable, ctx, progress=None):
    if progress:
        progress(name)
    t = time.time()
    debuglog.get("report").info("section %s ...", name)
    try:
        status, lines, data = fn(ctx)
    except Exception as e:
        status, lines, data = FAIL, ["The check itself crashed: %s: %s" % (type(e).__name__, e)] + traceback.format_exc().splitlines(), {}
    rep.add(name, status, lines, data, time.time() - t)
    debuglog.get("report").info("section %s -> %s (%.1fs)", name, status, time.time() - t)


# ------------------------------------------------------------------ sections
def sec_system(c):
    st, L = PASS, []
    frozen = bool(getattr(sys, "frozen", False))
    L.append("program: version %s | frozen exe: %s | python %s (%s-bit)" % (__version__, frozen, sys.version.split()[0], 8 * ctypes.sizeof(ctypes.c_void_p)))
    L.append("os: %s | machine %s | processor: %s | logical CPUs: %s" % (platform.platform(), platform.machine(), platform.processor() or "?", os.cpu_count()))
    if sys.platform == "win32":
        v = sys.getwindowsversion()
        L.append("windows build: %d.%d.%d (DirectML GPU support needs build 18362 = Windows 10 1903 or newer)" % (v.major, v.minor, v.build))
        if v.build < 18362:
            st = WARN; L.append("WARNING: this Windows is older than 10 (1903): GPU acceleration through DirectML will not work.")
        try:
            L.append("running as administrator: %s" % bool(ctypes.windll.shell32.IsUserAnAdmin()))
        except Exception:
            pass
    ram = total_ram_gb()
    L.append("RAM: %s" % ("%.1f GB" % ram if ram else "unknown"))
    if ram and ram < 6:
        st = WARN; L.append("WARNING: less than 6 GB RAM; large speech models and Chatterbox may fail to load.")
    folder = os.path.dirname(sys.executable) if frozen else str(c.paths.home)
    L.append("program folder path: %d characters" % len(folder))
    if sys.platform == "win32" and len(folder) > 120:
        st = WARN; L.append("WARNING: the program folder path is too long for Windows; libraries fail to load. Move it to a short path.")
    for label, p in (("program folder", c.paths.home), ("temp", c.paths.temp)):
        try:
            u = shutil.disk_usage(str(p if Path(p).exists() else Path(p).anchor or "."))
            L.append("disk free for %s (%s): %.1f GB of %.1f GB" % (label, p, u.free / 2**30, u.total / 2**30))
            if u.free < 5 * 2**30:
                st = WARN; L.append("WARNING: less than 5 GB free here; model downloads and exports need space.")
        except Exception as e:
            L.append("disk usage for %s unknown: %s" % (label, e))
    L.append("locale: %s | filesystem encoding: %s | stdout encoding: %s" % (locale.getlocale(), sys.getfilesystemencoding(), getattr(sys.stdout, "encoding", None)))
    L.append("system time (UTC): %s | local: %s" % (datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), datetime.datetime.now().isoformat(timespec="seconds")))
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    non_ascii = [p for p in path_entries if not p.isascii()]
    L.append("PATH: %d entries, %d with non-English characters" % (len(path_entries), len(non_ascii)))
    for k in ("TEMP", "TMP", "OVT_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "HF_HUB_OFFLINE", "HF_ENDPOINT"):
        if os.environ.get(k):
            L.append("env %s=%s" % (k, os.environ[k]))
    return st, L, {"frozen": frozen, "ram_gb": ram}


def _path_items(paths) -> List[Tuple[str, Path]]:
    out = []
    for k in dir(paths):
        if k.startswith("_"):
            continue
        try:
            v = getattr(paths, k)
        except Exception:
            continue
        if isinstance(v, Path):
            out.append((k, v))
    return out


def sec_paths(c):
    st, L = PASS, []
    L.append("executable: %s" % sys.executable)
    for k, p in _path_items(c.paths):
        flags = []
        if not str(p).isascii():
            flags.append("non-English characters in the path")
        if len(str(p)) > 200:
            flags.append("LONG path (%d chars)" % len(str(p)))
        if sys.platform == "win32" and p.drive:
            t = ctypes.windll.kernel32.GetDriveTypeW(p.drive + "\\")
            flags.append({2: "REMOVABLE drive", 4: "NETWORK drive", 5: "CD-ROM"}.get(t, ""))
        ok = "ok"
        try:
            p.mkdir(parents=True, exist_ok=True)
            f = p / (".write-test-%d" % os.getpid())
            f.write_text("x", encoding="utf-8"); f.unlink()
        except Exception as e:
            ok = "NOT WRITABLE: %s" % e
            st = FAIL
        L.append("%-12s %s | write: %s %s" % (k, p, ok, ("| " + "; ".join(x for x in flags if x)) if any(flags) else ""))
    # a real round trip through a folder AND a file with Arabic names
    try:
        d = Path(c.tmp) / "اختبار_تشخيص"
        d.mkdir(parents=True, exist_ok=True)
        f = d / "ملف عربي.txt"
        f.write_text("مرحبا", encoding="utf-8")
        assert f.read_text(encoding="utf-8") == "مرحبا"
        L.append("Arabic-named folder/file round trip: ok")
    except Exception as e:
        st = FAIL; L.append("Arabic-named folder/file round trip FAILED: %s" % e)
    return st, L, {}


def sec_python(c):
    L, data = [], {}
    try:
        from importlib import metadata
        dists = sorted(((d.metadata["Name"] or "?"), d.version) for d in metadata.distributions())
        data["packages"] = dists
        L.append("%d installed distributions recorded (see pip-freeze.txt)." % len(dists))
        if not dists:
            L.append("NOTE: no package metadata found (normal in some packaged builds).")
    except Exception as e:
        L.append("could not list packages: %s" % e)
    L.append("sys.path (first 10): %s" % sys.path[:10])
    if getattr(sys, "frozen", False):
        L.append("_MEIPASS: %s" % getattr(sys, "_MEIPASS", None))
    return INFO, L, data


CORE_IMPORTS = ["numpy", "av", "ctranslate2", "faster_whisper", "sentencepiece", "tokenizers", "onnxruntime", "sherpa_onnx", "cv2", "yaml",
                "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "huggingface_hub"]
OPTIONAL_IMPORTS = ["httpx2", "httpcore2", "hf_xet", "truststore", "anyio"]          # huggingface_hub 2.x network stack
INFO_IMPORTS = ["certifi", "httpx", "requests"]                                     # only reported, absence is normal
OVT_IMPORTS = ["ovt.cli", "ovt.pipeline", "ovt.models", "ovt.downloader", "ovt.netguard", "ovt.gpu", "ovt.report", "ovt.asr.faster_whisper_backend",
               "ovt.translate.ct2_backend", "ovt.diarize.sherpa_backend", "ovt.diarize.split", "ovt.dubbing.job", "ovt.dubbing.render",
               "ovt.dubbing.engines.sherpa_tts", "ovt.dubbing.engines.chatterbox_onnx", "ovt.separation.mdx", "ovt.lipsync.wav2lip",
               "ovt.gui.main_window", "ovt.gui.pages_dubbing", "ovt.gui.pages_models", "ovt.gui.pages_settings"]


def _try_import(name):
    t = time.time()
    try:
        m = importlib.import_module(name)
        return {"ok": True, "version": getattr(m, "__version__", ""), "file": str(getattr(m, "__file__", "")), "seconds": round(time.time() - t, 2)}
    except BaseException as e:                          # SystemExit/ImportError/OSError (DLL load failed) all land here
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc(), "seconds": round(time.time() - t, 2)}


def sec_imports(c):
    st, L, data = PASS, [], {}
    for group, names, bad in (("required", CORE_IMPORTS, FAIL), ("program modules", OVT_IMPORTS, FAIL), ("download stack (huggingface_hub 2.x)", OPTIONAL_IMPORTS, WARN),
                              ("only reported", INFO_IMPORTS, INFO)):
        L.append("-- %s --" % group)
        for n in names:
            r = _try_import(n)
            data[n] = {k: v for k, v in r.items() if k != "trace"}
            if r["ok"]:
                L.append("  ok    %-36s %s %s" % (n, r["version"], ("(%.1fs)" % r["seconds"]) if r["seconds"] > 1 else ""))
            else:
                if bad == FAIL:
                    st = FAIL
                elif bad == WARN and st == PASS:
                    st = WARN
                L.append("  FAIL  %-36s %s" % (n, r["error"]))
                L += ["        " + x for x in r["trace"].strip().splitlines()[-6:]]
    return st, L, data


def sec_native(c):
    st, L, data = PASS, [], {}
    # onnxruntime: a real tiny model on every provider
    try:
        import numpy as np
        import onnxruntime as ort
        provs = ort.get_available_providers()
        L.append("onnxruntime %s providers: %s" % (ort.__version__, provs))
        for p in provs:
            if p in ("AzureExecutionProvider",):
                continue
            try:
                s = ort.InferenceSession(_TINY_ONNX, providers=[p])
                out = s.run(None, {"x": np.arange(4, dtype=np.float32).reshape(1, 4)})[0]
                L.append("  provider %-24s real model run: %s" % (p, "ok" if out.tolist() == [[0.0, 1.0, 2.0, 3.0]] else "WRONG OUTPUT %s" % out))
            except Exception as e:
                if p == "CPUExecutionProvider":
                    st = FAIL
                elif st == PASS:
                    st = WARN
                L.append("  provider %-24s FAILED: %s: %s" % (p, type(e).__name__, str(e)[:300]))
    except Exception as e:
        st = FAIL; L.append("onnxruntime unusable: %s: %s" % (type(e).__name__, e))
    try:
        import ctranslate2
        L.append("ctranslate2 %s | cpu compute types: %s | CUDA devices: %s" % (ctranslate2.__version__, sorted(ctranslate2.get_supported_compute_types("cpu")),
                                                                                  ctranslate2.get_cuda_device_count()))
    except Exception as e:
        st = FAIL; L.append("ctranslate2 unusable: %s: %s" % (type(e).__name__, e))
    try:
        import sherpa_onnx
        sherpa_onnx.FastClusteringConfig()                       # a native object that needs no arguments: proves the C library loaded
        missing = [n for n in ("OfflineSpeakerDiarization", "OfflineTts", "SpeakerEmbeddingExtractor") if not hasattr(sherpa_onnx, n)]
        L.append("sherpa_onnx %s: native library loaded%s (needs 1.x for Arabic voices: %s)" % (
            sherpa_onnx.__version__, (", MISSING classes: %s" % missing) if missing else ", all classes present", sherpa_onnx.__version__.split(".")[0] == "1"))
        if missing:
            st = FAIL
        if sherpa_onnx.__version__.split(".")[0] != "1":
            st = FAIL if st != FAIL else st; L.append("WARNING: sherpa-onnx is not 1.x: Arabic voices cannot speak.")
    except Exception as e:
        st = FAIL; L.append("sherpa_onnx unusable: %s: %s" % (type(e).__name__, e))
    try:
        import cv2
        casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        L.append("opencv %s | face cascade loaded: %s" % (cv2.__version__, not casc.empty()))
        if casc.empty() and st == PASS:
            st = WARN
    except Exception as e:
        if st == PASS:
            st = WARN
        L.append("opencv unusable (only lip-sync needs it): %s: %s" % (type(e).__name__, e))
    try:
        import av
        L.append("PyAV %s" % av.__version__)
    except Exception as e:
        L.append("PyAV: %s" % e)
    try:
        from PySide6 import QtCore
        L.append("Qt %s | PySide6 %s" % (QtCore.qVersion(), __import__("PySide6").__version__))
        from PySide6.QtCore import QCoreApplication
        if QCoreApplication.instance() is not None:
            from PySide6.QtMultimedia import QMediaDevices
            L.append("audio outputs: %s | audio inputs: %s" % ([d.description() for d in QMediaDevices.audioOutputs()], len(QMediaDevices.audioInputs())))
    except Exception as e:
        L.append("Qt multimedia check: %s: %s" % (type(e).__name__, e))
    # every native library of the packaged app must load (a missing dependency shows here with the Windows error text)
    if sys.platform == "win32":
        base = Path(getattr(sys, "_MEIPASS", "") or Path(sys.executable).parent)
        bad, n = [], 0
        for pkg in ("ctranslate2", "onnxruntime", "sherpa_onnx", "cv2", "av.libs", "numpy.libs", "tokenizers"):
            for f in list((base / pkg).rglob("*.dll")) + list((base / pkg).rglob("*.pyd")) if (base / pkg).is_dir() else []:
                n += 1
                try:
                    cookie = os.add_dll_directory(str(f.parent))
                    try:
                        ctypes.WinDLL(str(f))
                    finally:
                        cookie.close()
                except OSError as e:
                    bad.append("%s: %s" % (f.relative_to(base), e))
        L.append("native library scan under %s: %d files tried, %d failed" % (base, n, len(bad)))
        L += ["  FAILED " + b for b in bad[:40]]
        if bad:
            st = FAIL
    return st, L, data


def sec_ffmpeg(c):
    from .media import FFmpeg
    L, st = [], PASS
    ff = FFmpeg(c.paths.engines)
    L.append("ffmpeg: %s | ffprobe: %s" % (ff.ffmpeg, ff.ffprobe))
    for exe in (ff.ffmpeg, ff.ffprobe):
        if not (Path(exe).is_file() or shutil.which(exe)):
            return FAIL, L + ["MISSING: %s is not there. The program cannot read or write any video without it." % exe], {}
    r = subprocess.run([ff.ffmpeg, "-hide_banner", "-version"], capture_output=True, timeout=30, **_NO_WINDOW)
    L.append((r.stdout.decode("utf-8", "replace").splitlines() or ["(no output)"])[0])
    enc = subprocess.run([ff.ffmpeg, "-hide_banner", "-encoders"], capture_output=True, timeout=30, **_NO_WINDOW).stdout.decode("utf-8", "replace")
    have = {e: (" %s " % e) in enc for e in ("libx264", "libopenh264", "h264_mf", "mpeg4", "aac", "libmp3lame")}
    L.append("encoders: %s" % have)
    d = Path(c.tmp) / "اختبار ffmpeg"                                     # a folder with Arabic letters AND a space, like real use
    d.mkdir(parents=True, exist_ok=True)
    out = d / "فيديو تجريبي.mp4"
    t = time.time()
    r = subprocess.run([ff.ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=10", "-f", "lavfi", "-i", "sine=f=440:duration=2",
                        "-c:v", "mpeg4", "-c:a", "aac", "-shortest", "-y", str(out)], capture_output=True, timeout=120, **_NO_WINDOW)
    if r.returncode != 0 or not out.exists():
        return FAIL, L + ["test encode FAILED: " + r.stderr.decode("utf-8", "replace")[-400:]], {}
    L.append("test encode into an Arabic-named path: ok (%.1fs)" % (time.time() - t))
    try:
        info = ff.probe(out)
        L.append("probe: duration %.2fs, audio tracks %d, video %s" % (info.duration, len(info.audio_tracks), info.has_video))
        wav = d / "صوت.wav"
        ff.extract_wav(out, 0, 0.0, 1.0, wav)
        L.append("extract 16 kHz wav: %s bytes" % wav.stat().st_size)
    except Exception as e:
        st = FAIL; L.append("probe/extract FAILED: %s: %s" % (type(e).__name__, e))
    if not (have["libx264"] or have["libopenh264"] or have["h264_mf"]):
        st = WARN if st == PASS else st
        L.append("NOTE: this ffmpeg has no H.264 encoder: lip-sync output falls back to MPEG-4 (larger files, lower quality).")
    return st, L, {"encoders": have}


def sec_gpu(c):
    d = gpu.describe(c.paths)
    L = ["NVIDIA GPUs: %s" % (d["gpus"] or "none found (no NVIDIA driver, or nvidia-smi not available)"),
         "driver ok for CUDA 12: %s | GPU pack ready: %s %s" % (d["driver_ok"], d["pack_ready"], ("missing " + str(d["pack_missing"])) if d["pack_missing"] else ""),
         "onnxruntime providers: %s" % d["onnx_providers"]]
    st = gpu.pack_status(c.paths)
    L.append("pack: cuDNN %s, wanted %s, mismatch=%s" % (st.get("cudnn"), st.get("cudnn_wanted"), st.get("mismatch")))
    try:
        dev, why = gpu.resolve_device(getattr(c.settings, "device", "auto"), c.paths)
        L.append("device setting '%s' resolves to: %s (%s)" % (getattr(c.settings, "device", "auto"), dev, why))
    except Exception as e:
        L.append("device setting '%s' cannot be used: %s" % (getattr(c.settings, "device", "auto"), e))
        return WARN, L, d
    return INFO, L, d


def sec_models(c):
    from .models import ModelManager
    mm = ModelManager(c.paths)
    st, L, data = PASS, [], {"models": []}
    items = mm.list()
    if not items:
        st = WARN; L.append("NO MODELS INSTALLED. Without a speech model and a translation model the program cannot translate a video.")
    for m in items:
        try:
            problems = mm.verify(m["kind"], m["id"], full=c.deep)
        except Exception as e:
            problems = ["verify crashed: %s" % e]
        L.append("%-4s %-28s %9s  license=%s | %s | %s" % (m["kind"], m["id"], mb(m["size_bytes"]), m.get("license", "?"),
                                                           "OK (%s)" % ("sha256 checked" if c.deep else "sizes checked") if not problems else "DAMAGED: " + "; ".join(problems[:4]),
                                                           m.get("path", "")))
        if problems:
            st = FAIL
        data["models"].append({"kind": m["kind"], "id": m["id"], "size": m["size_bytes"], "problems": problems})
    kinds = {m["kind"] for m in items}
    for need, label in (("asr", "speech-to-text (Whisper)"), ("mt", "translation")):
        if need not in kinds:
            if st == PASS:
                st = WARN
            L.append("MISSING: no %s model installed." % label)
    for attr, kind in (("asr_model_id", "asr"), ("mt_model_id", "mt"), ("spk_model_id", "spk")):
        sel = getattr(c.settings, attr, "")
        if sel and not any(m["kind"] == kind and m["id"] == sel for m in items):
            st = FAIL; L.append("settings choose %s='%s' but it is NOT installed." % (attr, sel))
    leftovers = []
    for root in (c.paths.models, c.paths.temp):
        if Path(root).is_dir():
            leftovers += [p for p in Path(root).rglob("*") if p.is_file() and (".part" in p.name or p.name.endswith(".tmp"))][:40]
    for p in leftovers[:20]:
        L.append("unfinished download/temp file: %s (%s, modified %s)" % (p, mb(p.stat().st_size), datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="minutes")))
    if leftovers and st == PASS:
        st = INFO
    return st, L, data


def sec_settings(c):
    import dataclasses
    d = dataclasses.asdict(c.settings) if dataclasses.is_dataclass(c.settings) else dict(vars(c.settings))
    for k in list(d):
        if any(x in k.lower() for x in ("key", "token", "password", "secret")) and d[k]:
            d[k] = "<hidden>"
    L = ["%-22s %r" % (k, v) for k, v in sorted(d.items())]
    st = INFO
    if d.get("offline_mode"):
        L.append("")
        L.append("NOTE: Offline mode is ON (the default): the program will NOT connect to the internet by itself. Downloads happen only in a window you approve.")
    return st, L, d


def sec_netconfig(c):
    import urllib.request
    L, st = [], INFO
    L.append("offline guard active right now: %s" % netguard.is_offline())
    L.append("blocked connection attempts so far: %d" % len(netguard.attempts()))
    for a in netguard.attempts()[-15:]:
        L.append("   " + a)
    L.append("proxies seen by Python: %s" % urllib.request.getproxies())
    L.append("OpenSSL: %s" % ssl.OPENSSL_VERSION)
    vp = ssl.get_default_verify_paths()
    L.append("default CA locations: cafile=%s capath=%s" % (vp.cafile, vp.capath))
    try:
        ctx = ssl.create_default_context()
        stats = ctx.cert_store_stats()
        L.append("trusted root certificates loaded: %s" % stats)
        if not stats.get("x509_ca"):
            st = WARN; L.append("WARNING: NO trusted certificates loaded: every HTTPS download will fail with CERTIFICATE_VERIFY_FAILED.")
    except Exception as e:
        L.append("certificate store check failed: %s" % e)
    try:
        import certifi
        L.append("certifi bundle: %s" % certifi.where())
    except Exception:
        L.append("certifi: not installed (fine: the Windows certificate store is used)")
    return st, L, {}


# ---- the network tests ----
BASE_HOSTS = ["huggingface.co", "github.com", "api.github.com", "raw.githubusercontent.com", "objects.githubusercontent.com",
              "release-assets.githubusercontent.com", "media.githubusercontent.com", "pypi.org", "files.pythonhosted.org", "cdn-lfs.hf.co", "cas-bridge.xethub.hf.co"]


def catalog_probes() -> List[Tuple[str, str, Optional[int]]]:
    """(label, url, expected MB) for EVERY real download of the program."""
    from . import downloader as D
    from .models import ASR_CATALOG
    out = []
    for k, v in ASR_CATALOG.items():
        out.append(("whisper:%s model.bin" % k, "https://huggingface.co/%s/resolve/main/model.bin" % v["repo"], v["approx_mb"]))
    out.append(("speaker segmentation", "%s/%s" % (D.SPK_BASE_URL, D.SPK_SEGMENTATION), 7))
    for k, v in D.SPK_EMBEDDINGS.items():
        out.append(("speaker embedding:%s" % k, "%s/%s" % (D.SPK_BASE_URL, v["file"]), v["approx_mb"]))
    for k, v in D.TTS_CATALOG.items():
        out.append(("voice:%s" % k, "%s/%s" % (D.TTS_BASE_URL, v["file"]), v["approx_mb"]))
    for k, v in D.SEP_CATALOG.items():
        out.append(("separation:%s" % k, v["url"], v["approx_mb"]))
    for k, v in D.LIP_CATALOG.items():
        out.append(("lip-sync:%s" % k, "https://huggingface.co/%s/resolve/main/%s" % (v["repo"], v["file"]), None))
    out.append(("translation index (Argos)", D.ARGOS_INDEX_URL, None))
    return out


def sec_network(c):
    if not c.allow_net:
        return SKIP, ["Internet tests were NOT run (not allowed). Run the report again and answer YES to the internet question",
                      "(or `OfflineVideoTranslator.exe --report-net`) to test every download address."], {}
    st, L, data = PASS, [], {"hosts": {}, "probes": []}
    c.net = data
    with netguard.temporarily_online("diagnostic report: network tests"):
        hosts = list(BASE_HOSTS)
        with ThreadPoolExecutor(6) as ex:
            results = list(ex.map(netcheck.check_host, hosts))
        L.append("-- connection to each host (DNS -> TCP -> TLS) --")
        for r in results:
            data["hosts"][r["host"]] = r
            if r["ok"]:
                L.append("  ok    %-40s %s  %s %s" % (r["host"], ",".join(r["dns"]["addresses"][:2]), r["tls"]["version"], "issuer: " + r["tls"]["issuer"][-40:]))
            else:
                step = r["failed_step"]; info = r[step]
                st = WARN if st == PASS else st
                L.append("  FAIL  %-40s step=%s | %s" % (r["host"], step.upper(), info.get("error")))
                if info.get("cause"):
                    L.append("        cause : %s" % info["cause"])
                    L.append("        advice: %s" % info["advice"])
        L.append("")
        L.append("-- every real download address (first byte, redirects followed by hand) --")
        probes = catalog_probes()
        with ThreadPoolExecutor(6) as ex:
            res = list(ex.map(lambda p: netcheck.probe_url(p[1]), probes))
        extra_hosts, skews = set(), []
        for (label, url, mbs), r in zip(probes, res):
            data["probes"].append({"label": label, "url": url, **{k: v for k, v in r.items() if k != "chain"}, "chain_hosts": [h.get("host") for h in r["chain"]]})
            for h in r["chain"]:
                if h.get("host") and h["host"] not in hosts:
                    extra_hosts.add(h["host"])
            if r.get("server_date"):
                sk = netcheck.clock_skew_seconds(r["server_date"])
                if sk is not None:
                    skews.append(sk)
            chain = " -> ".join("%s(%s)" % (h.get("host"), h.get("status", "ERR")) for h in r["chain"])
            if r["ok"]:
                tot = r.get("total_bytes")
                note = ""
                if tot and mbs and not (0.5 * mbs <= tot / 2**20 <= 1.6 * mbs + 2):
                    note = "  <-- size %.0f MB differs from the expected ~%d MB" % (tot / 2**20, mbs)
                    st = WARN if st == PASS else st
                L.append("  ok    %-30s HTTP %s %s resume=%s %.1fs\n        %s%s" % (label, r["status"], mb(tot) if tot else "size?", r["range_supported"], r["seconds"], chain, note))
            else:
                st = FAIL
                L.append("  FAIL  %-30s %s\n        %s\n        url: %s" % (label, r.get("error"), chain, url))
                if r.get("cause") or r.get("advice"):
                    L.append("        cause: %s | advice: %s" % (r.get("cause", ""), r.get("advice", "")))
        if extra_hosts:
            L.append("")
            L.append("-- hosts reached only through redirects (CDNs) --")
            with ThreadPoolExecutor(6) as ex:
                for r in ex.map(netcheck.check_host, sorted(extra_hosts)):
                    data["hosts"][r["host"]] = r
                    if r["ok"]:
                        L.append("  ok    %s (%s)" % (r["host"], r["tls"]["version"]))
                    else:
                        st = FAIL
                        info = r[r["failed_step"]]
                        L.append("  FAIL  %s step=%s | %s | %s" % (r["host"], r["failed_step"].upper(), info.get("error"), info.get("advice", "")))
        if skews:
            worst = max(skews, key=abs)
            L.append("")
            L.append("PC clock vs server clock: %+.0f s%s" % (worst, "  <-- WRONG CLOCK: this breaks HTTPS certificates; fix the date/time." if abs(worst) > 300 else " (fine)"))
            if abs(worst) > 300:
                st = FAIL
    return st, L, data


def sec_download_code(c):
    """The program's OWN download functions against the real servers (tiny files / listings), not a re-implementation."""
    if not c.allow_net:
        return SKIP, ["Skipped (internet tests not allowed)."], {}
    from . import downloader as D
    st, L = PASS, []
    tmp = Path(c.tmp) / "dl-test"
    tmp.mkdir(parents=True, exist_ok=True)
    with netguard.temporarily_online("diagnostic report: download code"):
        for label, url, check in (
                ("download_file: small file from Hugging Face", "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/config.json",
                 lambda p: isinstance(json.loads(p.read_text(encoding="utf-8")), dict)),
                ("download_file: small file from GitHub raw", D.ARGOS_INDEX_URL, lambda p: p.stat().st_size > 1000)):
            t = time.time()
            try:
                f = D.download_file(url, tmp / re.sub(r"\W+", "_", label), expected_sha256=None)
                good = check(f)
                L.append("  %s  %s  (%d bytes, %.1fs)" % ("ok  " if good else "BAD ", label, f.stat().st_size, time.time() - t))
                st = st if good else FAIL
            except Exception as e:
                st = FAIL
                L.append("  FAIL  %s: %s: %s" % (label, type(e).__name__, e))
                L.append("        " + netcheck.explain(str(e))["advice"])
        for label, fn in (
                ("Hugging Face listing -> Whisper file plan (whisper-tiny)", lambda: D.plan_asr_download(D._hf_json("https://huggingface.co/api/models/Systran/faster-whisper-tiny?blobs=true"))),
                ("Hugging Face listing -> Chatterbox plan", lambda: D.plan_chatterbox_download(D._hf_json("https://huggingface.co/api/models/%s?blobs=true" % D.CHATTERBOX_REPO), "full")),
                ("Hugging Face listing -> Wav2Lip file present", lambda: [f for f in D._hf_json("https://huggingface.co/api/models/%s?blobs=true" % D.LIP_CATALOG["wav2lip-gan"]["repo"])["siblings"]
                                                                          if f["rfilename"] == D.LIP_CATALOG["wav2lip-gan"]["file"]] or (_ for _ in ()).throw(RuntimeError("file not in repo"))),
                ("Argos package index", lambda: D.list_argos_packages()[:3])):
            t = time.time()
            try:
                r = fn()
                L.append("  ok    %s -> %s (%.1fs)" % (label, (("%d files" % len(r)) if hasattr(r, "__len__") else r) if not isinstance(r, dict) else "%d files" % len(r["files"]), time.time() - t))
            except Exception as e:
                st = FAIL
                L.append("  FAIL  %s: %s: %s" % (label, type(e).__name__, str(e)[:300]))
        hf_ok = bool(getattr(c, "net", {}).get("hosts", {}).get("huggingface.co", {}).get("ok"))
        try:                                                  # the OLD route (huggingface_hub): informative only, and only if the host answers at all
            if not hf_ok:
                raise RuntimeError("not tried: huggingface.co is not reachable (see section 11)")
            import huggingface_hub
            t = time.time()
            p = huggingface_hub.hf_hub_download("Systran/faster-whisper-tiny", "config.json", local_dir=str(tmp / "hfhub"))
            L.append("  info  huggingface_hub %s download works too (%s, %.1fs)" % (huggingface_hub.__version__, Path(p).name, time.time() - t))
        except Exception as e:
            L.append("  info  huggingface_hub route: %s: %s (the program no longer uses it for Whisper)" % (type(e).__name__, str(e)[:200]))
    return st, L, {}


def _sine_speech_video(c, ff, d: Path) -> Tuple[Path, str]:
    """A 4 s video whose audio is spoken Arabic if a voice is installed (so the speech model has something real to hear)."""
    audio, kind = None, "tone (no speech: the pipeline should report 'no speech')"
    try:
        import wave
        import numpy as np
        from .dubbing.engines.sherpa_tts import SherpaTTSEngine
        from .models import ModelManager
        eng = SherpaTTSEngine(ModelManager(c.paths))
        v = eng.voices()
        if v:
            x = eng.synthesize("مرحبا بكم في هذا الفيديو. سنتحدث اليوم عن موضوع مهم.", v[0].id)
            audio = d / "speech.wav"
            with wave.open(str(audio), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(eng.sample_rate)
                w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            kind = "Arabic speech made by the installed voice '%s'" % v[0].id
    except Exception:
        audio = None
    out = d / "اختبار كلام.mp4"
    src = ["-i", str(audio)] if audio else ["-f", "lavfi", "-i", "sine=f=300:duration=4"]
    subprocess.run([ff.ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=160x120:r=10:d=6"] + src +
                   ["-c:v", "mpeg4", "-c:a", "aac", "-shortest", "-y", str(out)], capture_output=True, timeout=180, **_NO_WINDOW)
    return out, kind


def sec_smoke(c):
    """Loads every installed model, then runs a REAL mini job end to end. Slow, so only in deep mode."""
    if not c.deep:
        return SKIP, ["Skipped (quick mode). Run the full report to load each model and run a real mini job."], {}
    from .models import ModelManager
    from .media import FFmpeg
    mm = ModelManager(c.paths)
    st, L, data = PASS, [], {}
    dev, _ = (gpu.resolve_device(getattr(c.settings, "device", "auto"), c.paths) if True else ("cpu", ""))
    for m in mm.list():
        t, r0 = time.time(), rss_mb()
        try:
            info = mm.require(m["kind"], m["id"])
            path = Path(info["path"])
            if m["kind"] == "asr":
                from .asr.faster_whisper_backend import FasterWhisperBackend
                FasterWhisperBackend(path, dev, getattr(c.settings, "compute_type", "auto"), beam_size=1)
                what = "Whisper loaded on %s" % dev
            elif m["kind"] == "mt":
                what = "translation package present (loaded during the mini job below)"
            elif m["kind"] == "spk":
                from .diarize.sherpa_backend import SherpaDiarizer
                SherpaDiarizer(str(path / "segmentation.onnx"), str(path / "embedding.onnx"))
                what = "speaker models loaded"
            elif m["kind"] == "tts":
                if info.get("tts_type") == "chatterbox":
                    what = "Chatterbox files present (not loaded here: several GB)"
                else:
                    import numpy as np
                    from .dubbing.engines.sherpa_tts import SherpaTTSEngine
                    eng = SherpaTTSEngine(mm)
                    vid = [v.id for v in eng.voices() if v.id.startswith(m["id"])][0]
                    t1 = time.time()
                    x = eng.synthesize("مرحبا بكم في هذا الفيديو", vid)
                    what = "voice speaks: %.1fs of audio in %.1fs, silent=%s" % (len(x) / eng.sample_rate, time.time() - t1, float(np.abs(x).max()) < 1e-3)
                    if float(np.abs(x).max()) < 1e-3:
                        raise RuntimeError("the voice produced SILENCE")
            elif m["kind"] in ("sep", "lip"):
                from .separation.mdx import make_session, providers_for
                s = make_session(path / "model.onnx", None, providers_for(getattr(c.settings, "device", "auto")))
                what = "ONNX session created on %s" % s.get_providers()[0]
            else:
                what = "nothing to load"
            L.append("  ok    %-4s %-26s %s (%.1fs, +%.0f MB RAM)" % (m["kind"], m["id"], what, time.time() - t, rss_mb() - r0))
        except Exception as e:
            st = FAIL
            L.append("  FAIL  %-4s %-26s %s: %s" % (m["kind"], m["id"], type(e).__name__, str(e)[:300]))
            L += ["        " + x for x in traceback.format_exc().strip().splitlines()[-5:]]
    # the real mini job
    kinds = {m["kind"] for m in mm.list()}
    if {"asr", "mt"} <= kinds:
        L.append("")
        L.append("-- real mini job (extract audio -> speech model -> translation -> subtitles) --")
        try:
            from .cli import build_pipeline
            from .pipeline import JobOptions
            ff = FFmpeg(c.paths.engines)
            d = Path(c.tmp) / "mini job"
            d.mkdir(parents=True, exist_ok=True)
            video, kind = _sine_speech_video(c, ff, d)
            L.append("test video audio: %s" % kind)
            stages: List[str] = []
            opts = JobOptions(input_path=str(video), out_dir=str(d / "out"), target_lang=getattr(c.settings, "target_language", "ar") or "ar",
                              asr_model_id=getattr(c.settings, "asr_model_id", ""), mt_model_id=getattr(c.settings, "mt_model_id", ""))
            t = time.time()
            pl = build_pipeline(c.paths, c.settings, opts, progress=lambda p: stages.append(str(getattr(p, "stage", "")) ) if not stages or stages[-1] != str(getattr(p, "stage", "")) else None)
            res = pl.run(opts)
            L.append("mini job FINISHED in %.1fs | stages: %s | outputs: %s" % (time.time() - t, " > ".join(stages), sorted(res.outputs)))
            for o in sorted(res.outputs.values()):
                if str(o).endswith(".srt") and Path(o).exists():
                    L.append("subtitle file: %d bytes\n%s" % (Path(o).stat().st_size, Path(o).read_text(encoding="utf-8", errors="replace")[:400]))
        except Exception as e:
            L.append("mini job STOPPED: %s: %s" % (type(e).__name__, str(e)[:400]))
            L += ["    " + x for x in traceback.format_exc().strip().splitlines()[-8:]]
            if "speech" not in str(e).lower() and "no speech" not in str(e).lower():       # 'no speech' on a tone is the correct answer
                st = FAIL
    else:
        L.append("The real mini job needs one speech model AND one translation model installed.")
    return st, L, data


def tail(path: Path, n: int) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def sec_logs(c):
    L = []
    for name, n in (("errors.log", 150), ("network.log", 80), ("debug.log", 250)):
        p = Path(c.paths.logs) / name
        if p.exists():
            L.append("===== %s (last %d lines of %s) =====" % (name, n, mb(p.stat().st_size)))
            L.append(tail(p, n))
        else:
            L.append("===== %s: does not exist yet =====" % name)
    return INFO, L, {}


SECTIONS = [("1 system", sec_system), ("2 folders and permissions", sec_paths), ("3 python and packages", sec_python), ("4 libraries (imports)", sec_imports),
            ("5 native libraries and DLLs", sec_native), ("6 ffmpeg", sec_ffmpeg), ("7 graphics card", sec_gpu), ("8 models", sec_models),
            ("9 settings", sec_settings), ("10 network configuration", sec_netconfig), ("11 network tests", sec_network),
            ("12 program download code", sec_download_code), ("13 model loading and real mini job", sec_smoke), ("14 recent logs", sec_logs)]


# ------------------------------------------------------------------ output
FEATURES = {   # host fragment -> what stops working (Arabic: the user reads this first)
    "huggingface.co": "تنزيل نماذج Whisper (التعرف على الكلام) + Chatterbox + مزامنة الشفاه (Wav2Lip)",
    "hf.co": "تنزيل ملفات النماذج الكبيرة من Hugging Face (Whisper وغيره) حتى لو وصل huggingface.co",
    "xethub": "تنزيل ملفات النماذج الكبيرة من Hugging Face (Whisper وغيره) حتى لو وصل huggingface.co",
    "github.com": "تنزيل نماذج المتحدثين والأصوات العربية ونموذج فصل الحوار وفهرس الترجمة",
    "githubusercontent.com": "تنزيل الملفات الفعلية لنماذج المتحدثين والأصوات وفصل الحوار (GitHub يحوّل إليه)",
    "pypi.org": "تنزيل حزمة GPU (CUDA)",
    "pythonhosted.org": "تنزيل حزمة GPU (CUDA)",
}


def impact(rep: Report) -> List[str]:
    """Which features are affected by the hosts that failed (so the reader does not have to guess)."""
    net = next((s["data"] for s in rep.sections if s["name"].endswith("network tests")), {})
    hits = {}
    for host, r in (net.get("hosts") or {}).items():
        if not r.get("ok"):
            for frag, feat in FEATURES.items():
                if frag in host:
                    hits.setdefault(feat, []).append("%s (%s)" % (host, (r.get("failed_step") or "?").upper()))
    out = []
    if hits:
        out.append("ماذا يعني هذا؟  (هذه الميزات لن تعمل حتى يُحلّ حجب المواقع التالية)")
        for feat, hs in hits.items():
            out.append("   - %s   <==   %s" % (feat, ", ".join(sorted(set(hs)))))
    return out


def summarize(rep: Report) -> List[str]:
    """The first screen of the report: every FAIL, then every WARN, in one line each."""
    keys = ("FAIL", "WARN", "MISSING", "DAMAGED", "NOT ", "crashed", "STOPPED", "unusable", "BAD ", "WRONG", "differs", "unfinished", "cause:")
    out = []
    for status in (FAIL, WARN):
        for s in rep.sections:
            if s["status"] == status:
                hits = [l for l in s["lines"] if any(k in l for k in keys)] or s["lines"][:1]
                out.append("%s %s" % (MARK[status], s["name"]))
                out += ["        " + h.strip()[:230] for h in hits[:4]]
    out += [""] + impact(rep) if impact(rep) else []
    return out or ["No failures or warnings were found by these checks. If the program still misbehaves, send debug.log and describe the steps."]


def to_text(rep: Report, header: Dict) -> str:
    c = rep.counts()
    lines = ["OFFLINE VIDEO TRANSLATOR - DIAGNOSTIC REPORT", "=" * 70,
             "created: %s | program %s | took %.0fs | internet tests: %s | full tests: %s" % (header["created"], __version__, time.time() - rep.started,
                                                                                         header["allow_net"], header["deep"]),
             "result: %d OK, %d warnings, %d failures, %d skipped" % (c[PASS] + c[INFO], c[WARN], c[FAIL], c[SKIP]), "",
             "WHAT TO LOOK AT FIRST", "-" * 70] + summarize(rep) + [""]
    for s in rep.sections:
        lines += ["", "%s %s   (%.1fs)" % (MARK[s["status"]], s["name"].upper(), s["seconds"]), "-" * 70] + s["lines"]
    return "\n".join(lines) + "\n"


def build_report(paths, settings, allow_net: bool = False, deep: bool = True, progress: Optional[Callable[[str], None]] = None, out_dir=None) -> Path:
    """Creates <program folder>/diagnostics/OVT-diagnostic-<time>.zip and returns its path. Never raises for a failing check."""
    debuglog.setup(paths)
    tmp = Path(tempfile.mkdtemp(prefix="ovt_report_", dir=str(paths.temp) if Path(paths.temp).is_dir() else None))
    ctx = SimpleNamespace(paths=paths, settings=settings, allow_net=allow_net, deep=deep, tmp=tmp)
    rep = Report()
    try:
        for name, fn in SECTIONS:
            run_section(rep, name, fn, ctx, progress)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        header = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "allow_net": allow_net, "deep": deep}
        out_dir = Path(out_dir or (Path(paths.home) / "diagnostics"))
        out_dir.mkdir(parents=True, exist_ok=True)
        zpath = out_dir / ("OVT-diagnostic-%s.zip" % stamp)
        pip = next((s["data"].get("packages", []) for s in rep.sections if s["name"] == "3 python and packages"), [])
        models_json = next((s["data"] for s in rep.sections if s["name"] == "8 models"), {})
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("REPORT.txt", sanitize(to_text(rep, header)))
            z.writestr("report.json", json.dumps(sanitize_obj({"header": header, "version": __version__, "sections": rep.sections}), ensure_ascii=False, indent=1, default=str))
            z.writestr("pip-freeze.txt", sanitize("\n".join("%s==%s" % p for p in pip)))
            z.writestr("models.json", json.dumps(sanitize_obj(models_json), ensure_ascii=False, indent=1, default=str))
            for f in sorted(Path(paths.logs).glob("*.log*")) + sorted(Path(paths.logs).glob("*.txt")):
                try:
                    z.writestr("logs/" + f.name, sanitize(f.read_text(encoding="utf-8", errors="replace")[-3_000_000:]))
                except OSError:
                    pass
        (Path(paths.logs) / "last_report_path.txt").write_text(str(zpath), encoding="utf-8")
        debuglog.get("report").info("report written: %s", zpath)
        return zpath
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
