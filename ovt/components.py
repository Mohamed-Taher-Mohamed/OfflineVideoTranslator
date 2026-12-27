"""What the program needs besides its own files, whether it is installed, and how to get it (only when asked)."""
import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from . import downloader, netguard
from .errors import MediaError, ModelIntegrityError, OVTError
from .media import FFmpeg, _NO_WINDOW
from .models import ASR_CATALOG

# A release branch, not the daily "master": LGPL, shared libraries (the smaller package).
FFMPEG_BASE_URL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest"
FFMPEG_ZIP = "ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip"


def ffmpeg_ready(paths) -> bool:
    """Found AND able to start: exe files copied without their DLLs do not count."""
    try:
        ff = FFmpeg(paths.engines)
        return all(subprocess.run([exe, "-version"], capture_output=True, timeout=20, stdin=subprocess.DEVNULL,
                                  **_NO_WINDOW).returncode == 0 for exe in (ff.ffmpeg, ff.ffprobe))
    except (MediaError, OSError, subprocess.SubprocessError):
        return False


def download_ffmpeg(paths, progress: Optional[Callable] = None, cancel=None, base_url: str = FFMPEG_BASE_URL) -> dict:
    """Download the zip, check it against the publisher's checksum list, put the programs and DLLs in engines/."""
    tmp = paths.temp / "ffmpeg-setup"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with netguard.temporarily_online("download FFmpeg"):
            sums = downloader.download_file(base_url + "/checksums.sha256", tmp / "checksums.sha256", cancel=cancel)
            expected = None
            for line in sums.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip("*") == FFMPEG_ZIP:
                    expected = parts[0]
            if not expected:
                raise ModelIntegrityError("The publisher's checksum list has no entry for %s; nothing was installed."
                                          % FFMPEG_ZIP)
            archive = downloader.download_file(base_url + "/" + FFMPEG_ZIP, tmp / FFMPEG_ZIP, expected_sha256=expected,
                                               progress=progress, cancel=cancel)
        stage = tmp / "stage"
        stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                parts = member.filename.split("/")
                name = parts[-1]
                if name.lower() == "license.txt":
                    target = "FFMPEG-LICENSE.txt"
                elif len(parts) >= 2 and parts[-2] == "bin" and name.lower().endswith((".exe", ".dll")) \
                        and not name.lower().startswith("ffplay"):
                    target = name                          # only the base name: no path from the archive is used
                else:
                    continue
                with z.open(member) as src, open(stage / target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        if not {"ffmpeg.exe", "ffprobe.exe"} <= {p.name for p in stage.iterdir()}:
            raise OVTError("The FFmpeg package does not contain ffmpeg.exe and ffprobe.exe.")
        paths.engines.mkdir(parents=True, exist_ok=True)
        # DLLs first, the two programs last: an interrupted install is then still reported as missing
        for p in sorted(stage.iterdir(), key=lambda p: (p.suffix.lower() == ".exe", p.name)):
            os.replace(p, paths.engines / p.name)
        return {"id": "ffmpeg"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@dataclass
class Component:
    key: str
    title: tuple              # (Arabic, English)
    mb: int                   # approximate download size; 0 = not known before downloading
    required: bool
    preselected: bool
    license: str
    present: Callable[[], bool]
    install: Callable         # install(progress, cancel)


def components(paths, models, settings) -> List[Component]:
    def has(kind):
        return lambda: bool(models.list(kind))

    def asr(progress, cancel):
        m = downloader.download_asr_model(paths, models, "whisper-small", progress=progress, cancel=cancel)
        if not settings.asr_model_id:
            settings.asr_model_id = m["id"]
            settings.save(paths)

    def spk(progress, cancel):
        m = downloader.download_speaker_package(paths, models, "titanet-small", progress=progress, cancel=cancel)
        settings.spk_model_id = settings.spk_model_id or m["id"]
        settings.detect_speakers = True
        settings.save(paths)

    spk_mb = downloader.SPK_EMBEDDINGS["titanet-small"]["approx_mb"] + 7
    tts = downloader.TTS_CATALOG["nabra-ar"]
    sep = downloader.SEP_CATALOG["mdx-inst-hq3"]
    return [
        Component("ffmpeg", ("FFmpeg (قراءة الفيديو وتصديره)", "FFmpeg (reads and writes video)"), 80, True, True,
                  "LGPL", lambda: ffmpeg_ready(paths),
                  lambda progress, cancel: download_ffmpeg(paths, progress, cancel)),
        Component("asr", ("التعرف على الكلام (whisper-small)", "Speech recognition (whisper-small)"),
                  ASR_CATALOG["whisper-small"]["approx_mb"], True, True, ASR_CATALOG["whisper-small"]["license"],
                  has("asr"), asr),
        Component("mt", ("الترجمة من الإنجليزية إلى العربية", "Translation English to Arabic"), 0, True, True,
                  "Argos Open Tech", has("mt"),
                  lambda progress, cancel: downloader.download_argos(paths, models, "en", "ar", progress=progress,
                                                                     cancel=cancel)),
        Component("tts", ("صوت عربي للدبلجة (Nabra)", "Arabic dubbing voice (Nabra)"), tts["approx_mb"], False, True,
                  tts["license"], has("tts"),
                  lambda progress, cancel: downloader.download_tts_voice(paths, models, "nabra-ar", progress=progress,
                                                                         cancel=cancel)),
        Component("spk", ("تمييز المتحدثين (اختياري)", "Speaker detection (optional)"), spk_mb, False, False,
                  "see model card", has("spk"), spk),
        Component("sep", ("فصل الحوار عن الموسيقى (اختياري)", "Dialogue/music separation (optional)"),
                  sep["approx_mb"], False, False, sep["license"], has("sep"),
                  lambda progress, cancel: downloader.download_sep_model(paths, models, "mdx-inst-hq3",
                                                                         progress=progress, cancel=cancel)),
    ]


def missing_required(paths, models, settings) -> List[Component]:
    return [c for c in components(paths, models, settings) if c.required and not c.present()]
