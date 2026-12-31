"""Subtitle files in VTT / ASS, and burning the subtitles into the picture (FFmpeg + libass, which shapes Arabic)."""
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from . import subtitles as sub
from .errors import CancelledError, MediaError, OVTError
from .fsutil import atomic_write_text, unique_path
from .media import _NO_WINDOW


@dataclass
class Style:
    font: str = "Arial"
    size: int = 44              # pixels on a 720-pixel-high picture; scales with the video
    color: str = "#ffffff"
    outline: str = "#000000"
    box: bool = False           # opaque background behind the text
    top: bool = False


def _stamp(t: float, sep: str, digits: int) -> str:
    unit = 10 ** digits
    total = int(round(max(0.0, t) * unit))
    s, frac = divmod(total, unit)
    return "%02d:%02d:%02d%s%0*d" % (s // 3600, s % 3600 // 60, s % 60, sep, digits, frac)


def to_vtt(cues: List[sub.Cue]) -> str:
    parts = ["WEBVTT\n"]
    for c in sorted(cues, key=lambda c: c.start):
        if c.text.strip():
            text = c.text.strip().replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            parts.append("%s --> %s\n%s\n" % (_stamp(c.start, ".", 3), _stamp(c.end, ".", 3), text))
    return "\n".join(parts)


def _ass_color(hex_color: str, alpha: int = 0) -> str:
    h = hex_color.lstrip("#")
    return "&H%02X%s%s%s" % (alpha, h[4:6], h[2:4], h[0:2])          # ASS order is alpha, blue, green, red


def to_ass(cues: List[sub.Cue], style: Style, width: int = 1280, height: int = 720) -> str:
    res_x = max(2, int(round(720 * width / max(1, height))))
    font = style.font.replace(",", " ")
    back = _ass_color("#000000", 0x60)
    head = ("[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: 720\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding\n"
            # Encoding -1: libass detects the text direction, so Arabic punctuation lands on the correct side
            "Style: Default,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,0,0,%d,%s,0,%d,40,40,36,-1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            % (res_x, font, style.size, _ass_color(style.color), _ass_color(style.color),
               back if style.box else _ass_color(style.outline), back, 3 if style.box else 1,
               "8" if style.box else "2.4", 8 if style.top else 2))
    lines = []
    for c in sorted(cues, key=lambda c: c.start):
        text = c.text.strip().replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", "\\N")
        if text:
            lines.append("Dialogue: 0,%s,%s,Default,,0,0,0,,%s" % (_stamp(c.start, ".", 2)[1:], _stamp(c.end, ".", 2)[1:], text))
    return head + "\n".join(lines) + "\n"


def save_subtitles(path, cues: List[sub.Cue]) -> List[str]:
    """Format follows the extension. Returns problems (empty = written)."""
    path = Path(path)
    problems = ["line %d ends before it starts" % (i + 1) for i, c in enumerate(cues) if c.end <= c.start]
    if problems:
        return problems
    atomic_write_text(path, to_vtt(cues) if path.suffix.lower() == ".vtt" else to_ass(cues, Style()))
    return []


def _video_info(ff, video):
    r = ff._run([ff.ffprobe, "-v", "error", "-protocol_whitelist", "file,pipe", "-print_format", "json",
                 "-show_streams", "-show_format", str(video)], timeout=120)
    try:
        data = json.loads(r.stdout.decode("utf-8", "replace"))
        v = next(s for s in data["streams"] if s["codec_type"] == "video"
                 and not s.get("disposition", {}).get("attached_pic"))
        w, h = int(v["width"]), int(v["height"])
        rot = next((d.get("rotation", 0) for d in v.get("side_data_list", []) if "rotation" in d), 0)
        if abs(int(rot)) % 180 == 90:
            w, h = h, w
        rate = int(v.get("bit_rate") or 0) or int(float(data.get("format", {}).get("bit_rate") or 0))
        return w, h, rate, float(data.get("format", {}).get("duration") or 0)
    except (ValueError, KeyError, StopIteration) as e:
        raise MediaError("This file has no readable video picture: %s" % video, path=str(video)) from e


def burn(ff, video, cues: List[sub.Cue], style: Style, out_dir, progress: Optional[Callable] = None,
         cancel=None) -> Path:
    """Re-encode the picture with the subtitles drawn on it. The original file is never touched."""
    video, out_dir = Path(video), Path(out_dir)
    filters = ff._run([ff.ffmpeg, "-hide_banner", "-filters"], timeout=60).stdout.decode("utf-8", "replace")
    if " ass " not in filters:
        raise OVTError("This FFmpeg cannot draw subtitles (no libass). Use the FFmpeg from the setup window.")
    w, h, rate, duration = _video_info(ff, video)
    # the floor matters for the Windows encoders: too few bits smear the thin outlines of the letters
    rate = int(min(max(rate * 1.2, w * h * 5, 1_500_000), 40_000_000))
    have = ff._run([ff.ffmpeg, "-hide_banner", "-encoders"], timeout=60).stdout.decode("utf-8", "replace")
    # LGPL builds have no x264: try what this FFmpeg and this PC offer, best first
    encoders = [e for e in ("libx264", "libopenh264", "h264_mf", "mpeg4") if " %s " % e in have] or ["mpeg4"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = unique_path(out_dir / (video.stem + ".ar.burned.mp4"))
    part = out.with_name(out.stem + ".part.mp4")
    errors = ""
    with tempfile.TemporaryDirectory(prefix="ovt-burn-") as tmp:
        (Path(tmp) / "subs.ass").write_text(to_ass(cues, style, w, h), encoding="utf-8")
        try:
            for encoder in encoders:
                for audio in (["-c:a", "copy"], ["-c:a", "aac", "-b:a", "192k"]):
                    quality = ["-crf", "20"] if encoder == "libx264" else ["-b:v", str(rate)]
                    # cwd = temp folder: the filter gets a bare file name (Windows paths break filter syntax)
                    args = [ff.ffmpeg, "-v", "error", "-nostats", "-progress", "pipe:1", "-protocol_whitelist", "file,pipe",
                            "-i", str(video.resolve()), "-vf", "ass=subs.ass,format=yuv420p", "-map", "0:v:0",
                            "-map", "0:a?", "-c:v", encoder] + quality + audio + ["-y", str(part.resolve())]
                    with open(Path(tmp) / "err.txt", "wb") as err:
                        proc = subprocess.Popen(args, cwd=tmp, stdout=subprocess.PIPE, stderr=err,
                                                stdin=subprocess.DEVNULL, **_NO_WINDOW)
                        try:
                            for line in proc.stdout:
                                if cancel is not None and cancel.is_set():
                                    raise CancelledError("cancelled")
                                key, _, value = line.decode("ascii", "replace").strip().partition("=")
                                if key == "out_time_us" and value.isdigit() and duration and progress:
                                    progress(min(int(value) / 1e6, duration), duration)
                        finally:
                            if proc.poll() is None and cancel is not None and cancel.is_set():
                                proc.kill()
                            proc.wait()
                            proc.stdout.close()
                    if proc.returncode == 0:
                        os.replace(part, out)
                        return out
                    errors = (Path(tmp) / "err.txt").read_text(encoding="utf-8", errors="replace")[-600:]
            raise MediaError("Could not create the video: %s" % errors.strip(), path=str(video))
        finally:
            if part.exists():
                part.unlink()
