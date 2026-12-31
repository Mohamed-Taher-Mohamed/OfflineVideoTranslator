"""Burned-in subtitles, VTT / ASS, translation styles and the end-of-queue notice."""
import os
import subprocess
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ovt import burn, subtitles as sub
from ovt.config import Settings
from ovt.errors import CancelledError
from ovt.media import FFmpeg
from ovt.translate.llm_backend import build_system_prompt, engine_tag

CUES = [sub.Cue(0.0, 2.0, "مرحبًا، كيف الحال؟"), sub.Cue(2.5, 3.0, "a {tag} line\nsecond")]


def test_vtt_and_ass_files(tmp_path):
    assert burn.save_subtitles(tmp_path / "a.vtt", CUES) == []
    vtt = (tmp_path / "a.vtt").read_text(encoding="utf-8")
    assert vtt.startswith("WEBVTT") and "00:00:02.500 --> 00:00:03.000" in vtt
    assert burn.save_subtitles(tmp_path / "a.ass", CUES) == []
    ass = (tmp_path / "a.ass").read_text(encoding="utf-8")
    assert "Dialogue: 0,0:00:02.50,0:00:03.00" in ass and "a (tag) line\\Nsecond" in ass
    assert [c.text for c in sub.load_subtitles(tmp_path / "a.ass")][0] == CUES[0].text
    assert burn.save_subtitles(tmp_path / "b.vtt", [sub.Cue(3, 1, "x")])
    assert burn._ass_color("#112233") == "&H00332211"


def _video(tmp_path):
    ff = FFmpeg()
    v = tmp_path / "فيديو 1.mp4"
    subprocess.run([ff.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=640x360:d=3", "-f", "lavfi", "-i",
                    "sine=d=3", "-c:v", "mpeg4", "-c:a", "aac", "-shortest", "-y", str(v)], check=True)
    return ff, v


def _bright_pixels(ff, video, at):
    raw = subprocess.run([ff.ffmpeg, "-v", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return sum(1 for b in raw if b > 180)


def test_burn_draws_text_only_while_the_cue_is_shown(tmp_path):
    ff, v = _video(tmp_path)
    seen = []
    out = burn.burn(ff, v, [sub.Cue(0.0, 1.0, "مرحبًا بالعالم")], burn.Style(size=60), tmp_path,
                    progress=lambda d, t: seen.append(d / t))
    assert out != v and v.is_file() and seen
    assert _bright_pixels(ff, out, 0.5) > 100 and _bright_pixels(ff, out, 2.0) == 0
    assert len(ff.probe(out).audio_tracks) == 1


def test_cancelled_burn_leaves_no_file(tmp_path):
    ff, v = _video(tmp_path)
    stop = threading.Event()
    stop.set()
    with pytest.raises(CancelledError):
        burn.burn(ff, v, CUES, burn.Style(), tmp_path / "out", cancel=stop)
    assert not list((tmp_path / "out").iterdir())


def test_style_changes_the_prompt_and_the_translation_cache_key():
    assert "الفصحى المبسطة" in build_system_prompt("en")
    assert "cinematic" in build_system_prompt("en", style="cinema")
    assert "be brief" in build_system_prompt("en", style="custom", custom="be brief")
    a, b = Settings(mt_engine="llm", llm_model="m"), Settings(mt_engine="llm", llm_model="m", translation_style="cinema")
    assert engine_tag(a) != engine_tag(b) and engine_tag(Settings(translation_style="cinema")) == "nmt"
