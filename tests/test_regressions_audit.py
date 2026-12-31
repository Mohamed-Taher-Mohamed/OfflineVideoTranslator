"""One test per defect found in the 2026-12-27 audit. Each of them fails on the code as it was received."""
import json
import os
import subprocess

import numpy as np
import pytest

from ovt import subtitles as sub
from ovt.asr.base import Segment, dedupe_repeats
from ovt.dubbing.textnorm import speakable
from ovt.translate.base import Support, Translator
from ovt.translate.llm_backend import LLMTranslator, is_loopback_url
from ovt.translate.service import translate_cues


class Echo(Translator):
    def __init__(self, out=None):
        self.out = out

    def supports(self, s, t):
        return Support(True)

    def translate(self, texts, s, t):
        return [self.out if self.out else "ترجمة " + x for x in texts]


def test_resume_cache_never_reuses_translation_of_another_sentence():
    cache = {}
    translate_cues(Echo(), [sub.Cue(0, 1, "", source_text="I love you.")], "en", "ar", cache=cache)
    b = [sub.Cue(0, 1, "", source_text="Kill him now.")]
    translate_cues(Echo(), b, "en", "ar", cache=cache)
    assert "Kill him now" in b[0].text


def test_short_translation_leaves_no_source_text_on_screen():
    c = [sub.Cue(0, 1, "", source_text="I have never"), sub.Cue(1, 2, "", source_text="been there before")]
    warnings = translate_cues(Echo("أبدًا"), c, "en", "ar")
    assert [x.text for x in c] == ["أبدًا", "أبدًا"] and not warnings


def test_real_repetition_is_kept_but_engine_loop_is_still_collapsed():
    said = [sub.Cue(0, 1, "", source_text="No, no no no!")]
    translate_cues(Echo("لا لا لا لا"), said, "en", "ar")
    assert said[0].text == "لا لا لا لا"
    loop = [sub.Cue(0, 1, "", source_text="I am not going.")]
    assert translate_cues(Echo("لا لا لا لا"), loop, "en", "ar") and loop[0].text == "لا"


def test_removed_asr_repeats_are_reported():
    dropped = []
    dedupe_repeats([Segment(i, i + 1, "Run!") for i in range(5)], dropped=dropped)
    assert [d[0] for d in dropped] == [2, 3, 4]


@pytest.mark.parametrize("enc,text", [("cp1252", "¿Dónde está el niño? Aquí."), ("cp1256", "أين ذهب الولد؟ كان هنا.")])
def test_old_8bit_subtitle_encodings(tmp_path, enc, text):
    p = tmp_path / "a.srt"
    p.write_bytes(("1\n00:00:01,000 --> 00:00:02,000\n%s\n" % text).encode(enc))
    assert sub.load_subtitles(p)[0].text == text


def test_speech_between_two_annotations_is_voiced():
    assert "هيا بنا" in speakable("(يضحك) هيا بنا (يغادر)")
    assert speakable("(يضحك) (يغادر)") == "" and speakable("[موسيقى]") == ""


def test_loopback_means_this_computer_only():
    assert is_loopback_url("http://127.0.0.1:11434/v1") and is_loopback_url("http://localhost:1/v1")
    assert not is_loopback_url("http://127.evil.example/v1")


def test_local_ai_server_is_not_reached_through_a_proxy(monkeypatch):
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")       # a dead "system proxy"
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"data":[{"id":"m"}]}')

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert LLMTranslator("http://127.0.0.1:%d/v1" % srv.server_port, "m").list_models() == ["m"]
    finally:
        srv.shutdown()


@pytest.mark.parametrize("mode", ["under", "duck"])
def test_mix_of_loud_original_and_dub_does_not_clip(tmp_path, mode):
    import wave
    from ovt.dubbing.mix import build_mixed_audio
    from ovt.media import FFmpeg
    ff = FFmpeg()
    paths = []
    for name in ("orig.wav", "dub.wav"):
        p = tmp_path / name
        subprocess.run([ff.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                        "-af", "volume=7.9", "-y", str(p)], check=True)     # close to full scale
        paths.append(p)
    out = build_mixed_audio(ff, paths[0], 0, paths[1], tmp_path / "m.wav", mode, 0.0)
    with wave.open(str(out)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    assert np.mean(np.abs(x) >= 32700) < 0.001


# ---- GUI: work is never lost ----
def _project(tmp_path):
    p = tmp_path / "v.ovtproject.json"
    p.write_text(json.dumps({"source_path": str(tmp_path / "v.mp4"), "options": {},
                             "cues": [{"start": 0.0, "end": 1.0, "text": "قديم", "source_text": "old",
                                       "speaker": "1", "dub_shift": 0.25}]}), encoding="utf-8")
    return p


def _window(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ovt.config import Paths, Settings
    from ovt.gui.context import Ctx
    from ovt.gui.main_window import MainWindow
    from ovt.media import FFmpeg
    from ovt.models import ModelManager
    app = QApplication.instance() or QApplication([])
    paths = Paths(tmp_path / "home").ensure()
    ctx = Ctx(paths, Settings.load(paths), ModelManager(paths), None, lambda: FFmpeg())
    w = MainWindow(ctx)
    w.show()
    return app, w


def _cue(p):
    return json.loads(p.read_text(encoding="utf-8"))["cues"][0]


def test_editor_saves_into_the_project_and_dubbing_sees_it(tmp_path):
    app, w = _window(tmp_path)
    p = _project(tmp_path)
    ed, dub = w.pages["nav_editor"], w.pages["nav_dubbing"]
    dub.load(p)                                       # both pages hold the same project
    w.open_editor(str(p))                             # used to crash on the dub_shift key
    ed.table.item(0, 4).setText("جديد")
    w.open_dubbing(str(p))
    assert _cue(p)["text"] == "جديد" and _cue(p)["dub_shift"] == 0.25
    assert (tmp_path / "v.ovtproject.json.bak").is_file()
    assert dub.cue_table.item(0, 3).text() == "جديد"
    w.close()


def test_dubbing_edits_survive_closing_the_program(tmp_path):
    app, w = _window(tmp_path)
    p = _project(tmp_path)
    w.open_dubbing(str(p))
    w.pages["nav_dubbing"].cue_table.item(0, 3).setText("معدّل")
    w.close()
    assert _cue(p)["text"] == "معدّل"


def test_opening_a_project_alone_does_not_rewrite_it(tmp_path):
    app, w = _window(tmp_path)
    p = _project(tmp_path)
    before = p.read_bytes()
    w.open_dubbing(str(p))
    w.open_editor(str(p))
    w.close()
    assert p.read_bytes() == before


def test_editor_change_made_while_dubbing_runs_is_not_overwritten(tmp_path):
    app, w = _window(tmp_path)
    p = _project(tmp_path)
    w.open_dubbing(str(p))
    dub, ed = w.pages["nav_dubbing"], w.pages["nav_editor"]
    dub.thread = object()                                  # a dubbing job is running
    w.open_editor(str(p))
    ed.table.item(0, 4).setText("من المحرر")
    w.open_dubbing(str(p))
    dub.thread = None
    dub.cue_table.item(0, 4).setText("0.5")                # then a small change on the dubbing page
    w.close()
    assert _cue(p)["text"] == "من المحرر" and _cue(p)["dub_shift"] == 0.5


def test_closing_warns_when_dubbing_edits_cannot_be_saved(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    app, w = _window(tmp_path)
    p = _project(tmp_path)
    w.open_dubbing(str(p))
    w.pages["nav_dubbing"].cue_table.item(0, 3).setText("لن يُفقد")

    def full_disk(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr("ovt.gui.pages_dubbing.atomic_write_json", full_disk)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(1) or QMessageBox.No)
    w.close()
    assert asked and w.isVisible()
    monkeypatch.undo()
    w.close()
    assert _cue(p)["text"] == "لن يُفقد"


def test_a_whole_film_opens_without_building_thousands_of_controls(tmp_path):
    app, w = _window(tmp_path)
    p = tmp_path / "film.ovtproject.json"
    p.write_text(json.dumps({"source_path": "x", "options": {}, "cues": [
        {"start": i * 4.0, "end": i * 4.0 + 3, "text": "جملة", "speaker": "1", "dub_speed": 1.1} for i in range(1500)]}),
        encoding="utf-8")
    w.open_dubbing(str(p))
    app.processEvents()
    dub = w.pages["nav_dubbing"]
    assert dub.cue_table.cellWidget(0, 6) is not None and len(dub._with_widgets) < 200
    dub.cue_table.scrollToItem(dub.cue_table.item(1400, 0))
    app.processEvents()
    assert dub.cue_table.cellWidget(1400, 6).value() == pytest.approx(1.1)
    w.close()


def test_replaced_release_file_is_refused(tmp_path, monkeypatch):
    from ovt import downloader
    from ovt.errors import ModelIntegrityError
    from ovt.pinned_hashes import PINNED_SHA256
    for cat in (downloader.TTS_CATALOG,):
        assert all(downloader.TTS_BASE_URL + "/" + v["file"] in PINNED_SHA256 for v in cat.values())
    assert all(v["url"] in PINNED_SHA256 for v in downloader.SEP_CATALOG.values())
    src = tmp_path / "evil.onnx"
    src.write_bytes(b"not the model")
    url = next(iter(PINNED_SHA256))

    class Resp:
        status, headers = 200, {}

        def __init__(self):
            self.f = src.open("rb")

        def read(self, n):
            return self.f.read(n)

        def geturl(self):
            return url

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()
    monkeypatch.setattr(downloader, "_open", lambda u, have: Resp())
    with pytest.raises(ModelIntegrityError):
        downloader.download_file(url, tmp_path / "m.onnx")
    assert not (tmp_path / "m.onnx").exists()


def test_api_key_round_trip_and_not_clear_text_on_windows(tmp_path):
    import sys
    from ovt.config import Paths, Settings
    paths = Paths(tmp_path).ensure()
    Settings(llm_api_key="sk-secret-123").save(paths)
    assert Settings.load(paths).llm_api_key == "sk-secret-123"
    raw = (paths.settings / "settings.json").read_text(encoding="utf-8")
    assert ("sk-secret-123" in raw) == (sys.platform != "win32")


def test_clip_of_exactly_the_maximum_length_does_not_recurse_forever():
    from ovt.diarize.base import Turn
    from ovt.speakers import make_clips
    start = 1000.003
    assert (start + 24.0) - start > 24.0                            # the floating point trap itself
    clips = make_clips([Turn(start, start + 30.0, 0)], [], 1709.0)  # the first hard cut lands on start + 24
    assert len(clips) == 2 and max(c.end - c.start for c in clips) <= 24.0 + 1e-6


def test_hang_watch_writes_where_a_silent_job_is_stuck(tmp_path):
    import time
    from ovt import debuglog
    from ovt.config import Paths
    debuglog.setup(Paths(tmp_path).ensure())
    w = debuglog.HangWatch(0.3)
    w.beat()
    time.sleep(1.0)                       # "stuck"
    w.stop()
    text = (tmp_path / "logs" / "hang-stacks.txt").read_text(encoding="utf-8")
    assert "test_hang_watch_writes_where_a_silent_job_is_stuck" in text


def test_deep_program_folder_is_reported():
    from ovt.gui.__main__ import long_path_folder
    real = "F:\\" + "فولدر طويل\\" * 16 + "OfflineVideoTranslator\\OfflineVideoTranslator.exe"
    assert long_path_folder(real, "win32") and not long_path_folder("F:\\OVT\\OfflineVideoTranslator.exe", "win32")


def test_broken_translation_engine_stops_before_speech_recognition(tmp_path):
    from ovt.errors import OVTError
    from ovt.pipeline import JobOptions, Pipeline

    class Broken:
        load_errors, argos, nllb = ["argos-en-ar: DLL load failed: The filename or extension is too long."], {}, None

        def close(self):
            pass
    p = Pipeline.__new__(Pipeline)
    p.translator_factory = Broken
    with pytest.raises(OVTError, match="nothing was started"):
        p._check_translator_loads(JobOptions(input_path="x"))
