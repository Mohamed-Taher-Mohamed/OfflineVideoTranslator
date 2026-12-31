"""Defects found by random clicking through the whole window, and by reviewing how the pages interact."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ovt.config import Paths, Settings
from ovt.errors import OVTError
from ovt.glossary import Glossary
from ovt.gui.context import Ctx
from ovt.gui.main_window import MainWindow
from ovt.media import FFmpeg
from ovt.models import ModelManager

ROOT = Path(__file__).resolve().parent.parent


def _window(tmp_path):
    app = QApplication.instance() or QApplication([])
    paths = Paths(tmp_path / "home").ensure()
    return app, MainWindow(Ctx(paths, Settings.load(paths), ModelManager(paths), None, lambda: FFmpeg()))


def _project(tmp_path, name="p", **extra):
    p = tmp_path / (name + ".ovtproject.json")
    p.write_text(json.dumps(dict({"source_path": "", "options": {}, "cues": [
        {"start": 1.0, "end": 3.0, "text": "قديم", "source_text": "old", "speaker": "1"}]}, **extra)), encoding="utf-8")
    return p


def test_dropping_or_closing_while_a_worker_runs_does_not_abort(tmp_path):
    code = textwrap.dedent('''
        import time, gc
        from PySide6.QtWidgets import QApplication
        from ovt.gui.workers import FuncThread, TrackedThread
        app = QApplication([])
        t = FuncThread(lambda: time.sleep(1.0)); t.start(); del t; gc.collect()     # the last reference goes away
        assert TrackedThread.stop_all(5000)
        print("alive")
    ''')
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "alive" in r.stdout, r.stderr


def test_a_broken_project_leaves_the_open_one_usable(tmp_path):
    app, w = _window(tmp_path)
    w.open_dubbing(str(_project(tmp_path)))
    bad = tmp_path / "bad.ovtproject.json"
    bad.write_text("{", encoding="utf-8")
    d = w.pages["nav_dubbing"]
    d.load(bad)
    assert d.project is not None and d.cue_table.rowCount() == 1
    d.cue_table.cellWidget(0, 6).setValue(1.2)              # crashed before
    assert d.project["cues"][0]["dub_speed"] == pytest.approx(1.2)
    w.close()


def test_times_that_end_before_they_start_are_refused(tmp_path):
    app, w = _window(tmp_path)
    w.open_editor(str(_project(tmp_path)))
    ed = w.pages["nav_editor"]
    ed.table.item(0, 2).setText("00:00:00,500")
    assert ed.cues[0].end == 3.0 and ed.table.item(0, 2).text() == "00:00:03,000"
    w.close()


def test_export_from_home_uses_the_edited_text(tmp_path):
    app, w = _window(tmp_path)
    p = _project(tmp_path)
    home = w.pages["nav_home"]
    outputs = {"srt": "first.srt", "project": str(p)}
    assert home.current_subtitles(outputs) == "first.srt"       # untouched: the job's own file
    w.open_editor(str(p))
    w.pages["nav_editor"].table.item(0, 4).setText("النص المعدل")
    srt = home.current_subtitles(outputs)
    assert "النص المعدل" in Path(srt).read_text(encoding="utf-8")
    w.close()


def test_video_of_the_previous_project_is_not_kept(tmp_path):
    app, w = _window(tmp_path)
    ed = w.pages["nav_editor"]
    ed.video.video_path = "other.mp4"
    w.open_editor(str(_project(tmp_path)))
    assert ed.video.video_path == ""
    w.close()


def test_broken_glossary_is_a_clear_error(tmp_path):
    g = tmp_path / "g.json"
    g.write_text("", encoding="utf-8")
    with pytest.raises(OVTError, match="glossary"):
        Glossary.load(g)


def test_the_real_startup_function_opens_and_closes_the_program(tmp_path):
    """Everything else builds MainWindow directly; a mistake in main() stopped the whole program from starting."""
    env = dict(os.environ, OVT_HOME=str(tmp_path), OVT_SMOKE_QUIT_MS="1500", QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, str(ROOT / "OfflineVideoTranslator.py")], cwd=ROOT, env=env,
                       capture_output=True, timeout=90)
    error = tmp_path / "logs" / "startup-error.txt"
    assert r.returncode == 0 and not error.exists(), error.read_text(encoding="utf-8") if error.exists() else r.stderr
