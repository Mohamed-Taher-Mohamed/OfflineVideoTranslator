"""Save folders per kind of result, saving a copy by hand, notices, and the self-check advice."""
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ovt.config import Paths, Settings
from ovt.diagnostics import format_arabic
from ovt.gui.context import Ctx, QueueItem
from ovt.gui.main_window import MainWindow
from ovt.gui.notify import notify
from ovt.media import FFmpeg
from ovt.models import ModelManager
from ovt.outputs import chosen_folder, folder_for
from ovt.pipeline import JobResult


def test_folder_choice_falls_back_in_order(tmp_path):
    s = Settings()
    assert chosen_folder(s, "video") == "" and folder_for(s, "video", tmp_path / "beside") == tmp_path / "beside"
    s.output_dir = str(tmp_path / "all")
    s.dir_subs = str(tmp_path / "ترجمات")
    assert chosen_folder(s, "video") == s.output_dir and chosen_folder(s, "subs") == s.dir_subs
    assert chosen_folder(s, "report") == "" and folder_for(s, "subs", tmp_path).is_dir()


def _window(tmp_path):
    app = QApplication.instance() or QApplication([])
    paths = Paths(tmp_path / "home").ensure()
    w = MainWindow(Ctx(paths, Settings.load(paths), ModelManager(paths), None, lambda: FFmpeg()))
    w.show()
    return app, w


def test_settings_page_stores_each_folder(tmp_path):
    app, w = _window(tmp_path)
    page = w.pages["nav_settings"]
    page.dirs["subs"].setText(str(tmp_path / "s"))
    page.dirs["video"].setText(str(tmp_path / "v"))
    page.save()
    again = Settings.load(w.ctx.paths)
    assert again.dir_subs == str(tmp_path / "s") and again.dir_video == str(tmp_path / "v")
    w.close()


def test_save_a_copy_of_the_edited_translation_anywhere(tmp_path):
    app, w = _window(tmp_path)
    project = tmp_path / "p.ovtproject.json"
    project.write_text(json.dumps({"options": {}, "edited": True, "cues": [
        {"start": 1.0, "end": 2.0, "text": "النص المعدل", "source_text": "x"}]}), encoding="utf-8")
    res = JobResult(job_id="j")
    res.outputs = {"srt": str(tmp_path / "old.srt"), "project": str(project)}
    home = w.pages["nav_home"]
    w.ctx.items.append(QueueItem(str(tmp_path / "v.mp4"), None))
    w.ctx.items[-1].result = res
    home.selected = lambda: w.ctx.items[-1]
    for name, mark in (("a.srt", "-->"), ("a.vtt", "WEBVTT"), ("a.ass", "Dialogue:"), ("a.txt", "")):
        out = home.save_copy(tmp_path / "مكان آخر 1" / name) if (tmp_path / "مكان آخر 1").mkdir(exist_ok=True) is None else ""
        text = Path(out).read_text(encoding="utf-8-sig")
        assert "النص المعدل" in text and mark in text
    assert home.save_copy(tmp_path / "noext").endswith(".srt")
    w.close()


def test_notices_show_stack_and_errors_stay(tmp_path):
    app, w = _window(tmp_path)
    for i in range(5):
        notify(w.pages["nav_home"], "تم %d" % i)
    notify(w.pages["nav_editor"], "فشل", "error")
    n = w.notifier
    assert len(n.cards) == n.MAX and n.cards[-1].isVisible() and n.cards[-1].label.text() == "فشل"
    assert n.history[-1] == ("error", "فشل")
    assert all(0 <= c.y() < w.height() for c in n.cards)
    w.close()


def test_self_check_explains_failures_in_arabic_first():
    text = format_arabic([("offline guard", True, "ok"), ("program folder path", False, "too long")])
    lines = text.splitlines()
    assert "مشكلة" in lines[0] and lines[2].startswith("✖") and "C:\\OVT" in text


def test_system_check_button_runs_in_the_background(tmp_path):
    app, w = _window(tmp_path)
    page = w.pages["nav_logs"]
    page.check_system()
    worker = page._diag
    assert worker is not None
    assert worker.wait(120000)
    for _ in range(50):
        app.processEvents()
    assert page._diag is None and "✔" in page.view.toPlainText()
    w.close()
