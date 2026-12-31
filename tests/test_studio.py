"""The editing workspace: live preview, word splitting, timing drag, undo, and dubbing many sentences at once."""
import json
import os
import subprocess

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from ovt import cue_ops, subtitles as sub
from ovt.config import Paths, Settings
from ovt.gui.context import Ctx
from ovt.gui.main_window import MainWindow
from ovt.media import FFmpeg
from ovt.models import ModelManager


def cue(a, b, text, src="", speaker="1"):
    return sub.Cue(a, b, text, source_text=src, speaker=speaker)


def test_separating_words_keeps_every_word_and_the_time_span():
    c = cue(10, 16, "أنا لن أذهب إلى المحطة اليوم", "I will not go")
    c.raw = {"dub_voice": "v", "dub_shift": 0.5}
    out = cue_ops.separate_words(c, 2, 2)
    assert [x.text for x in out] == ["أنا لن", "أذهب", "إلى المحطة اليوم"]
    assert out[0].start == 10 and out[-1].end == 16 and all(a.end <= b.start + 1e-9 for a, b in zip(out, out[1:]))
    assert out[1].orig_start == out[1].start and out[1].raw == {"dub_voice": "v"} and out[1].speaker == "1"
    assert len(cue_ops.every_n_words(c, 1)) == 6
    m = cue_ops.merge(out)
    assert m.text == c.text and (m.start, m.end) == (10, 16) and m.source_text == "I will not go"


def _window(tmp_path, video=""):
    app = QApplication.instance() or QApplication([])
    paths = Paths(tmp_path / "home").ensure()
    w = MainWindow(Ctx(paths, Settings.load(paths), ModelManager(paths), None, lambda: FFmpeg()))
    w.resize(1366, 700)
    w.show()
    p = tmp_path / "a.ovtproject.json"
    p.write_text(json.dumps({"source_path": video, "options": {}, "cues": [
        dict(start=1.0, end=3.0, text="مرحبا يا صديقي العزيز", source_text="Hello", speaker="1"),
        dict(start=4.0, end=5.0, text="أهلا", source_text="Hi", speaker="2"),
        dict(start=6.0, end=8.0, text="إلى اللقاء", source_text="Bye", speaker="1")]}), encoding="utf-8")
    return app, w, p


def test_edit_split_undo_and_live_overlay(tmp_path):
    app, w, p = _window(tmp_path)
    w.open_editor(str(p))
    ed = w.pages["nav_editor"]
    ed.select(0)
    app.processEvents()
    assert [ed.words.item(i).text() for i in range(ed.words.count())] == ["مرحبا", "يا", "صديقي", "العزيز"]
    ed.video.seek_ms(1500)
    ed.table.item(0, 4).setText("نص جديد هنا")
    assert ed.video.canvas.text == "نص جديد هنا"            # shown on the picture at once
    ed.words.item(1).setSelected(True)
    ed.separate_selected()
    assert [c.text for c in ed.cues[:3]] == ["نص", "جديد", "هنا"] and ed.table.rowCount() == 5
    ed.undo()
    assert ed.table.rowCount() == 3 and ed.cues[0].text == "نص جديد هنا"
    ed.redo()
    assert ed.table.rowCount() == 5
    ed.select(2, seek=False)
    ed.video.seek_ms(2500)
    ed.set_edge("end")
    assert ed.cues[2].end == pytest.approx(max(2.5, ed.cues[2].start + 0.04))
    ed.ed_find.setText("أهلا"); ed.ed_repl.setText("سلام"); ed.replace()
    assert any(c.text == "سلام" for c in ed.cues)
    assert ed.flush()
    assert len(json.loads(p.read_text(encoding="utf-8"))["cues"]) == 5
    w.close()


def test_dragging_a_block_edge_changes_the_end_time(tmp_path):
    app, w, p = _window(tmp_path)
    w.open_editor(str(p))
    ed = w.pages["nav_editor"]
    s = ed.strip
    s.t0, s.pps = 0.0, 100.0

    def mouse(kind, x):
        return QMouseEvent(kind, QPointF(x, 50), QPointF(x, 50), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    s.mousePressEvent(mouse(QMouseEvent.MouseButtonPress, 299))       # right edge of the first cue (ends at 3.0 s)
    s.mouseMoveEvent(mouse(QMouseEvent.MouseMove, 349))
    s.mouseReleaseEvent(mouse(QMouseEvent.MouseButtonRelease, 349))
    assert ed.cues[0].end == pytest.approx(3.5) and ed.table.item(0, 2).text() == "00:00:03,500"
    ed.undo()
    assert ed.cues[0].end == pytest.approx(3.0)
    w.close()


def test_one_character_gets_a_voice_for_all_their_sentences(tmp_path):
    app, w, p = _window(tmp_path)
    w.open_dubbing(str(p))
    d = w.pages["nav_dubbing"]
    d.cb_filter.setCurrentIndex(d.cb_filter.findData("1"))
    assert [d.cue_table.isRowHidden(r) for r in range(3)] == [False, True, False]
    d.select_shown()
    d.set_voice_for_selected("voice-x")
    assert [c.get("dub_voice") for c in d.project["cues"]] == ["voice-x", None, "voice-x"]
    d.cue_table.selectRow(1)          # hidden by the filter: must not be changed
    d.set_speaker_for_selected("9")
    assert d.project["cues"][1]["speaker"] == "2"
    w.close()


def test_edited_subtitles_can_be_put_into_the_video(tmp_path):
    ff = FFmpeg()
    video = tmp_path / "v.mp4"
    subprocess.run([ff.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=9", "-f", "lavfi", "-i", "sine=d=9",
                    "-c:v", "mpeg4", "-c:a", "aac", "-shortest", "-y",
                    str(video)], check=True)
    app, w, p = _window(tmp_path, str(video))
    w.open_editor(str(p))
    ed = w.pages["nav_editor"]
    assert ed.video.video_path == str(video)
    out = ed.export_video(video, tmp_path)
    assert out.is_file() and [t.codec for t in ff.probe(out).subtitle_tracks]
    w.close()
