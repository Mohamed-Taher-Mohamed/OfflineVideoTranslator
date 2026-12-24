"""Dubbing page wiring (headless). The voice is the TEST-TONE engine from test_dubbing: this proves the page, threads,
cancel, progress, cast table and output files - not speech quality (that is measured separately with the real voice)."""
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OVT_PREVIEW_AUDIO", "0")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from ovt import downloader, netguard
from ovt.config import Paths, Settings
from ovt.gui.context import Ctx
from ovt.gui.main_window import MainWindow
from ovt.media import FFmpeg
from ovt.models import ModelManager
from test_dubbing import ToneEngine
from test_gui import qapp, wait_for  # noqa: F401  (session fixture + helper)


class SlowTone(ToneEngine):
    def synthesize(self, text, voice_id, speed=1.0):
        time.sleep(0.4)
        return super().synthesize(text, voice_id, speed)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    paths = Paths(tmp_path / "home").ensure()
    ctx = Ctx(paths, Settings(output_dir=str(tmp_path / "out")), ModelManager(paths), None, lambda: FFmpeg())
    netguard.enable_offline(paths.logs / "network.log")
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    w = MainWindow(ctx)
    w.show()
    yield w
    page = w.pages["nav_dubbing"]
    if page.thread:
        page.thread.request_cancel(); page.thread.wait(8000)
    w.close()
    netguard.disable_offline()


@pytest.fixture
def project(media, tmp_path):
    cues = [(0.5, 3.0, "جملة أولى للاختبار", "0"), (4.0, 7.0, "جملة ثانية من متحدث آخر", "1"), (8.0, 11.0, "جملة ثالثة", "0")]
    p = tmp_path / "فيلم.ar.ovtproject.json"
    p.write_text(json.dumps({"source_path": str(media["multi"]), "options": {"audio_track": 0}, "range": [0, 0],
                             "cues": [{"start": a, "end": b, "text": t, "speaker": s} for a, b, t, s in cues]}, ensure_ascii=False), encoding="utf-8")
    return p


def test_without_a_voice_the_page_explains_and_blocks_generation(win, project):
    page = win.pages["nav_dubbing"]
    page.refresh(); page.load(project)
    assert page.voices == [] and "لا يوجد صوت" in page.voice_note.text() and not page.b_go.isEnabled()


def test_generate_dub_for_two_speakers_end_to_end(win, project, ff, tmp_path):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine()
    page.refresh(); page.load(project)
    assert page.table.rowCount() == 2 and page.b_go.isEnabled()
    voices = [page.table.cellWidget(r, 2).currentData() for r in range(2)]
    assert voices[0] != voices[1]                                    # automatic cast gives different voices
    page.table.cellWidget(1, 2).setCurrentIndex(page.table.cellWidget(1, 2).findData("v3"))
    assert page.cast()["1"].voice_id == "v3"
    page.b_go.click()
    assert wait_for(lambda: page.thread is None and page.b_folder.isEnabled(), 60), page.status.text()
    assert page.bar.value() == 100
    video = next(tmp_path.glob("*.dub.mkv"))
    info = ff.probe(video)
    assert len(info.audio_tracks) == 3 and info.audio_tracks[-1].language == "ara" and info.has_video
    assert list(tmp_path.glob("*.ar-dub.wav")) and "dub_wav" in page.log.toPlainText()


def test_cancel_keeps_the_page_usable(win, project):
    page = win.pages["nav_dubbing"]
    page.engine = SlowTone()
    page.refresh(); page.load(project)
    page.b_go.click()
    assert page.thread is not None and page.b_cancel.isEnabled()
    page.b_cancel.click()
    assert wait_for(lambda: page.thread is None, 20)
    assert page.status.text() == page.ctx.t("dub_cancelled") and page.b_go.isEnabled()


def test_voice_download_asks_first_and_refreshes(win, monkeypatch):
    page = win.pages["nav_dubbing"]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.Yes)
    monkeypatch.setattr(downloader, "download_tts_voice", lambda paths, models, key, **k: {"id": key})
    page.download_voice("nabra-ar")
    assert wait_for(lambda: page.dl is None, 10)
    assert asked and "nabra-ar" in asked[0] and page.ctx.t("m_dl_done") in page.status.text()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    page.download_voice("nabra-ar")
    assert page.dl is None                                           # declined: nothing started


def test_bad_project_file_gives_a_clear_message(win, tmp_path):
    page = win.pages["nav_dubbing"]
    bad = tmp_path / "x.json"; bad.write_text("{}", encoding="utf-8")
    page.load(bad)
    assert page.project is None and "Not a project file" in page.status.text()


def _done(page, timeout=60):
    assert wait_for(lambda: page.thread is None and page.b_folder.isEnabled(), timeout), page.status.text()


def test_editing_one_sentence_regenerates_only_that_sentence(win, project, ff, tmp_path):
    page = win.pages["nav_dubbing"]
    eng = ToneEngine(); page.engine = eng
    page.refresh(); page.load(project)
    assert page.cue_table.rowCount() == 3 and page.cue_table.item(1, 3).text() == "جملة ثانية من متحدث آخر"
    page.b_go.click(); _done(page)
    assert len(eng.calls) == 3
    page.b_folder.setEnabled(False)
    page.cue_table.item(1, 3).setText("نص جديد مختلف تمامًا")             # edit ONE sentence
    assert page.project["cues"][1]["text"] == "نص جديد مختلف تمامًا"
    page.cue_table.selectRow(1)
    page.regenerate_selected(); _done(page)
    assert len(eng.calls) == 4 and eng.calls[-1][0] == "نص جديد مختلف تمامًا"     # exactly one new voice generation
    assert len(list(tmp_path.glob("*.dub*.mkv"))) == 2                           # a new video, the old one untouched
    assert page.b_play_result.isEnabled()


def test_shift_edit_is_validated_saved_and_applied(win, project):
    from ovt.dubbing.job import cues_from_project
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    page.cue_table.item(0, 4).setText("0,5")                            # Arabic-style decimal comma accepted
    assert page.project["cues"][0]["dub_shift"] == 0.5 and cues_from_project(page.project)[0].shift_s == 0.5
    page.cue_table.item(0, 4).setText("abc")                            # garbage: reverted to the last good value
    assert page.cue_table.item(0, 4).text() == "0.5" and page.project["cues"][0]["dub_shift"] == 0.5
    page.cue_table.item(0, 4).setText("99")
    assert page.project["cues"][0]["dub_shift"] == 30.0                 # clamped
    page.save_edits()
    saved = json.loads(project.read_text(encoding="utf-8"))
    assert saved["cues"][0]["dub_shift"] == 30.0 and saved["cues"][1]["text"] == "جملة ثانية من متحدث آخر"
    assert not list(project.parent.glob("*.tmp*"))


def test_listen_to_one_sentence_makes_only_that_audio(win, project):
    import wave
    page = win.pages["nav_dubbing"]
    eng = ToneEngine(); page.engine = eng; page.refresh(); page.load(project)
    page.cue_table.selectRow(2)
    page.listen_selected()
    assert wait_for(lambda: page.preview_wav is not None, 15)
    assert len(eng.calls) == 1 and eng.calls[0][0] == "جملة ثالثة"
    with wave.open(page.preview_wav) as w:
        assert w.getframerate() == 16000 and w.getnframes() > 1000


def test_manual_speaker_correction_reassign_and_merge(win, project):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    ids = lambda: [page.table.item(r, 0).data(256) for r in range(page.table.rowCount())]
    assert ids() == ["0", "1"]
    page.cue_table.item(2, 2).setText("1")                           # sentence 3 was really speaker 1
    assert [c["speaker"] for c in page.project["cues"]] == ["0", "1", "1"] and page.table.item(1, 1).text() == "2"
    page.cue_table.item(1, 2).setText("2")                           # a brand-new speaker id appears with its own row
    assert ids() == ["0", "1", "2"]
    page.cue_table.item(0, 2).setText("1")                           # speaker "0" has no sentences left: its row disappears
    assert ids() == ["1", "2"]
    assert page.merge_speakers("2", "1") == 1                        # "2" was the same person as "1"
    assert [c["speaker"] for c in page.project["cues"]] == ["1", "1", "1"] and ids() == ["1"]
    assert page.cue_table.item(1, 2).text() == "1" and page.b_go.isEnabled()


def _wave_ready(page, timeout=30):
    assert wait_for(lambda: page.wf is None and page.timeline.orig is not None, timeout)


def test_timeline_shows_original_wave_cue_blocks_and_click_selects(win, project):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    _wave_ready(page)
    tl = page.timeline
    assert len(tl.orig) == 3000 and tl.orig.max() > 0.05 and tl.duration == pytest.approx(12.0, abs=0.2)
    assert [(round(a, 1), round(b, 1), row) for a, b, _spk, row in tl.spans] == [(0.5, 3.0, 0), (4.0, 7.0, 1), (8.0, 11.0, 2)]
    x = int(5.5 / tl.duration * tl.width())                          # middle of sentence 2
    assert tl.row_at(x) == 1 and tl.row_at(int(3.5 / tl.duration * tl.width())) is None     # the gap selects nothing
    QTest.mouseClick(tl, Qt.LeftButton, Qt.NoModifier, QPoint(x, 100))
    assert page.selected_rows() == [1] and tl.selected == 1
    page.cue_table.item(1, 4).setText("2")                            # a +2 s shift moves its block
    assert [round(a, 1) for a, _b, _s, _r in tl.spans][1] == 6.0
    tl.set_zoom(4); assert tl.width() == tl.base_width * 4
    assert not tl.grab().isNull()                                    # it paints without error at both zoom levels


def test_dub_wave_appears_after_generation_and_stems_are_written(win, project, tmp_path):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    page.ck_stems.setChecked(True)
    page.b_go.click(); _done(page)
    assert wait_for(lambda: page.timeline.dub is not None, 30)
    assert page.timeline.dub.max() > 0.05
    stems = sorted(p.name for p in tmp_path.glob("*ar-speaker-*.wav"))
    assert len(stems) == 2 and "ar-speaker-0" in stems[0] and "ar-speaker-1" in stems[1]


def test_per_sentence_voice_and_speed_override_are_used(win, project):
    page = win.pages["nav_dubbing"]
    eng = ToneEngine(); page.engine = eng; page.refresh(); page.load(project)
    cb, sp = page.cue_table.cellWidget(0, 5), page.cue_table.cellWidget(0, 6)
    cb.setCurrentIndex(cb.findData("v3")); sp.setValue(1.2)
    assert page.project["cues"][0]["dub_voice"] == "v3" and page.project["cues"][0]["dub_speed"] == 1.2
    page.b_go.click(); _done(page)
    assert ("جملة أولى للاختبار", "v3", 1.2) in eng.calls            # sentence 1 got ITS voice and speed
    assert ("جملة ثانية من متحدث آخر", "v2", 1.0) in eng.calls        # the others still follow their speaker
    sp.setValue(0.0); cb.setCurrentIndex(0)                          # back to automatic
    assert page.project["cues"][0]["dub_voice"] is None and page.project["cues"][0]["dub_speed"] is None


def test_listen_to_the_original_sentence_for_comparison(win, project):
    import wave
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    page.cue_table.selectRow(1)                                      # 4.0 - 7.0 s
    page.listen_original()
    assert wait_for(lambda: getattr(page, "orig_wav", None) is not None, 15)
    with wave.open(page.orig_wav) as w:
        assert w.getnframes() / w.getframerate() == pytest.approx(3.4, abs=0.1)


def test_original_level_control_changes_the_mix(win, project, ff, tmp_path):
    from test_dubbing import read_any, rms
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    page.cb_mode.setCurrentIndex(page.cb_mode.findData("under")); page.ck_video.setChecked(False)
    levels = {}
    for db in (-12.0, -36.0):
        page.sp_db.setValue(db)
        page.b_go.click()
        assert wait_for(lambda: page.thread is None and page.result_audio, 60)
        x = read_any(ff, page.result_audio)
        levels[db] = rms(x[int(11.3 * 16000):int(11.9 * 16000)])      # after the last sentence: the original alone
        page.result_audio = None
    assert levels[-36.0] < levels[-12.0] * 0.2, levels                # 24 dB lower is far quieter (not just different)


def test_dragging_a_block_moves_the_sentence_in_time(win, project):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from ovt.gui.timeline import LANE_H, PAD
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    _wave_ready(page)
    tl = page.timeline
    px = lambda t: int(t / tl.duration * tl.width())
    y_dub, y_orig = 2 * PAD + LANE_H + 20, PAD + 20
    # drag sentence 2 (4.0-7.0 s) two seconds to the right
    QTest.mousePress(tl, Qt.LeftButton, Qt.NoModifier, QPoint(px(5.5), y_dub))
    QTest.mouseMove(tl, QPoint(px(6.5), y_dub))
    assert tl.drag_delta == pytest.approx(1.0, abs=0.1)                  # live preview while the button is down
    QTest.mouseMove(tl, QPoint(px(7.5), y_dub))
    QTest.mouseRelease(tl, Qt.LeftButton, Qt.NoModifier, QPoint(px(7.5), y_dub))
    shift = page.project["cues"][1]["dub_shift"]
    assert shift == pytest.approx(2.0, abs=0.1) and float(page.cue_table.item(1, 4).text()) == pytest.approx(shift)
    assert [round(a, 1) for a, _b, _s, _r in tl.spans][1] == pytest.approx(4.0 + shift, abs=0.05)
    # dragging on the ORIGINAL lane only selects, never moves
    QTest.mousePress(tl, Qt.LeftButton, Qt.NoModifier, QPoint(px(1.5), y_orig))
    QTest.mouseMove(tl, QPoint(px(4.0), y_orig)); QTest.mouseRelease(tl, Qt.LeftButton, Qt.NoModifier, QPoint(px(4.0), y_orig))
    assert not page.project["cues"][0].get("dub_shift")
    # a tiny wobble (< 50 ms) is a click, not a move
    QTest.mousePress(tl, Qt.LeftButton, Qt.NoModifier, QPoint(px(9.0), y_dub)); QTest.mouseRelease(tl, Qt.LeftButton, Qt.NoModifier, QPoint(px(9.0), y_dub))
    assert not page.project["cues"][2].get("dub_shift")


def test_style_column_and_background_mode_wiring(win, project, monkeypatch):
    from ovt.dubbing.job import cues_from_project
    page = win.pages["nav_dubbing"]
    eng = ToneEngine(); page.engine = eng; page.refresh(); page.load(project)
    pf = page.cue_table.cellWidget(1, 7)
    assert [pf.itemData(i) for i in range(pf.count())][:3] == ["neutral", "calm", "excited"]
    pf.setCurrentIndex(pf.findData("sad"))
    assert page.project["cues"][1]["dub_perf"] == "sad" and cues_from_project(page.project)[1].performance == "sad"
    page.b_go.click(); _done(page)
    assert ("جملة ثانية من متحدث آخر", "v2", 0.88) in eng.calls                     # 'sad' slowed this sentence only (x0.88)
    pf.setCurrentIndex(pf.findData("neutral"))
    assert page.project["cues"][1]["dub_perf"] is None
    # background mode: level default switches, and without the model the page says what to do
    page.cb_mode.setCurrentIndex(page.cb_mode.findData("background"))
    assert page.sp_db.value() == 0.0 and page.ctx.t("dub_need_sep") in page.status.text()
    page.cb_mode.setCurrentIndex(page.cb_mode.findData("duck"))
    assert page.sp_db.value() == -18.0


def test_split_speaker_button_applies_declines_and_can_be_undone(win, project, monkeypatch):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    fake = {"new_id": "2", "rows": [2], "separable": True, "cosine": 0.1, "margin": 0.8, "sizes": (2, 1)}
    monkeypatch.setattr("ovt.dubbing.job.split_speaker_in_project", lambda paths, proj, speaker: dict(fake))
    ids = lambda: [page.table.item(r, 0).data(256) for r in range(page.table.rowCount())]
    page.cue_table.selectRow(0)                                      # a sentence of speaker "0"
    page.b_split.click()
    assert wait_for(lambda: page.sp_thread is None, 10)
    assert [c["speaker"] for c in page.project["cues"]] == ["0", "1", "2"] and ids() == ["0", "1", "2"]
    assert page.merge_speakers("2", "0") == 1 and ids() == ["0", "1"]                     # undo with merge
    # unclear voices: the user is asked; "No" leaves everything as it was, "Yes" applies it
    fake.update(separable=False, margin=0.2)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    page.cue_table.selectRow(0); page.b_split.click()
    assert wait_for(lambda: page.sp_thread is None, 10)
    assert [c["speaker"] for c in page.project["cues"]] == ["0", "1", "0"] and page.status.text() == page.ctx.t("dub_split_declined")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    page.cue_table.selectRow(0); page.b_split.click()
    assert wait_for(lambda: page.sp_thread is None, 10)
    assert page.project["cues"][2]["speaker"] == "2"


def test_split_without_a_speaker_model_explains(win, project):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    page.cue_table.selectRow(0); page.b_split.click()
    assert wait_for(lambda: page.sp_thread is None, 10)
    assert "speaker model" in page.status.text()


def test_reference_voice_buttons(win, project, tmp_path, monkeypatch, ff):
    import wave
    from PySide6.QtWidgets import QInputDialog
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    # add a reference voice from any audio file
    src = tmp_path / "تسجيل صوتي.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x10" * 32000)
    page._add_reference(str(src))
    ref = page.ctx.paths.home / "voices" / "تسجيل_صوتي.wav"
    assert ref.is_file() and "تسجيل_صوتي" in page.status.text()
    with wave.open(str(ref)) as w:
        assert w.getframerate() == 24000 and w.getnchannels() == 1
    page._add_reference(str(tmp_path / "missing.mp3"))
    assert page.status.text() == page.ctx.t("dub_ref_failed")
    # clone the selected speaker from the original video
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("ممثل رئيسي", True))
    page.cue_table.selectRow(0)                                       # speaker "0": sentences 1 and 3 = 2.5 s + 3.0 s
    page.b_clone.click()
    assert wait_for(lambda: page.dl is None, 20)
    assert (page.ctx.paths.home / "voices" / "ممثل_رئيسي.wav").is_file() and "ممثل_رئيسي" in page.status.text()


def test_chatterbox_download_is_confirmed_first(win, monkeypatch):
    page = win.pages["nav_dubbing"]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    page.download_chatterbox("small")
    assert asked and "EXPERIMENTAL" in asked[0] or "تجريبي" in asked[0]
    assert page.dl is None                                           # declined: nothing started
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    monkeypatch.setattr(downloader, "download_chatterbox", lambda paths, models, variant, **k: {"id": "chatterbox-ar"})
    page.download_chatterbox("small")
    assert wait_for(lambda: page.dl is None, 10) and page.ctx.t("m_dl_done") in page.status.text()


def test_lipsync_option_without_the_model_fails_clearly_and_downloads_are_confirmed(win, project, monkeypatch):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    page.ck_lip.setChecked(True)
    page.b_go.click()
    assert wait_for(lambda: page.thread is None, 30)
    assert "lip-sync model" in page.status.text() and page.b_go.isEnabled()          # a clear message, page still usable
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    page.download_lip("wav2lip-gan")
    assert asked and "PERSONAL" in asked[0] and page.dl is None                       # the licence is shown BEFORE anything is downloaded
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    monkeypatch.setattr(downloader, "download_lip_model", lambda paths, models, key, **k: {"id": key})
    page.download_lip("wav2lip-gan")
    assert wait_for(lambda: page.dl is None, 10) and page.ctx.t("m_dl_done") in page.status.text()


def test_settings_survive_closing_and_reopening_the_project(win, project):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    cb = page.table.cellWidget(1, 2); cb.setCurrentIndex(cb.findData("v3"))
    page.table.cellWidget(1, 3).setValue(1.15)
    page.cb_mode.setCurrentIndex(page.cb_mode.findData("under")); page.sp_db.setValue(-30.0)
    page.ck_stems.setChecked(True); page.ck_video.setChecked(False)
    page.cue_table.item(0, 3).setText("نص معدَّل ومحفوظ")
    page.b_go.click()
    assert wait_for(lambda: page.thread is None and page.result_audio, 60)
    saved = json.loads(project.read_text(encoding="utf-8"))                          # written automatically after the success
    assert saved["cues"][0]["text"] == "نص معدَّل ومحفوظ" and saved["dub_settings"]["cast"]["1"] == {"voice": "v3", "speed": 1.15}
    # a brand-new page object (as after restarting the program) restores everything
    from ovt.gui.pages_dubbing import DubbingPage
    fresh = DubbingPage(page.ctx)
    fresh.engine = ToneEngine(); fresh.refresh(); fresh.load(project)
    assert fresh.table.cellWidget(1, 2).currentData() == "v3" and fresh.table.cellWidget(1, 3).value() == 1.15
    assert fresh.cb_mode.currentData() == "under" and fresh.sp_db.value() == -30.0       # the level was NOT reset by the mode restore
    assert fresh.ck_stems.isChecked() and not fresh.ck_video.isChecked() and fresh.cue_table.item(0, 3).text() == "نص معدَّل ومحفوظ"
    # a voice that is no longer installed falls back to the automatic suggestion instead of breaking the table
    saved["dub_settings"]["cast"]["1"]["voice"] = "uninstalled-voice"
    project.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    fresh.load(project)
    assert fresh.table.cellWidget(1, 2).currentData() in ("v1", "v2", "v3")


def test_dubbing_errors_go_to_the_error_log(win, project):
    page = win.pages["nav_dubbing"]
    page.engine = ToneEngine(); page.refresh(); page.load(project)
    page.ck_lip.setChecked(True); page.b_go.click()
    assert wait_for(lambda: page.thread is None, 30)
    log = (page.ctx.paths.logs / "errors.log").read_text(encoding="utf-8")
    assert "[dubbing:" in log and "lip-sync model" in log


def test_dub_button_on_the_home_page_opens_the_dubbing_page(win, project):
    from types import SimpleNamespace
    home, page = win.pages["nav_home"], win.pages["nav_dubbing"]
    got = []
    home.open_in_dubbing.connect(got.append)
    home.selected = lambda: SimpleNamespace(result=SimpleNamespace(outputs={"project": str(project)}), status="done")
    home.dub_selected()
    assert got == [str(project)]
    page.engine = ToneEngine()
    win.open_dubbing(str(project))
    assert page.project is not None and page.project_path == project and win.nav.currentRow() == [k for k, _ in __import__("ovt.gui.main_window", fromlist=["NAV"]).NAV].index("nav_dubbing")
    home.selected = lambda: SimpleNamespace(result=SimpleNamespace(outputs={"srt": "x.srt"}), status="done")
    home.dub_selected()
    assert got == [str(project)]                                                       # a job without a project file cannot be dubbed
