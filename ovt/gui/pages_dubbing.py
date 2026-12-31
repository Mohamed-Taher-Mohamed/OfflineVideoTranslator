"""Dubbing page: pick a finished translation project, choose a voice per speaker, generate the Arabic dub, get a new video."""
import os
import shutil
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QScrollArea, QInputDialog, QCheckBox, QGroupBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QMenu, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .notify import notify
from .ui import Columns
from .flow import FlowLayout, RowTable
from .. import downloader
from ..dubbing.engines.multi import default_engine
from ..dubbing.job import cues_from_project, load_project
from ..dubbing.render import PERFORMANCE, VoiceSetting, auto_cast
from ..errors import OVTError
from ..fsutil import atomic_write_json
from .timeline import KEEP, TimelineView
from .workers import DownloadThread, DubThread, FuncThread

MAX_SHIFT = 30.0
EAGER_ROWS = 150          # up to this many sentences every row gets its controls at once
MODES = [("duck", "dub_mode_duck"), ("under", "dub_mode_under"), ("replace", "dub_mode_replace"), ("background", "dub_mode_background")]


class DubbingPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.project = None
        self.project_path = None
        self.thread = None
        self.dl = None
        try:
            ffmpeg = ctx.ffmpeg_factory().ffmpeg
        except OVTError:
            ffmpeg = "ffmpeg"                 # not installed yet: the window must still open (see the setup dialog)
        self.engine = default_engine(ctx.paths, ctx.models, ffmpeg,
                                     ctx.settings.device if ctx.settings.device in ("auto", "cpu", "cuda", "dml") else "auto")
        self.last_dir = None
        t = ctx.t
        lay = QVBoxLayout(self)
        self.voice_note = QLabel(); self.voice_note.setWordWrap(True); self.voice_note.setObjectName("hint")
        lay.addWidget(self.voice_note)
        self.dl_bar = QProgressBar(); self.dl_bar.setVisible(False)
        lay.addWidget(self.dl_bar)
        row = FlowLayout()
        self.b_open = QPushButton(t("dub_open_project")); self.b_dl = QPushButton(t("dub_dl_voice"))
        self.lbl_proj = QLabel(t("dub_no_project")); self.lbl_proj.setWordWrap(True)
        row.addWidget(self.b_open); row.addWidget(self.b_dl); row.addWidget(self.lbl_proj)
        lay.addLayout(row)
        self.table = QTableWidget(0, 4); self.table.setMinimumHeight(150)
        self.table.setHorizontalHeaderLabels([t("dub_col_speaker"), t("dub_col_cues"), t("dub_col_voice"), t("dub_col_speed")])
        self.table.horizontalHeader().setStretchLastSection(True)
        upper = Columns(breakpoint=820)
        cast = QGroupBox(t("dub_cast_title")); cv = QVBoxLayout(cast); cv.addWidget(self.table)
        upper.add(cast, 3)
        lay.addWidget(upper)
        zrow = QHBoxLayout()
        zrow.addWidget(QLabel(t("dub_timeline")))
        self.b_zin, self.b_zout = QPushButton("+"), QPushButton("−")
        for b in (self.b_zin, self.b_zout):
            b.setFixedWidth(32); zrow.addWidget(b)
        zrow.addStretch(1)
        lay.addLayout(zrow)
        self.timeline = TimelineView()
        self.timeline.labels = (t("dub_lane_orig"), t("dub_lane_dub"))
        self.tl_scroll = QScrollArea(); self.tl_scroll.setWidget(self.timeline); self.tl_scroll.setFixedHeight(self.timeline.height() + 22)
        lay.addWidget(self.tl_scroll)
        self.b_zin.clicked.connect(lambda: self.timeline.set_zoom(self.timeline.zoom * 1.6))
        self.b_zout.clicked.connect(lambda: self.timeline.set_zoom(self.timeline.zoom / 1.6))
        self.timeline.cue_clicked.connect(lambda r: self.cue_table.selectRow(r))
        self.timeline.cue_shifted.connect(self.on_block_dragged)
        self.wf = None
        self.cue_table = RowTable(0, 8); self.cue_table.setMinimumHeight(300)
        self.cue_table.setHorizontalHeaderLabels(["#", t("dub_col_time"), t("dub_col_speaker"), t("dub_col_text"), t("dub_col_shift"),
                                                  t("dub_col_voice1"), t("dub_col_speed1"), t("dub_col_perf")])
        self.cue_table.horizontalHeader().setStretchLastSection(True)
        self.cue_table.setAlternatingRowColors(True)
        self.cue_table.horizontalHeader().setMinimumSectionSize(110)
        self.cue_table.setColumnWidth(3, 280)
        self.cue_table.setSelectionBehavior(QTableWidget.SelectRows)
        bulk = FlowLayout()
        self.cb_filter, self.cb_bulk_voice, self.cb_bulk_spk = QComboBox(), QComboBox(), QComboBox()
        self.cb_bulk_spk.setEditable(True)
        self.b_bulk_voice, self.b_bulk_spk = QPushButton(t("dub_apply_voice")), QPushButton(t("dub_apply_spk"))
        self.b_select_shown = QPushButton(t("dub_select_shown"))
        for w in (QLabel(t("dub_show")), self.cb_filter, self.b_select_shown, self.cb_bulk_voice, self.b_bulk_voice,
                  self.cb_bulk_spk, self.b_bulk_spk):
            bulk.addWidget(w)
        lay.addLayout(bulk)
        self.cb_filter.currentIndexChanged.connect(self.apply_filter)
        self.b_select_shown.clicked.connect(self.select_shown)
        self.b_bulk_voice.clicked.connect(lambda: self.set_voice_for_selected(self.cb_bulk_voice.currentData()))
        self.b_bulk_spk.clicked.connect(lambda: self.set_speaker_for_selected(self.cb_bulk_spk.currentText()))
        lay.addWidget(self.cue_table, 2)
        crow = FlowLayout()
        self.b_listen, self.b_regen, self.b_save = QPushButton(t("dub_listen")), QPushButton(t("dub_regen")), QPushButton(t("dub_save_edits"))
        self.b_play_result = QPushButton(t("dub_play_result")); self.b_play_result.setEnabled(False)
        self.b_merge = QPushButton(t("dub_merge"))
        self.b_split = QPushButton(t("dub_split"))
        self.b_addref, self.b_clone = QPushButton(t("dub_add_ref")), QPushButton(t("dub_clone"))
        self.sp_thread = None
        self.saved_cast = {}
        self.b_orig = QPushButton(t("dub_listen_original"))
        for b in (self.b_listen, self.b_orig, self.b_regen, self.b_merge, self.b_split, self.b_addref, self.b_clone, self.b_save, self.b_play_result):
            crow.addWidget(b)
        lay.addLayout(crow)
        mix = QGroupBox(t("dub_mix_title")); mv = QVBoxLayout(mix)
        opt = FlowLayout()
        opt.addWidget(QLabel(t("dub_mode")))
        self.cb_mode = QComboBox()
        for code, key in MODES:
            self.cb_mode.addItem(t(key), code)
        self.cb_mode.setMinimumWidth(240)
        opt.addWidget(self.cb_mode)
        self.cb_mode.currentIndexChanged.connect(self.on_mode_changed)
        self.ck_keep = QCheckBox(t("dub_keep_tracks")); self.ck_keep.setChecked(True)
        self.ck_video = QCheckBox(t("dub_make_video")); self.ck_video.setChecked(True)
        self.ck_stems = QCheckBox(t("dub_stems"))
        self.ck_lip = QCheckBox(t("dub_lipsync"))
        self.sp_db = QDoubleSpinBox(); self.sp_db.setRange(-60.0, 0.0); self.sp_db.setSingleStep(1.0); self.sp_db.setValue(-18.0)
        self.sp_db.setSuffix(" dB")
        opt.addWidget(self.sp_db)
        mv.addLayout(opt)
        for box in (self.ck_keep, self.ck_video, self.ck_stems, self.ck_lip):
            mv.addWidget(box)
        mv.addStretch(1)
        upper.add(mix, 2)
        row2 = FlowLayout()
        self.b_go, self.b_cancel, self.b_folder = QPushButton(t("dub_generate")), QPushButton(t("dub_cancel")), QPushButton(t("dub_open_folder"))
        self.b_cancel.setEnabled(False); self.b_folder.setEnabled(False)
        for b in (self.b_go, self.b_cancel, self.b_folder):
            row2.addWidget(b)
        lay.addLayout(row2)
        self.bar = QProgressBar(); self.bar.setRange(0, 100)
        self.status = QLabel(""); self.status.setWordWrap(True)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(150); self.log.setMinimumHeight(70)
        lay.addWidget(self.bar); lay.addWidget(self.status); lay.addWidget(self.log)
        self.player = None
        self._dirty, self._baseline, self._stamp = False, None, None
        self._autosave = QTimer(self); self._autosave.setSingleShot(True); self._autosave.setInterval(800)
        self._autosave.timeout.connect(self.flush)
        self.preview_wav = None
        self._filling = False
        self.cue_table.itemChanged.connect(self.on_cue_edited)
        self._with_widgets = set()
        bar = self.cue_table.verticalScrollBar()
        bar.valueChanged.connect(self._show_visible_widgets)
        bar.rangeChanged.connect(self._show_visible_widgets)
        self.b_listen.clicked.connect(self.listen_selected)
        self.b_regen.clicked.connect(self.regenerate_selected)
        self.b_save.clicked.connect(self.save_edits)
        self.b_merge.clicked.connect(self.merge_dialog)
        self.b_split.clicked.connect(self.split_selected_speaker)
        self.b_addref.clicked.connect(self.add_reference_file)
        self.b_clone.clicked.connect(self.clone_selected_speaker)
        self.b_orig.clicked.connect(self.listen_original)
        self.cue_table.itemSelectionChanged.connect(self.on_selection)
        self.b_play_result.clicked.connect(lambda: self.play(self.result_audio))
        self.result_audio = None
        self.b_open.clicked.connect(self.choose_project)
        self.b_dl.clicked.connect(self.download_menu)
        self.b_go.clicked.connect(self.start)
        self.b_cancel.clicked.connect(self.cancel)
        self.b_folder.clicked.connect(self.open_folder)
        self.refresh()

    # ---- voices ----
    def refresh(self):
        voices = self.engine.voices()
        self.voices = voices
        t = self.ctx.t
        if voices:
            self.voice_note.setText(t("dub_voices_ready") % len(voices) + "\n" + t("dub_variant_note"))
        else:
            self.voice_note.setText(t("dub_no_voices"))
        self.b_go.setEnabled(bool(voices) and self.project is not None and self.thread is None)
        if self.project is not None:
            self.fill_table()

    def download_menu(self):
        if self.dl:
            return
        menu = QMenu(self)
        for key, info in downloader.TTS_CATALOG.items():
            menu.addAction("%s  (~%d MB)  — %s" % (key, info["approx_mb"], info["desc"]), lambda k=key: self.download_voice(k))
        menu.addSeparator()
        menu.addAction(self.ctx.t("dub_dl_chatterbox_full"), lambda: self.download_chatterbox("full"))
        menu.addAction(self.ctx.t("dub_dl_chatterbox_small"), lambda: self.download_chatterbox("small"))
        menu.addSeparator()
        for key, info in downloader.LIP_CATALOG.items():
            menu.addAction("%s — %s" % (key, info["desc"]), lambda k=key: self.download_lip(k))
        menu.addSeparator()
        for key, info in downloader.SEP_CATALOG.items():
            menu.addAction("%s  (~%d MB)  — %s" % (key, info["approx_mb"], info["desc"]), lambda k=key: self.download_sep(k))
        menu.exec(self.b_dl.mapToGlobal(self.b_dl.rect().bottomLeft()))

    def download_sep(self, key):
        info = downloader.SEP_CATALOG[key]
        if self.dl or QMessageBox.question(self, self.ctx.t("m_download"), self.ctx.t("m_dl_confirm") % ("%s (~%d MB)\n%s" % (key, info["approx_mb"], info["license"]))) != QMessageBox.Yes:
            return
        self.status.setText(self.ctx.t("m_working"))
        self.dl = DownloadThread(lambda p, c: downloader.download_sep_model(self.ctx.paths, self.ctx.models, key,
                                                                      progress=p, cancel=c))
        self.dl.watch(self.dl_bar)
        self.dl.ok.connect(self._dl_ok)
        self.dl.err.connect(self._dl_err)
        self.dl.start()

    def download_lip(self, key):
        info = downloader.LIP_CATALOG[key]
        if self.dl or QMessageBox.question(self, self.ctx.t("m_download"), self.ctx.t("m_dl_confirm") % ("%s\n%s" % (key, info["license"]))) != QMessageBox.Yes:
            return
        self.status.setText(self.ctx.t("m_working"))
        self.dl = DownloadThread(lambda p, c: downloader.download_lip_model(self.ctx.paths, self.ctx.models, key,
                                                                      progress=p, cancel=c))
        self.dl.watch(self.dl_bar)
        self.dl.ok.connect(self._dl_ok)
        self.dl.err.connect(self._dl_err)
        self.dl.start()

    def download_chatterbox(self, variant):
        if self.dl or QMessageBox.question(self, self.ctx.t("m_download"), self.ctx.t("dub_dl_chatterbox_confirm")) != QMessageBox.Yes:
            return
        self.status.setText(self.ctx.t("m_working"))
        self.dl = DownloadThread(lambda p, c: downloader.download_chatterbox(self.ctx.paths, self.ctx.models, variant,
                                                                      progress=p, cancel=c))
        self.dl.watch(self.dl_bar)
        self.dl.ok.connect(self._dl_ok)
        self.dl.err.connect(self._dl_err)
        self.dl.start()

    def add_reference_file(self):
        """Use any recording as a voice to clone (converted to 24 kHz mono WAV in <program>/voices)."""
        f, _ = QFileDialog.getOpenFileName(self, self.ctx.t("dub_add_ref"), str(Path.home()), "Audio (*.wav *.mp3 *.m4a *.flac *.ogg *.aac);;All (*)")
        if f:
            self._add_reference(f)

    def _add_reference(self, src):
        import re
        import subprocess
        from ..media import _NO_WINDOW
        name = re.sub(r"[^\w\-]", "_", Path(src).stem, flags=re.UNICODE).strip("_")[:40] or "voice"
        out_dir = self.ctx.paths.home / "voices"; out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / (name + ".wav")
        try:
            ffmpeg = self.ctx.ffmpeg_factory().ffmpeg
        except OVTError as e:
            self.status.setText(str(e))
            return
        r = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-t", "20", "-ac", "1", "-ar", "24000", "-y", str(out)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
        if r.returncode != 0:
            out.unlink(missing_ok=True)
            self.status.setText(self.ctx.t("dub_ref_failed"))
            return
        self.status.setText(self.ctx.t("dub_ref_added") % name)
        self.refresh()

    def clone_selected_speaker(self):
        """Build a reference clip from the selected sentence's speaker in the ORIGINAL video, to dub in a similar voice."""
        rows = self.selected_rows()
        if not rows or self.project is None or self.dl:
            return
        speaker = str(self.project["cues"][rows[0]].get("speaker", "") or "")
        default = "speaker_%s" % (speaker or "1")
        name, ok = QInputDialog.getText(self, self.ctx.t("dub_clone"), self.ctx.t("dub_clone_name"), text=default)
        if not ok or not name.strip():
            return
        proj, paths = self.project, self.ctx.paths
        self.status.setText(self.ctx.t("m_working"))

        def work():
            from ..dubbing.job import build_reference_voice
            return build_reference_voice(paths, proj, speaker, name)
        self.dl = FuncThread(work)
        self.dl.ok.connect(lambda p: (setattr(self, "dl", None), self.status.setText(self.ctx.t("dub_ref_added") % Path(p).stem), self.refresh()))
        self.dl.err.connect(self._dl_err)
        self.dl.start()

    def download_voice(self, key):
        info = downloader.TTS_CATALOG[key]
        if QMessageBox.question(self, self.ctx.t("m_download"), self.ctx.t("m_dl_confirm") % ("%s (~%d MB)\n%s" % (key, info["approx_mb"], info["license"]))) != QMessageBox.Yes:
            return
        self.status.setText(self.ctx.t("m_working"))
        self.dl = DownloadThread(lambda p, c: downloader.download_tts_voice(self.ctx.paths, self.ctx.models, key,
                                                                      progress=p, cancel=c))
        self.dl.watch(self.dl_bar)
        self.dl.ok.connect(self._dl_ok)
        self.dl.err.connect(self._dl_err)
        self.dl.start()

    def _dl_ok(self, m):
        self.dl = None
        self.status.setText(self.ctx.t("m_dl_done") + ": " + m["id"])
        self.refresh()

    def _dl_err(self, code, msg):
        self.dl = None
        self.status.setText("[%s] %s" % (code, msg))
        QMessageBox.warning(self, "Error", msg)

    # ---- project ----
    def choose_project(self):
        start = self.ctx.settings.output_dir or str(Path.home())
        f, _ = QFileDialog.getOpenFileName(self, self.ctx.t("dub_open_project"), start, "Project (*.ovtproject.json);;JSON (*.json)")
        if f:
            self.load(f)

    def load(self, path):
        if not self.flush():
            return
        try:
            project = load_project(path)
        except OVTError as e:
            self.status.setText(str(e)); return          # what was open stays open and usable
        self.project = project
        self.project_path = Path(path)
        self.apply_settings(self.project.get("dub_settings") or {})
        cues = cues_from_project(self.project)
        self.lbl_proj.setText("%s — %d %s" % (self.project_path.name, len(cues), self.ctx.t("dub_cues")))
        self.fill_cues()
        self.fill_table()
        self.refresh()
        self._dirty, self._baseline, self._stamp = False, self.collect_settings(), self._mtime()
        self.load_original_wave()

    def fill_cues(self):
        self._filling = True
        cues = cues_from_project(self.project)
        self.cue_table.setRowCount(len(cues))
        for r, c in enumerate(cues):
            vals = [str(c.index), "%.1f – %.1f" % (c.start, c.end), c.speaker or "-", c.text, "%g" % c.shift_s]
            for k, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if k in (0, 1):
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.cue_table.setItem(r, k, it)
        self._with_widgets = set()
        if len(cues) <= EAGER_ROWS:
            for r in range(len(cues)):
                self._ensure_row_widgets(r)
        self.cue_table.resizeColumnsToContents()
        self.cue_table.setColumnWidth(3, max(self.cue_table.columnWidth(3), 280))
        if len(cues) > EAGER_ROWS:              # widgets appear as rows are scrolled into view
            for col, width in ((5, 190), (6, 90), (7, 130)):
                self.cue_table.setColumnWidth(col, width)
            self._show_visible_widgets()
        self._filling = False
        self.fill_bulk_choices()
        self.update_timeline()

    # ---- many sentences at once ----
    def fill_bulk_choices(self):
        t = self.ctx.t
        cues = (self.project or {}).get("cues", [])
        speakers = sorted({str(c.get("speaker") or "") for c in cues} - {""}, key=lambda x: (len(x), x))
        keep = self.cb_filter.currentData()
        self.cb_filter.blockSignals(True)
        self.cb_filter.clear()
        self.cb_filter.addItem(t("dub_all"), None)
        for s in speakers:
            n = sum(1 for c in cues if str(c.get("speaker") or "") == s)
            self.cb_filter.addItem(t("dub_one") % (s, n), s)
        self.cb_filter.setCurrentIndex(max(0, self.cb_filter.findData(keep)))
        self.cb_filter.blockSignals(False)
        self.cb_bulk_voice.clear()
        self.cb_bulk_voice.addItem(t("dub_by_speaker"), "")
        for v in self.voices:
            self.cb_bulk_voice.addItem(v.name, v.id)
        self.cb_bulk_spk.clear()
        self.cb_bulk_spk.addItems(speakers or ["1"])
        self.apply_filter()

    def apply_filter(self, *_):
        want = self.cb_filter.currentData()
        for r, c in enumerate((self.project or {}).get("cues", [])):
            self.cue_table.setRowHidden(r, want is not None and str(c.get("speaker") or "") != want)
        self._show_visible_widgets()

    def select_shown(self):
        model, sel = self.cue_table.model(), self.cue_table.selectionModel()
        sel.clearSelection()
        for r in range(self.cue_table.rowCount()):
            if not self.cue_table.isRowHidden(r):
                sel.select(model.index(r, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)

    def _chosen_rows(self):
        return [i.row() for i in self.cue_table.selectionModel().selectedRows()
                if not self.cue_table.isRowHidden(i.row())]

    def set_voice_for_selected(self, voice_id):
        rows = self._chosen_rows()
        for r in rows:
            self.project["cues"][r]["dub_voice"] = voice_id or None
        self._after_bulk(rows)

    def set_speaker_for_selected(self, speaker):
        rows = self._chosen_rows()
        for r in rows:
            self.project["cues"][r]["speaker"] = speaker.strip()
        self._after_bulk(rows)

    def _after_bulk(self, rows):
        if not rows:
            self.status.setText(self.ctx.t("dub_select_first"))
            return
        self.mark_dirty()
        self.fill_table()
        self.status.setText(self.ctx.t("dub_applied") % len(rows))

    def _show_visible_widgets(self, *_):
        """Three controls per sentence for a whole film (thousands) froze the window for seconds: build what is seen."""
        t = self.cue_table
        n = t.rowCount()
        if self.project is None or n <= EAGER_ROWS:
            return
        first = max(t.rowAt(0), 0)
        last = t.rowAt(max(t.viewport().height() - 1, 0))
        last = first + 40 if last < 0 else last
        for r in range(max(first - 5, 0), min(last + 15, n)):
            self._ensure_row_widgets(r)

    def _ensure_row_widgets(self, r: int):
        if r in self._with_widgets:
            return
        self._with_widgets.add(r)
        cb = QComboBox()
        cb.addItem(self.ctx.t("dub_by_speaker"), "")
        for v in self.voices:
            cb.addItem(v.name, v.id)
        cb.setCurrentIndex(max(cb.findData(self.project["cues"][r].get("dub_voice") or ""), 0))
        cb.currentIndexChanged.connect(lambda _i, r=r, cb=cb: self._set_cue(r, "dub_voice", cb.currentData() or None))
        sp = QDoubleSpinBox(); sp.setRange(0.0, 1.35); sp.setSingleStep(0.05); sp.setSpecialValueText(self.ctx.t("dub_auto"))
        sp.setValue(float(self.project["cues"][r].get("dub_speed") or 0.0))
        sp.valueChanged.connect(lambda v, r=r: self._set_cue(r, "dub_speed", (v if v >= 0.7 else None)))
        self.cue_table.setCellWidget(r, 5, cb); self.cue_table.setCellWidget(r, 6, sp)
        pf = QComboBox()
        for key in PERFORMANCE:
            pf.addItem(self.ctx.t("dub_perf_" + key), key)
        pf.setCurrentIndex(max(pf.findData(self.project["cues"][r].get("dub_perf") or "neutral"), 0))
        pf.currentIndexChanged.connect(lambda _i, r=r, pf=pf: self._set_cue(r, "dub_perf", None if pf.currentData() == "neutral" else pf.currentData()))
        self.cue_table.setCellWidget(r, 7, pf)

    # ---- timeline / comparison ----
    def update_timeline(self, orig=KEEP, dub=KEEP, duration=None):
        if self.project is None:
            return
        cues = cues_from_project(self.project)
        order = {sp: i for i, sp in enumerate(sorted({c.speaker for c in cues}))}
        dur = duration or max([c.end + max(c.shift_s, 0) for c in cues] + [1.0])
        self.timeline.set_data(duration=dur, orig=orig, dub=dub,
                               spans=[(c.start + c.shift_s, c.end + c.shift_s, order[c.speaker], c.index - 1) for c in cues])

    def on_block_dragged(self, row: int, delta: float):
        """The user dragged a sentence's block: add the distance to its shift (via the table cell, so one code path validates)."""
        if self.project is None or not (0 <= row < len(self.project["cues"])):
            return
        cur = float(self.project["cues"][row].get("dub_shift", 0.0) or 0.0)
        new = max(-MAX_SHIFT, min(MAX_SHIFT, round(cur + delta, 2)))
        it = self.cue_table.item(row, 4)
        if it is not None:
            it.setText("%g" % new)                                 # fires on_cue_edited -> stores it and redraws the timeline

    def on_selection(self):
        rows = self.selected_rows()
        self.timeline.selected = rows[0] if rows else -1
        self.timeline.update()

    def _video(self):
        v = Path((self.project or {}).get("source_path", ""))
        return v if v.is_file() else None

    def load_original_wave(self):
        v = self._video()
        if v is None or self.wf is not None:
            return
        ctx = self.ctx
        track = int(((self.project or {}).get("options") or {}).get("audio_track", 0) or 0)

        def work():
            from ..dubbing.waveform import envelope
            ff = ctx.ffmpeg_factory()
            info = ff.probe(v)
            if not info.audio_tracks:
                return info.duration, None
            return info.duration, envelope(ff, v, info.duration, 3000, min(track, len(info.audio_tracks) - 1))
        self.wf = FuncThread(work)
        self.wf.ok.connect(self._orig_wave_ready)
        self.wf.err.connect(lambda *_: setattr(self, "wf", None))      # the timeline is a convenience: never block on it
        self.wf.start()

    def _orig_wave_ready(self, res):
        self.wf = None
        self.update_timeline(orig=res[1], duration=res[0])

    def listen_original(self):
        """Play the ORIGINAL audio of the selected sentence, to compare with its dub."""
        rows = self.selected_rows()
        v = self._video()
        if not rows or v is None or self.dl:
            return
        c = cues_from_project(self.project)[rows[0]]
        ctx = self.ctx
        track = int(((self.project or {}).get("options") or {}).get("audio_track", 0) or 0)

        def work():
            import tempfile
            wav = Path(tempfile.mkdtemp(prefix="ovt_orig_")) / "orig.wav"
            ctx.ffmpeg_factory().extract_wav(v, track, max(0.0, c.start - 0.2), (c.end - c.start) + 0.4, wav)
            return str(wav)
        self.dl = FuncThread(work)
        self.dl.ok.connect(self._orig_ready)
        self.dl.err.connect(self._dl_err)
        self.dl.start()

    def _orig_ready(self, path):
        self.dl = None
        self.orig_wav = path
        self.status.setText(self.ctx.t("dub_ready_to_listen"))
        self.play(path)

    def on_cue_edited(self, item):
        if self._filling or self.project is None:
            return
        c = self.project["cues"][item.row()]
        if item.column() == 2:                                   # reassign this sentence to another speaker (or a new id)
            new = item.text().strip()
            c["speaker"] = "" if new == "-" else new
            self.mark_dirty()
            self.fill_table()
            self.refresh()
            self.update_timeline()
        elif item.column() == 3:
            c["text"] = item.text()
            self.mark_dirty()
        elif item.column() == 4:
            try:
                c["dub_shift"] = max(-MAX_SHIFT, min(MAX_SHIFT, float(item.text().replace(",", "."))))
                self.mark_dirty()
            except ValueError:
                item.setText("%g" % float(c.get("dub_shift", 0.0) or 0.0))
            self.update_timeline()

    def merge_speakers(self, src: str, dst: str) -> int:
        """All sentences of speaker `src` become speaker `dst` (the same person detected under two ids)."""
        n = 0
        for c in self.project["cues"]:
            if str(c.get("speaker", "") or "") == src:
                c["speaker"] = dst; n += 1
        if n:
            self.mark_dirty()
        self.fill_cues(); self.fill_table(); self.refresh()
        return n

    def merge_dialog(self):
        if self.project is None:
            return
        spk = sorted({str(c.get("speaker", "") or "") for c in self.project["cues"]})
        if len(spk) < 2:
            return
        src, ok = QInputDialog.getItem(self, self.ctx.t("dub_merge"), self.ctx.t("dub_merge_from"), spk, 0, False)
        if not ok:
            return
        rest = [x for x in spk if x != src]
        dst, ok = QInputDialog.getItem(self, self.ctx.t("dub_merge"), self.ctx.t("dub_merge_into"), rest, 0, False)
        if ok:
            self.merge_speakers(src, dst)

    def split_selected_speaker(self):
        """Ask the program to tell whether the selected sentence's speaker is really two people (voice fingerprints)."""
        rows = self.selected_rows()
        if not rows or self.project is None or self.sp_thread:
            return
        speaker = str(self.project["cues"][rows[0]].get("speaker", "") or "")
        proj, paths = self.project, self.ctx.paths
        self.status.setText(self.ctx.t("dub_splitting"))

        def work():
            from ..dubbing.job import split_speaker_in_project
            return split_speaker_in_project(paths, proj, speaker)
        self.sp_thread = FuncThread(work)
        self.sp_thread.ok.connect(lambda res, sp=speaker: self._split_ready(sp, res))
        self.sp_thread.err.connect(self._split_err)
        self.sp_thread.start()

    def _split_err(self, code, msg):
        self.sp_thread = None
        self.status.setText("[%s] %s" % (code, msg))
        QMessageBox.warning(self, "Error", msg)

    def _split_ready(self, speaker, res):
        self.sp_thread = None
        if not res["separable"] and QMessageBox.question(self, self.ctx.t("dub_split"), self.ctx.t("dub_split_unclear") % res["margin"]) != QMessageBox.Yes:
            self.status.setText(self.ctx.t("dub_split_declined"))
            return
        for i in res["rows"]:
            self.project["cues"][i]["speaker"] = res["new_id"]
        self.mark_dirty()
        self.fill_cues(); self.fill_table(); self.refresh()
        self.status.setText(self.ctx.t("dub_split_done") % (len(res["rows"]), res["new_id"]))

    def selected_rows(self):
        return sorted({i.row() for i in self.cue_table.selectedItems()})

    def collect_settings(self) -> dict:
        return {"cast": {spk: {"voice": vs.voice_id, "speed": vs.speed} for spk, vs in self.cast().items()},
                "mode": self.cb_mode.currentData(), "original_db": self.sp_db.value(), "keep_original": self.ck_keep.isChecked(),
                "make_video": self.ck_video.isChecked(), "stems": self.ck_stems.isChecked(), "lipsync": self.ck_lip.isChecked()}

    def apply_settings(self, st: dict):
        """Restore what the user chose last time for THIS project (voices per speaker, mix mode, level, options)."""
        self.saved_cast = dict(st.get("cast") or {})
        if not st:
            return
        self.cb_mode.blockSignals(True)
        self.cb_mode.setCurrentIndex(max(self.cb_mode.findData(st.get("mode", "duck")), 0))
        self.cb_mode.blockSignals(False)
        self.sp_db.setValue(float(st.get("original_db", self.sp_db.value())))
        self.ck_keep.setChecked(bool(st.get("keep_original", True)))
        self.ck_video.setChecked(bool(st.get("make_video", True)))
        self.ck_stems.setChecked(bool(st.get("stems", False)))
        self.ck_lip.setChecked(bool(st.get("lipsync", False)))

    # ---- persistence ----
    def _mtime(self):
        try:
            return self.project_path.stat().st_mtime_ns
        except (OSError, AttributeError):
            return None

    def _set_cue(self, row: int, key: str, value):
        if self.project is None or not 0 <= row < len(self.project["cues"]):
            return
        self.project["cues"][row][key] = value
        self.mark_dirty()

    def mark_dirty(self):
        if self.project is not None:
            self.project["edited"] = True          # exports must use these sentences, not the first SRT
        self._dirty = True
        self._autosave.start()

    def flush(self) -> bool:
        """Save only if something changed since loading / the last save (sentences, voices or mix settings)."""
        self._autosave.stop()
        if self.project is None or self.project_path is None:
            return True
        if self._dirty or self.collect_settings() != self._baseline:
            return self.save_edits(quiet=True)
        return True

    def reload_if_changed(self):
        """The subtitle editor saved the same project: pick up its text before anything here is saved."""
        if self.project is None or self._dirty or self._mtime() == self._stamp or not self.project_path.is_file():
            return
        if self.thread is None:
            self.load(self.project_path)
            return
        try:                        # a running job keeps its own copy: refresh only what is shown (and saved later)
            self.project = load_project(self.project_path)
        except OVTError as e:
            self.status.setText(str(e))
            return
        self._stamp = self._mtime()
        self.fill_cues()

    def save_edits(self, quiet: bool = False) -> bool:
        if self.project is None or self.project_path is None:
            return True
        settings = self.collect_settings()
        try:
            if not self._dirty and self._stamp is not None and self._mtime() != self._stamp:
                self.project = load_project(self.project_path)     # changed elsewhere: keep that, add our settings
                self.fill_cues()
            self.project["dub_settings"] = settings
            backup = self.project_path.with_name(self.project_path.name + ".bak")
            if self.project_path.is_file() and not backup.exists():
                shutil.copy2(self.project_path, backup)
            atomic_write_json(self.project_path, self.project)
        except (OSError, OVTError) as e:
            self.status.setText(str(e))
            self._dirty = True                  # keep it pending: retried later, and closing asks first
            return False
        self._dirty, self._baseline, self._stamp = False, settings, self._mtime()
        if not quiet:
            self.status.setText(self.ctx.t("dub_saved"))
            notify(self, self.ctx.t("dub_saved"))
        return True

    def _log_error(self, code, msg):
        import datetime
        try:
            with open(self.ctx.paths.logs / "errors.log", "a", encoding="utf-8") as f:
                f.write("=== %s ===\n[dubbing:%s] %s\n" % (datetime.datetime.now().isoformat(timespec="seconds"), code, msg))
        except OSError:
            pass

    def play(self, path):
        if not path or not os.path.isfile(str(path)):
            return
        if os.environ.get("OVT_PREVIEW_AUDIO", "1") == "0":
            return                                              # headless/broken audio stack: the file exists, playing is skipped
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        if self.player is None:
            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.player.setAudioOutput(self.audio)
        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.player.play()

    def listen_selected(self):
        """Voice ONE sentence with its speaker's current voice/speed and play it (nothing else is generated)."""
        rows = self.selected_rows()
        if not rows or not self.voices or self.thread or self.dl:
            return
        cue = cues_from_project(self.project)[rows[0]]
        vs = self.cast().get(cue.speaker)
        from ..dubbing.textnorm import speakable
        spoken = speakable(cue.text)
        if not vs or not spoken.strip():
            return
        import tempfile, wave
        import numpy as np
        eng = self.engine
        self.status.setText(self.ctx.t("dub_working"))

        def work():
            x = np.asarray(eng.synthesize(spoken, cue.voice_id or vs.voice_id, cue.speed or vs.speed), dtype=np.float32)
            p = Path(tempfile.mkdtemp(prefix="ovt_prev_")) / "cue.wav"
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(eng.sample_rate))
                w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            return str(p)
        self.dl = FuncThread(work)
        self.dl.ok.connect(self._listen_ready)
        self.dl.err.connect(self._dl_err)
        self.dl.start()

    def _listen_ready(self, path):
        self.dl = None
        self.preview_wav = path
        self.status.setText(self.ctx.t("dub_ready_to_listen"))
        self.play(path)

    def regenerate_selected(self):
        rows = self.selected_rows()
        if rows:
            self.start(regenerate={r + 1 for r in rows})

    def fill_table(self):
        cues = cues_from_project(self.project)
        speakers = sorted({c.speaker for c in cues})
        counts = {s: sum(1 for c in cues if c.speaker == s) for s in speakers}
        suggestion = auto_cast(speakers, self.voices) if self.voices else {}
        old = {self.table.item(r, 0).data(256): (self.table.cellWidget(r, 2).currentData(), self.table.cellWidget(r, 3).value())
               for r in range(self.table.rowCount())}
        self.table.setRowCount(len(speakers))
        for r, s in enumerate(speakers):
            it = QTableWidgetItem(s if s else self.ctx.t("dub_single_speaker")); it.setData(256, s)
            self.table.setItem(r, 0, it)
            self.table.setItem(r, 1, QTableWidgetItem(str(counts[s])))
            cb = QComboBox()
            for v in self.voices:
                cb.addItem(v.name + ("  ⚠ NC" if v.commercial_use == "no" else "") + ("  ⚠ تجريبي" if "تجريبي" in v.notes else ""), v.id)
            saved = self.saved_cast.get(s) or {}
            base = old.get(s) or ((saved.get("voice") if cb.findData(saved.get("voice")) >= 0 else None) or (suggestion[s].voice_id if s in suggestion else None),
                                  float(saved.get("speed", 1.0) or 1.0))
            cb.setCurrentIndex(max(cb.findData(base[0]), 0))
            sp = QDoubleSpinBox(); sp.setRange(0.7, 1.35); sp.setSingleStep(0.05); sp.setValue(base[1])
            self.table.setCellWidget(r, 2, cb); self.table.setCellWidget(r, 3, sp)
        self.table.resizeColumnsToContents()

    def on_mode_changed(self):
        """Background mode mixes the separated music/effects at normal level; the other modes lower the original."""
        bg = self.cb_mode.currentData() == "background"
        self.sp_db.setValue(0.0 if bg else -18.0)
        if bg and not self.ctx.models.list("sep"):
            self.status.setText(self.ctx.t("dub_need_sep"))

    def cast(self):
        return {self.table.item(r, 0).data(256): VoiceSetting(self.table.cellWidget(r, 2).currentData(), self.table.cellWidget(r, 3).value())
                for r in range(self.table.rowCount()) if self.table.cellWidget(r, 2).currentData()}

    # ---- running ----
    def start(self, regenerate=None):
        if self.thread or not self.project or not self.voices:
            return
        self.log.clear(); self.bar.setValue(0); self.b_folder.setEnabled(False)
        self.thread = DubThread(self.ctx.paths, self.project, self.engine, self.cast(), self.cb_mode.currentData(),
                                self.ck_keep.isChecked(), self.ck_video.isChecked(),
                                out_dir=self.ctx.settings.dir_audio or (str(self.project_path.parent) if self.project_path else None),
                                video_dir=self.ctx.settings.dir_video or None, regenerate=regenerate,
                                stems=self.ck_stems.isChecked(), original_db=self.sp_db.value(), lipsync=self.ck_lip.isChecked(),
                                device=self.ctx.settings.device if self.ctx.settings.device in ("auto", "cpu", "cuda", "dml") else "auto")
        self.thread.progress.connect(self.on_progress)
        self.thread.done.connect(self.on_done)
        self.thread.failed.connect(self.on_failed)
        self.thread.cancelled.connect(self.on_cancelled)
        self.b_go.setEnabled(False); self.b_cancel.setEnabled(True)
        self.status.setText(self.ctx.t("dub_working"))
        self.thread.start()

    def cancel(self):
        if self.thread:
            self.thread.request_cancel()
            self.status.setText(self.ctx.t("dub_cancelling"))

    def _end(self):
        t, self.thread = self.thread, None
        if t:
            t.wait(3000)
        self.b_cancel.setEnabled(False)
        self.b_go.setEnabled(bool(self.voices) and self.project is not None)

    def on_progress(self, done, total, msg):
        self.bar.setValue(int(100 * done / max(total, 1)))
        self.status.setText("%s (%d/%d)" % (msg, done, total))

    def on_done(self, res):
        self._end()
        self.bar.setValue(100)
        outs = res["outputs"]
        self.last_dir = str(Path(next(iter(outs.values()))).parent)
        self.b_folder.setEnabled(True)
        self.save_edits(quiet=True)                      # keep the edits + choices: next time the work continues from here
        self.result_audio = outs.get("mixed_wav") or outs.get("dub_wav")
        self._dub_wave(outs.get("dub_wav"), res["duration"])
        self.b_play_result.setEnabled(bool(self.result_audio))
        lines = [self.ctx.t("dub_done")] + ["  %s: %s" % (k, ", ".join(v) if isinstance(v, list) else v) for k, v in outs.items()]
        for kind, n in res["warning_counts"].items():
            lines.append("⚠ %s: %d — %s" % (kind, n, self.ctx.t("dub_warn_" + kind) if self.ctx.t("dub_warn_" + kind) != "dub_warn_" + kind else ""))
        for w in res["warnings"][:15]:
            lines.append("   #%d @%.1fs: %s" % (w["cue"], w["at"], w["kind"]))
        if res["shared_voice_speakers"]:
            lines.append("⚠ " + self.ctx.t("dub_shared") + ": " + ", ".join(res["shared_voice_speakers"]))
        self.log.setPlainText("\n".join(lines))
        self.status.setText(self.ctx.t("dub_done"))
        notify(self, "%s\n%s" % (self.ctx.t("dub_done"), outs.get("video") or outs.get("mixed_wav") or outs.get("dub_wav")))

    def _dub_wave(self, wav, duration):
        if not wav or self.wf is not None:
            return
        ctx = self.ctx

        def work():
            from ..dubbing.waveform import envelope
            return duration, envelope(ctx.ffmpeg_factory(), wav, duration, 3000)
        self.wf = FuncThread(work)
        self.wf.ok.connect(lambda r: (setattr(self, "wf", None), self.update_timeline(dub=r[1], duration=r[0])))
        self.wf.err.connect(lambda *_: setattr(self, "wf", None))
        self.wf.start()

    def on_failed(self, code, msg):
        self._end()
        self._log_error(code, msg)
        self.status.setText("[%s] %s" % (code, msg))
        self.log.setPlainText(msg)
        notify(self, msg, "error")

    def on_cancelled(self):
        self._end()
        self.status.setText(self.ctx.t("dub_cancelled"))

    def open_folder(self):
        if self.last_dir and os.path.isdir(self.last_dir):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_dir))
