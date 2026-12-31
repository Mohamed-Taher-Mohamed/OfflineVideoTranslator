import json
from pathlib import Path
from typing import List

from PySide6.QtCore import Qt, QTimer
import re
import shutil

from PySide6.QtWidgets import (QAbstractItemView, QLineEdit, QSpinBox, QStyledItemDelegate, QCheckBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .notify import notify
from ..outputs import folder_for
from .flow import FlowLayout, RowTable
from .pages_preview import HAVE_MM, PreviewPage
from .studio import CueStrip, WordList
from .burn_dialog import BurnDialog
from ..burn import save_subtitles
from .ui import Columns
from .. import cue_ops
from .. import subtitles as sub
from ..errors import OVTError
from ..fsutil import atomic_write_json, atomic_write_text


_AR = re.compile(r"[\u0600-\u06ff]")


class DirectionDelegate(QStyledItemDelegate):
    """Chooses reading direction per cell from its content, so English text keeps its punctuation in the
    right place inside an RTL window (and Arabic stays RTL)."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        arabic = bool(_AR.search(option.text))
        option.direction = Qt.RightToLeft if arabic else Qt.LeftToRight
        option.displayAlignment = (Qt.AlignRight if arabic else Qt.AlignLeft) | Qt.AlignVCenter


class EditorPage(QWidget):
    COLS = ["#", "e_col_start", "e_col_end", "e_col_src", "e_col_tr"]

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.cues: List[sub.Cue] = []
        self.path = ""
        self.project = None          # the loaded *.ovtproject.json (None for a plain subtitle file)
        self.dirty = False
        self._stamp = None
        self._autosave = QTimer(self); self._autosave.setSingleShot(True); self._autosave.setInterval(800)
        self._autosave.timeout.connect(self.flush)
        t = ctx.t
        lay = QVBoxLayout(self)
        row = FlowLayout()
        self.b_open, self.b_save, self.b_txt = QPushButton(t("e_open")), QPushButton(t("e_save")), QPushButton(t("e_save_txt"))
        self.sp = QDoubleSpinBox()
        self.sp.setRange(-3600, 3600); self.sp.setDecimals(3); self.sp.setSingleStep(0.1)
        self.b_shift, self.b_reset = QPushButton(t("e_apply_shift")), QPushButton(t("e_reset_time"))
        for w in (self.b_open, self.b_save, self.b_txt, QLabel(t("e_shift")), self.sp, self.b_shift, self.b_reset):
            row.addWidget(w)

        lay.addLayout(row)

        tools = FlowLayout()
        self.b_video, self.b_undo, self.b_redo = QPushButton(t("e_video")), QPushButton(t("e_undo")), QPushButton(t("e_redo"))
        self.b_merge, self.b_split = QPushButton(t("e_merge")), QPushButton(t("e_split"))
        self.ed_find, self.ed_repl = QLineEdit(), QLineEdit()
        self.ed_find.setPlaceholderText(t("e_find")); self.ed_repl.setPlaceholderText(t("e_repl"))
        for e in (self.ed_find, self.ed_repl):
            e.setFixedWidth(150)
        self.b_find, self.b_replace = QPushButton(t("e_find_next")), QPushButton(t("e_replace_all"))
        self.b_export = QPushButton(t("e_export_video"))
        self.b_burn = QPushButton(t("e_burn"))
        for w in (self.b_video, self.b_undo, self.b_redo, self.b_merge, self.ed_find, self.b_find, self.ed_repl,
                  self.b_replace, self.b_export, self.b_burn):
            tools.addWidget(w)
        lay.addLayout(tools)
        self.undo_stack, self.redo_stack = [], []
        self.lbl = QLabel("")
        self.lbl.setObjectName("hint")
        lay.addWidget(self.lbl)
        self.table = RowTable(0, 5)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setMinimumHeight(165)
        self.table.setHorizontalHeaderLabels([c if c == "#" else t(c) for c in self.COLS])
        self.table.verticalHeader().setVisible(False)
        self.delegate = DirectionDelegate(self.table)
        self.table.setItemDelegateForColumn(3, self.delegate)
        self.table.setItemDelegateForColumn(4, self.delegate)
        header = self.table.horizontalHeader()
        header.moveSection(4, 3)            # the translation is what is being edited: show it before the original
        header.setSectionResizeMode(4, header.ResizeMode.Stretch)
        header.setMinimumSectionSize(36)
        self.table.setColumnWidth(0, 40); self.table.setColumnWidth(1, 102); self.table.setColumnWidth(2, 102)
        self.table.setColumnWidth(3, 130)
        work = Columns(breakpoint=860)
        self.video = PreviewPage(ctx)
        self.video.embed()
        work.add(self.video, 4)
        work.add(self.table, 5)
        lay.addWidget(work, 1)

        marks = FlowLayout()
        self.b_set_start, self.b_set_end = QPushButton(t("e_set_start")), QPushButton(t("e_set_end"))
        self.b_zin, self.b_zout = QPushButton("+"), QPushButton("−")
        hint = QLabel(t("e_strip_hint")); hint.setObjectName("hint")
        self.ck_follow = QCheckBox(t("e_follow"))       # off: playing must not change which line the buttons edit
        marks.addWidget(self.ck_follow)
        for w in (self.b_set_start, self.b_set_end, self.b_zin, self.b_zout, hint):
            marks.addWidget(w)
        lay.addLayout(marks)
        self.strip = CueStrip()
        lay.addWidget(self.strip)

        self.words = WordList()
        self.words.setMaximumHeight(52); self.words.setMinimumHeight(44)
        lay.addWidget(self.words)
        words = FlowLayout()
        self.b_separate, self.b_each = QPushButton(t("e_separate")), QPushButton(t("e_each"))
        self.sp_group = QSpinBox(); self.sp_group.setRange(1, 20); self.sp_group.setValue(1)
        for w in (self.b_separate, self.b_split, QLabel(t("e_group")), self.sp_group, self.b_each):
            words.addWidget(w)
        lay.addLayout(words)
        self._loading = False
        self.current = -1
        self.b_video.clicked.connect(self.pick_video)
        self.b_undo.clicked.connect(self.undo)
        self.b_redo.clicked.connect(self.redo)
        self.b_merge.clicked.connect(self.merge_selected)
        self.b_split.clicked.connect(self.split_at_word)
        self.b_separate.clicked.connect(self.separate_selected)
        self.b_each.clicked.connect(lambda: self.split_every(self.sp_group.value()))
        self.b_find.clicked.connect(self.find)
        self.ed_find.returnPressed.connect(self.find)
        self.b_replace.clicked.connect(self.replace)
        self.b_export.clicked.connect(self.export_video_dialog)
        self.b_burn.clicked.connect(self.burn_dialog)
        self.b_set_start.clicked.connect(lambda: self.set_edge("start"))
        self.b_set_end.clicked.connect(lambda: self.set_edge("end"))
        self.b_zin.clicked.connect(lambda: self.strip.zoom(1.5))
        self.b_zout.clicked.connect(lambda: self.strip.zoom(1 / 1.5))
        self.table.itemSelectionChanged.connect(self.on_select)
        self.strip.seek.connect(lambda s: self.video.seek_ms(s * 1000))
        self.strip.picked.connect(lambda i: self.select(i, seek=False))
        self.strip.drag_started.connect(self.remember)
        self.strip.changed.connect(self.on_strip)
        self.video.moved.connect(self.on_video_time)
        self.b_open.clicked.connect(self.pick)
        self.b_save.clicked.connect(self.save_dialog)
        self.b_txt.clicked.connect(self.export_txt_dialog)
        self.b_shift.clicked.connect(lambda: self.shift(self.sp.value()))
        self.b_reset.clicked.connect(self.reset_timing)
        self.table.itemChanged.connect(self.on_edit)

    # ---- loading ----
    def pick(self):
        f, _ = QFileDialog.getOpenFileName(self, self.ctx.t("e_open"), "", "Project/SRT (*.ovtproject.json *.srt *.vtt *.ass)")
        if f:
            self.load(f)

    def load(self, path):
        if not self.confirm_discard():
            return
        p = Path(path)
        try:
            if p.name.endswith(".ovtproject.json"):
                d = json.loads(p.read_text(encoding="utf-8"))
                cues = [sub.Cue.from_dict(c) for c in d["cues"]]
                for c, raw in zip(cues, d["cues"]):
                    c.raw = raw                  # keeps the dubbing choices of this sentence when saving
                project = d
            else:
                cues, project = sub.load_subtitles(p), None
                for c in cues:
                    c.source_text = ""
        except (OSError, ValueError, KeyError, TypeError, OVTError) as e:
            self.lbl.setText("%s: %s" % (p.name, e))
            return
        self.cues, self.project, self.path, self.dirty = cues, project, str(p), False
        self._stamp = self._mtime()
        self.lbl.setText(self.path)
        self.undo_stack, self.redo_stack = [], []
        self.current = -1
        self.render()
        source = (project or {}).get("source_path") or ""
        if source and Path(source).is_file():
            self.video.load_video(source)
        else:
            self.video.unload()                  # never show (or export) the previous project's video

    # ---- video + selection ----
    def pick_video(self):
        f, _ = QFileDialog.getOpenFileName(self, self.ctx.t("e_video"), "", "Video (*.mp4 *.mkv *.mov *.avi *.webm *.m4v);;All (*)")
        if f:
            self.video.load_video(f)

    def sync(self):
        """Picture, strip and word chips follow the list at once."""
        self.video.refresh_cues(self.cues)
        self.strip.set_cues(self.cues, self.current)
        self.words.set_text(self.cues[self.current].text if 0 <= self.current < len(self.cues) else "")

    def select(self, i, seek=True):
        if 0 <= i < len(self.cues):
            self.table.selectRow(i)
            self.table.scrollToItem(self.table.item(i, 0))
            if seek:
                self.video.seek_ms(self.cues[i].start * 1000 + 1)

    def on_select(self):
        rows = sorted({x.row() for x in self.table.selectedItems()})
        if self._loading or not rows:
            return
        current = self.table.currentRow() if self.table.currentRow() in rows else rows[0]
        if current != self.current:
            self.current = current
            self.sync()
            c = self.cues[current]
            self.strip.show_time(c.start)
            if not self.playing():
                self.video.seek_ms(c.start * 1000 + 1)

    def playing(self):
        return HAVE_MM and self.video.player.playbackState() == self.video.player.PlaybackState.PlayingState

    def on_video_time(self, sec):
        self.strip.set_position(sec)
        if self.ck_follow.isChecked() and self.playing() and self.table.state() != QAbstractItemView.EditingState:
            for i, c in enumerate(self.cues):
                if c.start <= sec <= c.end:
                    if i != self.current:
                        self.table.selectRow(i)
                        self.table.scrollToItem(self.table.item(i, 0))
                    break

    def hideEvent(self, e):
        if self.playing():
            self.video.player.pause()
        super().hideEvent(e)

    # ---- undo / redo ----
    def remember(self):
        self.undo_stack.append(cue_ops.clone(self.cues))
        del self.undo_stack[:-100]
        self.redo_stack.clear()

    def _restore(self, take, put):
        if take:
            put.append(cue_ops.clone(self.cues))
            self.cues = take.pop()
            self.current = min(self.current, len(self.cues) - 1)
            self.mark_dirty()
            self.render()

    def undo(self):
        self._restore(self.undo_stack, self.redo_stack)

    def redo(self):
        self._restore(self.redo_stack, self.undo_stack)

    # ---- split / merge / words ----
    def _replace_cues(self, first, count, new):
        self.remember()
        self.cues[first:first + count] = new
        self.current = first
        self.mark_dirty()
        self.render()
        self.select(first, seek=False)

    def merge_selected(self):
        rows = sorted({x.row() for x in self.table.selectedItems()})
        if len(rows) < 2 or rows != list(range(rows[0], rows[-1] + 1)):
            self.lbl.setText(self.ctx.t("e_need_merge"))
            return
        self._replace_cues(rows[0], len(rows), [cue_ops.merge(self.cues[rows[0]:rows[-1] + 1])])

    def _split(self, pieces):
        if len(pieces) < 2:
            self.lbl.setText(self.ctx.t("e_need_words"))
            return
        self._replace_cues(self.current, 1, pieces)

    def separate_selected(self):
        chosen = self.words.chosen()
        if chosen is None or not 0 <= self.current < len(self.cues):
            self.lbl.setText(self.ctx.t("e_need_words"))
            return
        self._split(cue_ops.separate_words(self.cues[self.current], *chosen))

    def split_at_word(self):
        chosen = self.words.chosen()
        if chosen is None or chosen[0] == 0 or not 0 <= self.current < len(self.cues):
            self.lbl.setText(self.ctx.t("e_need_words"))
            return
        w = self.cues[self.current].text.split()
        self._split(cue_ops.split_groups(self.cues[self.current], [w[:chosen[0]], w[chosen[0]:]]))

    def split_every(self, n):
        if 0 <= self.current < len(self.cues):
            self._split(cue_ops.every_n_words(self.cues[self.current], n))

    # ---- timing against the video ----
    def set_edge(self, edge):
        if not 0 <= self.current < len(self.cues):
            return
        c, now = self.cues[self.current], self.video.pos_ms / 1000.0
        self.remember()
        if edge == "start":
            c.start = now
            c.end = max(c.end, now + 0.04)
        else:
            c.end = max(now, c.start + 0.04)
        self.mark_dirty()
        self.update_row(self.current)

    def on_strip(self, i):
        self.mark_dirty()
        self.update_row(i)

    def update_row(self, r):
        self._loading = True
        self.table.item(r, 1).setText(sub.fmt_ts(self.cues[r].start))
        self.table.item(r, 2).setText(sub.fmt_ts(self.cues[r].end))
        self._loading = False
        self.sync()

    # ---- find / replace ----
    def find(self):
        needle = self.ed_find.text().strip()
        i = cue_ops.find_next(self.cues, needle, self.current) if needle and self.cues else None
        if i is None:
            self.lbl.setText(self.ctx.t("e_not_found"))
        else:
            self.select(i)

    def replace(self):
        before = cue_ops.clone(self.cues)
        n = cue_ops.replace_all(self.cues, self.ed_find.text(), self.ed_repl.text())
        if n:
            self.undo_stack.append(before)
            self.redo_stack.clear()
            self.mark_dirty()
            self.render()
        self.lbl.setText(self.ctx.t("e_replaced") % n)

    # ---- video with the edited subtitles ----
    def export_video(self, video, out_dir) -> Path:
        from ..export import export_with_subtitles
        tmp = self.ctx.paths.temp / "edited.ar.srt"
        problems = self.save_srt(tmp)
        if problems:
            raise OVTError("; ".join(problems[:5]))
        return export_with_subtitles(self.ctx.ffmpeg_factory(), Path(video), tmp, Path(out_dir))

    def export_video_dialog(self):
        video = self.video.video_path
        if not video or not self.cues:
            self.lbl.setText(self.ctx.t("e_need_video"))
            return
        try:                                              # streams are copied, not re-encoded: seconds, not minutes
            out = self.export_video(video, folder_for(self.ctx.settings, "video", Path(video).parent))
        except (OSError, OVTError) as e:
            self.lbl.setText(str(e))
            notify(self, str(e), "error")
            return
        self.lbl.setText(self.ctx.t("e_saved") + ": " + str(out))
        notify(self, self.ctx.t("e_saved") + "\n" + str(out))

    def burn_dialog(self):
        video = self.video.video_path
        if not video or not self.cues:
            self.lbl.setText(self.ctx.t("e_need_video"))
            return
        if self.playing():
            self.video.player.pause()
        BurnDialog(self.ctx, video, self.cues, self).exec()

    # ---- project persistence ----
    def _mtime(self):
        try:
            return Path(self.path).stat().st_mtime_ns
        except OSError:
            return None

    def mark_dirty(self):
        self.dirty = True
        if self.project is not None:
            self._autosave.start()

    def flush(self) -> bool:
        """Write pending edits into the project file (atomic). The first change keeps a copy of the original."""
        self._autosave.stop()
        if not self.dirty or self.project is None:
            return True
        p = Path(self.path)
        try:
            self.project["edited"] = True
            backup = p.with_name(p.name + ".bak")
            if p.is_file() and not backup.exists():
                shutil.copy2(p, backup)
            self.project["cues"] = [dict(getattr(c, "raw", {}), **c.to_dict())
                                    for c in sorted(self.cues, key=lambda c: c.start)]
            atomic_write_json(p, self.project)
        except (OSError, OVTError) as e:
            self.lbl.setText(str(e))             # stays dirty: the next edit or page change tries again
            return False
        self.dirty, self._stamp = False, self._mtime()
        return True

    def reload_if_changed(self):
        """Another page (dubbing) saved the same project: show its version, never overwrite it with an old one."""
        if self.project is not None and not self.dirty and self._mtime() != self._stamp:
            self.load(self.path)

    def confirm_discard(self) -> bool:
        """True when it is safe to drop what is loaded. Projects are saved; a plain subtitle file asks first."""
        if not self.dirty:
            return True
        if self.project is not None and self.flush():
            return True
        return QMessageBox.question(self, self.ctx.t("e_unsaved_title"), self.ctx.t("e_unsaved")) == QMessageBox.Yes

    def render(self):
        self._loading = True
        self.table.setRowCount(len(self.cues))
        for r, c in enumerate(self.cues):
            vals = [str(r + 1), sub.fmt_ts(c.start), sub.fmt_ts(c.end), c.source_text, c.text]
            for k, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if k in (0, 3):
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(r, k, it)
        self._loading = False
        self.sync()

    # ---- editing ----
    def on_edit(self, item):
        if self._loading:
            return
        r, k = item.row(), item.column()
        c = self.cues[r]
        before = cue_ops.clone(self.cues)
        if k in (1, 2):
            try:
                v = sub.parse_ts(item.text())
            except OVTError:
                self.lbl.setText(self.ctx.t("e_bad_time"))
                self.render()
                return
            if (k == 1 and v >= c.end) or (k == 2 and v <= c.start):
                self.lbl.setText(self.ctx.t("e_bad_times"))
                self.render()
                return
            if k == 1:
                c.start = v
            else:
                c.end = v
        elif k == 4:
            c.text = item.text()
        else:
            return
        self.undo_stack.append(before)
        self.redo_stack.clear()
        self.mark_dirty()
        self.sync()

    def shift(self, delta):
        self.remember()
        sub.shift(self.cues, delta)
        self.mark_dirty()
        self.render()

    def reset_timing(self):
        self.remember()
        sub.reset_timing(self.cues)
        self.mark_dirty()
        self.render()

    # ---- saving ----
    def save_srt(self, path) -> List[str]:
        """Write and validate (SRT, or VTT / ASS by extension). Returns list of problems (empty = valid)."""
        if Path(path).suffix.lower() in (".vtt", ".ass"):
            return save_subtitles(path, self.cues)
        s = self.ctx.settings
        sub.write_srt(sorted(self.cues, key=lambda c: c.start), path, s.utf8_bom, s.rtl_marks)
        return sub.validate_srt(path)

    def save_dialog(self):
        default = str(Path(self.path).with_suffix("")) + ".edited.srt" if self.path else "subtitles.ar.srt"
        f, _ = QFileDialog.getSaveFileName(self, self.ctx.t("e_save"), default,
                                           "SRT (*.srt);;WebVTT (*.vtt);;ASS (*.ass)")
        if not f:
            return
        probs = self.save_srt(f)
        notify(self, "; ".join(probs[:3]) if probs else "%s\n%s" % (self.ctx.t("e_saved"), f), "error" if probs else "ok")
        if not probs and self.project is None:
            self.dirty = False
        if probs:
            QMessageBox.warning(self, self.ctx.t("e_invalid"), "\n".join(probs[:8]))
        else:
            self.lbl.setText(self.ctx.t("e_saved") + ": " + f)

    def export_txt_dialog(self):
        f, _ = QFileDialog.getSaveFileName(self, self.ctx.t("e_save_txt"), "transcript.txt", "TXT (*.txt)")
        if f:
            atomic_write_text(f, sub.to_txt(self.cues))
