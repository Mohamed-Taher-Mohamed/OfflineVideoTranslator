"""Voice packs: import/verify, safe download extraction, pitch-variant maths (with a stand-in generator),
and an OPT-IN real test with the real Nabra model (set OVT_TEST_NABRA_DIR to the extracted folder)."""
import io
import os
import tarfile
from pathlib import Path

import numpy as np
import pytest

from ovt import downloader
from ovt.dubbing.engines import sherpa_tts as st
from ovt.errors import ModelIntegrityError, OVTError
from ovt.models import ModelManager, detect_tts_pack
from test_gui import qapp  # noqa: F401  (session fixture for the Qt test below)


def make_pack(d: Path, kokoro=True, tokens=True):
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.int8.onnx").write_bytes(b"onnx" * 10)
    if tokens:
        (d / "tokens.txt").write_text("a 1\n")
    if kokoro:
        (d / "voices.bin").write_bytes(b"v" * 16)
    (d / "espeak-ng-data").mkdir(exist_ok=True)
    (d / "espeak-ng-data" / "ar_dict").write_bytes(b"dict")
    return d


def test_pack_kinds_detected_and_bad_folders_refused(tmp_path):
    assert detect_tts_pack(make_pack(tmp_path / "k")) == "kokoro"
    assert detect_tts_pack(make_pack(tmp_path / "p", kokoro=False)) == "vits"
    assert detect_tts_pack(make_pack(tmp_path / "n", tokens=False)) == ""
    mm = ModelManager(__import__("ovt.config", fromlist=["Paths"]).Paths(tmp_path / "h").ensure())
    with pytest.raises(ModelIntegrityError):
        mm.import_model("tts", make_pack(tmp_path / "n2", tokens=False), "bad")
    with pytest.raises(OVTError):
        mm.import_model("tts", tmp_path / "nonexistent.zip", "bad2")


def test_pack_import_keeps_nested_files_and_detects_damage(paths, tmp_path):
    mm = ModelManager(paths)
    m = mm.import_model("tts", make_pack(tmp_path / "k"), "nabra-ar", license="x", languages=["ar"])
    assert m["tts_type"] == "kokoro" and "espeak-ng-data/ar_dict" in m["files"]
    assert mm.list("tts")[0]["id"] == "nabra-ar" and mm.verify("tts", "nabra-ar") == []
    (Path(m["path"]) / "espeak-ng-data" / "ar_dict").write_bytes(b"tampered!")
    assert any("espeak-ng-data/ar_dict" in p for p in mm.verify("tts", "nabra-ar"))
    with pytest.raises(ModelIntegrityError):
        mm.require("tts", "nabra-ar")
    mm.delete("tts", "nabra-ar")
    assert mm.list("tts") == []


def _tar(path, members):
    with tarfile.open(path, "w:bz2") as tf:
        for name, data, kind in members:
            ti = tarfile.TarInfo(name)
            if kind == "sym":
                ti.type, ti.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))


def test_extraction_refuses_path_traversal_and_links(tmp_path):
    _tar(tmp_path / "a.tar.bz2", [("pack/ok.txt", b"1", "f"), ("../evil.txt", b"x", "f")])
    with pytest.raises(ModelIntegrityError):
        downloader._safe_extract_tar(tmp_path / "a.tar.bz2", tmp_path / "x1")
    assert not (tmp_path / "evil.txt").exists()
    _tar(tmp_path / "b.tar.bz2", [("pack/ok.txt", b"1", "f"), ("pack/link", b"", "sym")])
    with pytest.raises(ModelIntegrityError):
        downloader._safe_extract_tar(tmp_path / "b.tar.bz2", tmp_path / "x2")
    _tar(tmp_path / "c.tar.bz2", [("pack/ok.txt", b"1", "f")])
    assert downloader._safe_extract_tar(tmp_path / "c.tar.bz2", tmp_path / "x3").name == "pack"


def test_catalog_entries_are_complete():
    for k, v in downloader.TTS_CATALOG.items():
        assert v["file"].endswith(".tar.bz2") and v["license"] and v["desc"] and v["approx_mb"] > 0


def test_voice_list_comes_only_from_installed_packs_and_flags_licence(paths, tmp_path):
    mm = ModelManager(paths)
    eng = st.SherpaTTSEngine(mm)
    assert eng.voices() == []                                           # nothing installed -> no invented voices
    mm.import_model("tts", make_pack(tmp_path / "k"), "nabra-ar", name="نبرة", license="see card")
    mm.import_model("tts", make_pack(tmp_path / "p", kokoro=False), "piper-sa-miro", name="ميرو", license="CC BY-NC-SA 4.0 (NON-commercial)")
    v = {x.id: x for x in eng.voices()}
    assert set(v) == {"nabra-ar:base", "nabra-ar:deep", "nabra-ar:high", "piper-sa-miro:base"}
    assert v["piper-sa-miro:base"].commercial_use == "no" and v["nabra-ar:deep"].commercial_use == "unverified"


class _FakeGen:
    """Stands in for sherpa's OfflineTts ONLY to test the pitch/duration arithmetic; it is not speech."""
    def __init__(self, sr=22050):
        self.sr = sr

    def generate(self, text, sid=0, speed=1.0):
        n = int(len(text) * 0.05 / speed * self.sr)
        t = np.arange(n) / self.sr
        return type("A", (), {"samples": (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), "sample_rate": self.sr})()


def _freq(x, sr):
    return float(np.fft.rfftfreq(len(x), 1 / sr)[np.abs(np.fft.rfft(x * np.hanning(len(x)))).argmax()])


def test_pitch_variants_change_pitch_but_not_duration(paths, monkeypatch):
    eng = st.SherpaTTSEngine(ModelManager(paths))
    monkeypatch.setattr(eng, "_load", lambda mid: _FakeGen())
    base, deep, high = (eng.synthesize("x" * 60, "m:" + v, 1.0) for v in ("base", "deep", "high"))
    d0 = len(base) / st.OUT_SR
    assert d0 == pytest.approx(3.0, rel=0.02)
    assert len(deep) == pytest.approx(len(base), rel=0.02) and len(high) == pytest.approx(len(base), rel=0.02)
    f0, fd, fh = (_freq(a, st.OUT_SR) for a in (base, deep, high))
    assert fd == pytest.approx(f0 * 0.88, rel=0.03) and fh == pytest.approx(f0 * 1.12, rel=0.03) and fd < f0 < fh
    assert len(eng.synthesize("x" * 60, "m:base", 1.5)) == pytest.approx(len(base) / 1.5, rel=0.02)   # speed is real
    assert len(eng.synthesize("   ", "m:base")) == 0
    with pytest.raises(OVTError):
        eng.synthesize("a", "m:nonsense")


@pytest.mark.skipif(not os.environ.get("OVT_TEST_NABRA_DIR"), reason="opt-in: set OVT_TEST_NABRA_DIR to the extracted nabra-82m-arabic-int8 folder")
def test_real_nabra_voice_speaks_arabic_with_three_distinct_voices(paths):
    mm = ModelManager(paths)
    mm.import_model("tts", Path(os.environ["OVT_TEST_NABRA_DIR"]), "nabra-ar", name="Nabra", license="see card")
    eng = st.SherpaTTSEngine(mm)
    text = "مرحبا بكم في هذا الفيديو، سنتحدث اليوم عن موضوع مهم."
    out = {v: eng.synthesize(text, "nabra-ar:" + v) for v in ("base", "deep", "high")}
    for v, x in out.items():
        assert len(x) / st.OUT_SR > 2.0 and float(np.abs(x).max()) > 0.05, v          # real, non-silent speech
    assert abs(len(out["deep"]) - len(out["base"])) / len(out["base"]) < 0.05           # same duration
    assert len(eng.synthesize(text, "nabra-ar:base", 1.4)) < len(out["base"]) * 0.85    # speed works

    def f0(x):                                                                           # median autocorrelation pitch of voiced frames
        sr, fr, vals = st.OUT_SR, int(0.04 * st.OUT_SR), []
        for i in range(0, len(x) - fr, fr // 2):
            w = x[i:i + fr]
            if np.sqrt((w ** 2).mean()) < 0.03:
                continue
            ac = np.correlate(w, w, "full")[fr - 1:]
            lo, hi = int(sr / 400), int(sr / 70)
            vals.append(sr / (lo + int(np.argmax(ac[lo:hi]))))
        return float(np.median(vals))
    assert f0(out["deep"]) < f0(out["base"]) < f0(out["high"]), {k: f0(v) for k, v in out.items()}


def test_cli_imports_the_new_model_kinds(tmp_path):
    """The documented manual-import route `ovt models import --kind tts|sep|lip` really works."""
    from ovt import cli
    from ovt.config import Paths
    home = tmp_path / "home"
    onnx = tmp_path / "نموذج.onnx"; onnx.write_bytes(b"onnx")
    pack = make_pack(tmp_path / "pack")
    for kind, src in (("tts", pack), ("sep", onnx), ("lip", onnx)):
        assert cli.main(["--home", str(home), "models", "import", "--kind", kind, "--id", "m-" + kind, "--path", str(src), "--license", "test"]) == 0
    mm = ModelManager(Paths(home))
    assert {m["kind"] for m in mm.list()} == {"tts", "sep", "lip"}
    assert all(mm.verify(m["kind"], m["id"]) == [] for m in mm.list())


def test_models_page_buttons_import_the_new_model_kinds(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QInputDialog
    from ovt.config import Paths, Settings
    from ovt.gui.context import Ctx
    from ovt.gui.pages_models import ModelsPage
    from ovt.media import FFmpeg
    from test_gui import wait_for
    onnx = tmp_path / "model.onnx"; onnx.write_bytes(b"onnx")
    pack = make_pack(tmp_path / "pack")
    paths = Paths(tmp_path / "home2").ensure()
    ctx = Ctx(paths, Settings(), ModelManager(paths), None, lambda: FFmpeg())
    page = ModelsPage(ctx)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(onnx), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(pack))
    for kind in ("sep", "lip", "tts"):
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, k=kind, **kw: ("gui-" + k, True))
        page.import_pack(kind)
        assert wait_for(lambda: page.job is None, 10)
    assert {(m["kind"], m["id"]) for m in ctx.models.list()} == {("sep", "gui-sep"), ("lip", "gui-lip"), ("tts", "gui-tts")}
    assert page.table.rowCount() == 3                                  # they all show in the models table
