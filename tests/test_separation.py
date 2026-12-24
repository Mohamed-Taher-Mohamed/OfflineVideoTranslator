"""Dialogue/music separation: transform maths, segment stitching (with an identity stand-in model so any misalignment
shows up as an error), the dub job's 'background' mode, the downloader, and an OPT-IN test with the real MDX-Net model
(OVT_TEST_MDX_MODEL = path to UVR-MDX-NET-Inst_HQ_3.onnx, OVT_TEST_SPEECH_WAV = any real speech recording)."""
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from ovt import downloader
from ovt.dubbing.job import run_dub
from ovt.errors import OVTError
from ovt.models import ModelManager
from ovt.separation import mdx
from test_dubbing import ToneEngine, read_any, rms

SR = mdx.SR


def sdr(est, ref):
    return float(10 * np.log10((ref ** 2).sum() / (((est - ref) ** 2).sum() + 1e-12)))


def write_stereo(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())


def read_stereo(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32).reshape(-1, 2).T / 32768


def test_stft_istft_roundtrip_is_exact():
    x = (np.random.RandomState(1).randn(2, mdx.CHUNK) * 0.1).astype(np.float32)
    spec = mdx.stft(x)
    assert spec.shape == (2, mdx.N_FFT // 2 + 1, mdx.DIM_T)                  # exactly the model's 256 frames
    assert sdr(mdx.istft(spec, mdx.CHUNK), x) > 80
    z = mdx._from_model(mdx._to_model(spec))                                    # model packing keeps the 3072 lowest bins
    assert np.allclose(z[:, :mdx.DIM_F], spec[:, :mdx.DIM_F], atol=1e-4)


class IdentitySeparator(mdx.MDXSeparator):
    """The real chunking/overlap-add/segment code with a model that returns its input."""
    def __init__(self, model_path=None, device="cpu", threads=0, overlap=0.25):
        self.overlap, self.step, self.provider = overlap, int(mdx.CHUNK * (1 - overlap)), "identity"

    def _run(self, chunk):
        return chunk


def test_chunk_overlap_add_is_seamless():
    x = (np.random.RandomState(2).randn(2, int(mdx.CHUNK * 3.3)) * 0.1).astype(np.float32)
    y = IdentitySeparator().separate_array(x)
    assert y.shape == x.shape and sdr(y, x) > 60
    short = x[:, :5000]
    assert IdentitySeparator().separate_array(short).shape == short.shape


def test_segmented_file_processing_has_no_seams(ff, tmp_path, monkeypatch):
    monkeypatch.setattr(mdx, "MDXSeparator", IdentitySeparator)
    noise = (np.random.RandomState(3).randn(2, 12 * SR) * 0.1).astype(np.float32)
    src = tmp_path / "n.wav"; write_stereo(src, noise)
    r = mdx.separate_file(ff, "x.onnx", src, tmp_path / "bg.wav", tmp_path / "vo.wav", segment_s=3.0, xfade_s=0.5)
    bg, vo = read_stereo(tmp_path / "bg.wav"), read_stereo(tmp_path / "vo.wav")
    assert bg.shape == noise.shape and r["provider"] == "identity"
    assert sdr(bg, noise) > 35                                               # noise would expose ANY misalignment at the 3 s seams
    assert np.abs(vo).max() < 1e-3                                           # voices = mix - background = nothing
    assert not list(tmp_path.glob("*.part"))


def test_separation_cancel_leaves_no_files(ff, tmp_path, monkeypatch):
    import threading
    from ovt.errors import CancelledError
    monkeypatch.setattr(mdx, "MDXSeparator", IdentitySeparator)
    write_stereo(tmp_path / "n.wav", np.zeros((2, 3 * SR), np.float32) + 0.01)
    ev = threading.Event(); ev.set()
    with pytest.raises(CancelledError):
        mdx.separate_file(ff, "x.onnx", tmp_path / "n.wav", tmp_path / "bg.wav", cancel=ev)
    assert not list(tmp_path.glob("bg*"))


def test_download_sep_model_installs_and_lists(paths, monkeypatch):
    mm = ModelManager(paths)
    def fake_download(url, dest, **k):
        Path(dest).write_bytes(b"onnx-bytes")
        return Path(dest)
    monkeypatch.setattr(downloader, "download_file", fake_download)
    m = downloader.download_sep_model(paths, mm, "mdx-inst-hq3")
    assert m["id"] == "mdx-inst-hq3" and (Path(m["path"]) / "model.onnx").read_bytes() == b"onnx-bytes"
    assert mm.list("sep")[0]["id"] == "mdx-inst-hq3" and mm.verify("sep", "mdx-inst-hq3") == []
    with pytest.raises(OVTError):
        downloader.download_sep_model(paths, mm, "nope")


def test_background_mode_dubs_over_music_only_and_caches_the_separation(ff, media, paths, tmp_path, monkeypatch):
    """The ORIGINAL (440 Hz) must be gone and the 'background' (1000 Hz) present; the expensive separation runs once."""
    mm = ModelManager(paths)
    fake = tmp_path / "m.onnx"; fake.write_bytes(b"x")
    mm.import_model("sep", fake, "mdx-inst-hq3", name="m", license="t")
    calls = []

    def fake_separate(ff_, model, video, out_bg, out_vo=None, audio_index=0, device="cpu", progress=None, cancel=None, **k):
        calls.append(str(model))
        t = np.arange(int(12.0 * SR)) / SR
        write_stereo(out_bg, np.tile((0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), (2, 1)))
        return {"background": str(out_bg)}
    monkeypatch.setattr("ovt.separation.mdx.separate_file", fake_separate)
    proj = {"source_path": str(media["multi"]), "options": {"audio_track": 0},
            "cues": [{"start": 1.0, "end": 3.0, "text": "a" * 30, "speaker": "A"}]}
    res = run_dub(paths, proj, engine=ToneEngine(), mode="background", original_db=0.0, out_dir=tmp_path / "o", export_video=False)
    x = read_any(ff, res["outputs"]["mixed_wav"])

    def level(a, f):
        seg = a[int(6 * 16000):int(9 * 16000)]
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) / len(seg)
        fr = np.fft.rfftfreq(len(seg), 1 / 16000)
        return float(sp[(fr > f - 20) & (fr < f + 20)].max())
    assert level(x, 1000) > 0.05 and level(x, 440) < 0.002                  # background kept, original dialogue/track gone
    assert "background_wav" in res["outputs"] and len(calls) == 1 and calls[0].endswith("model.onnx")
    run_dub(paths, proj, engine=ToneEngine(), mode="background", out_dir=tmp_path / "o2", export_video=False)
    assert len(calls) == 1                                                   # second dub reused the cached separation


def test_background_mode_without_a_model_explains_what_to_do(media, paths, tmp_path):
    proj = {"source_path": str(media["multi"]), "options": {}, "cues": [{"start": 1, "end": 3, "text": "hi", "speaker": ""}]}
    with pytest.raises(OVTError, match="separation model"):
        run_dub(paths, proj, engine=ToneEngine(), mode="background", out_dir=tmp_path / "o", export_video=False)


@pytest.mark.skipif(not (os.environ.get("OVT_TEST_MDX_MODEL") and os.environ.get("OVT_TEST_SPEECH_WAV")),
                    reason="opt-in: set OVT_TEST_MDX_MODEL and OVT_TEST_SPEECH_WAV")
def test_real_model_removes_speech_and_keeps_music(ff, tmp_path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", os.environ["OVT_TEST_SPEECH_WAV"], "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True)
    speech = np.frombuffer(r.stdout, dtype="<f4")[: 18 * SR].copy()
    t = np.arange(18 * SR) / SR
    music = np.zeros((2, len(t)), np.float32)
    for i, ch in enumerate([(220, 277.2, 329.6), (246.9, 311.1, 370), (196, 246.9, 293.7), (220, 261.6, 329.6)] * 5):
        a, b = int(i * SR), min(len(t), int(i * SR) + int(1.4 * SR))
        if a >= len(t):
            break
        tt = np.arange(b - a) / SR
        for f in ch:
            for h, amp in ((1, 1), (2, .5), (3, .25)):
                w = (0.07 * amp * np.exp(-tt * 2.2) * np.sin(2 * np.pi * f * h * tt)).astype(np.float32)
                music[0, a:b] += w; music[1, a:b] += w * 0.9
    music[:, 12 * SR:] = 0
    voice = np.zeros(len(t), np.float32); voice[6 * SR:] = speech[: len(t) - 6 * SR]
    voice *= 0.9 / max(np.abs(voice).max(), 1e-6)
    mix = music.copy(); mix[:, 6 * SR:] += voice[6 * SR:]
    write_stereo(tmp_path / "mix.wav", mix)
    mdx.separate_file(ff, os.environ["OVT_TEST_MDX_MODEL"], tmp_path / "mix.wav", tmp_path / "bg.wav")
    bg = read_stereo(tmp_path / "bg.wav")
    seg = lambda x, a, b: x[:, int(a * SR):int(b * SR)]
    assert sdr(seg(bg, .3, 5.7), seg(mix, .3, 5.7)) > 25                                          # music alone: reproduced faithfully
    assert 20 * np.log10(rms(seg(bg, 12.3, 17.5)) / rms(seg(mix, 12.3, 17.5))) < -15              # speech alone: >15 dB quieter


def test_onnx_sessions_retry_under_an_ascii_path_for_non_english_folders(tmp_path, monkeypatch):
    """Simulates an onnxruntime build that cannot open non-ASCII paths: the model must still load (via an ASCII copy)."""
    import onnxruntime as ort
    from ovt import pathutil
    arabic = tmp_path / "نماذج" / "model.onnx"
    arabic.parent.mkdir()
    arabic.write_bytes(b"onnx-bytes")
    opened = []

    class FakeSession:
        def __init__(self, path, so=None, providers=None):
            opened.append(path)
            if not str(path).isascii():
                raise RuntimeError("cannot open non-ASCII path")
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(pathutil, "_cache_roots", lambda: [tmp_path / "cache"])
    mdx.make_session(arabic, None, ["CPUExecutionProvider"])
    assert not opened[0].isascii() and opened[-1].isascii() and Path(opened[-1]).read_bytes() == b"onnx-bytes"
    # a model with external weights gets the WHOLE folder copied (the .onnx_data file must sit next to it)
    (arabic.parent / "model.onnx_data").write_bytes(b"weights")
    opened.clear()
    mdx.make_session(arabic, None, ["CPUExecutionProvider"])
    assert opened[-1].isascii() and (Path(opened[-1]).parent / "model.onnx_data").read_bytes() == b"weights"
    # a plain ASCII path that fails is a real error: not hidden by the retry
    ascii_model = tmp_path / "m.onnx"; ascii_model.write_bytes(b"x")
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("really broken")))
    with pytest.raises(RuntimeError, match="really broken"):
        mdx.make_session(ascii_model)
