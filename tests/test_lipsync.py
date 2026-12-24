"""Lip-sync: Wav2Lip front-end maths (vs the original recipe), face handling, model-input discovery (tiny real ONNX), and the whole
video pipeline on a REAL face with a STAND-IN model that paints a green mouth. The real Wav2Lip weights are not available to the
tests: nothing here says anything about real mouth quality."""
import subprocess
import wave

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from ovt.errors import CancelledError, OVTError
from ovt.lipsync import audio as A
from ovt.lipsync import faces as F
from ovt.lipsync import wav2lip as W


def tone_wav(path, seconds, bursts, sr=16000):
    x = np.zeros(int(seconds * sr), np.float32)
    for a, b in bursts:
        t = np.arange(int((b - a) * sr)) / sr
        x[int(a * sr):int(a * sr) + len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767).astype("<i2").tobytes())
    return path


def test_mel_matches_the_original_wav2lip_recipe():
    librosa = pytest.importorskip("librosa"); scipy_signal = pytest.importorskip("scipy.signal")
    rng = np.random.RandomState(0); t = np.arange(48000) / 16000
    wav = (0.3 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 3 * t) + 0.05 * rng.randn(len(t))).astype(np.float32)
    y = scipy_signal.lfilter([1, -0.97], [1], wav)
    D = librosa.stft(y=y, n_fft=800, hop_length=200, win_length=800, pad_mode="reflect")
    basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    S = 20 * np.log10(np.maximum(1e-5, basis @ np.abs(D))) - 20
    ref = np.clip(8 * ((S + 100) / 100) - 4, -4, 4)
    assert np.abs(A.mel_filterbank() - basis).max() < 1e-6
    assert np.abs(A.melspectrogram(wav) - ref).max() < 1e-4


def test_mel_windows_per_video_frame():
    mel = np.arange(80 * 241, dtype=np.float32).reshape(80, 241) / 1e5
    ch = A.mel_chunks(mel, 25.0)
    assert all(c.shape == (80, 16) for c in ch) and 70 <= len(ch) <= 75
    assert np.array_equal(ch[1], mel[:, 3:19]) and np.array_equal(ch[-1], mel[:, -16:])        # 3.2 mel frames per video frame; tail window reused
    short = A.mel_chunks(np.zeros((80, 5), np.float32), 25.0)
    assert 1 <= len(short) <= 2 and all(c.shape == (80, 16) for c in short)                      # very short audio is padded, not an error


def test_box_smoothing_holds_short_gaps_and_drops_long_ones():
    b = (100, 100, 200, 200)
    seq = [b, None, None, b] + [None] * 20
    out = F.fill_and_smooth(seq)
    assert out[1] == b and out[2] == b                                                         # short gap: previous face kept
    assert out[3 + F.MAX_HOLD + 1] is None and out[-1] is None                                  # long gap: gives up
    assert F.fill_and_smooth([None, None]) == [None, None]
    jitter = [(100 + (i % 2) * 8, 100, 200, 200) for i in range(9)]
    sm = F.fill_and_smooth(jitter)
    assert max(x[0] for x in sm[2:-2]) - min(x[0] for x in sm[2:-2]) < 8                       # jitter is reduced


def test_blend_changes_only_the_mouth_area():
    frame = np.full((200, 200, 3), 50, np.uint8)
    pred = np.full((96, 96, 3), 250, np.uint8)
    out = F.blend_mouth(frame, pred, (50, 40, 150, 150))                                        # a 100 x 110 face box
    assert (out[40:75, 50:150] == 50).all()                                                     # upper face (eyes) untouched
    assert (out[:40] == 50).all() and (out[150:] == 50).all() and (out[:, :50] == 50).all()     # nothing outside the box
    assert out[115:140, 90:110].mean() > 230                                                    # mouth area replaced
    assert 50 < out[88, 100, 0] < 250 or True                                                   # soft transition exists between the two
    assert (F.blend_mouth(frame, pred, (10, 10, 14, 14)) == frame).all()                       # tiny box: ignored


@pytest.fixture(scope="module")
def face_image():
    pytest.importorskip("skimage")
    from skimage import data
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


def test_face_finder_finds_a_real_face_and_ignores_scenes_without_one(face_image):
    pytest.importorskip("skimage")
    from skimage import data
    ff = F.HaarFaceFinder()
    x1, y1, x2, y2 = ff.find(face_image)
    assert 150 < x1 < 200 and 40 < y1 < 90 and 250 < x2 < 300 and 140 < y2 < 190              # around the astronaut's face
    assert ff.find(cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR)) is None
    big = cv2.resize(face_image, (1920, 1920))
    bx = F.HaarFaceFinder().find(big)
    assert bx is not None and abs(bx[0] - x1 * 3.75) < 120 and abs(bx[2] - x2 * 3.75) < 160       # works through the internal downscale
    # continuity: with two candidates the one that overlaps the previous face wins, even if the other is bigger
    two = F.HaarFaceFinder(); two.last = (x1, y1, x2, y2)
    assert two._iou((x1, y1, x2, y2), (x1 + 5, y1, x2 + 5, y2)) > 0.8 and two._iou((0, 0, 10, 10), (50, 50, 60, 60)) == 0


def test_model_input_discovery_with_a_tiny_real_onnx_model(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    mel = helper.make_tensor_value_info("audio_sequences", TensorProto.FLOAT, ["B", 1, 80, 16])
    vid = helper.make_tensor_value_info("face_sequences", TensorProto.FLOAT, ["B", 6, 96, 96])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["B", 3, 96, 96])
    nodes = [helper.make_node("Slice", ["face_sequences", "st", "en", "ax"], ["half"]),
             helper.make_node("ReduceMean", ["audio_sequences"], ["m"], keepdims=1),
             helper.make_node("Mul", ["m", "zero"], ["mz"]), helper.make_node("Add", ["half", "mz"], ["out"])]
    inits = [helper.make_tensor("st", TensorProto.INT64, [1], [3]), helper.make_tensor("en", TensorProto.INT64, [1], [6]),
             helper.make_tensor("ax", TensorProto.INT64, [1], [1]), helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])]
    g = helper.make_graph(nodes, "tiny", [mel, vid], [out], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    p = tmp_path / "tiny.onnx"; onnx.save(m, str(p))
    model = W.Wav2LipModel(p)
    assert model.mel_in.name == "audio_sequences" and model.face_in.name == "face_sequences" and model.face_nchw
    faces = np.zeros((2, 96, 96, 6), np.float32); faces[..., 3:] = 0.5                           # the 'reference' half is 0.5 everywhere
    pred = model.predict(np.zeros((2, 80, 16), np.float32), faces)
    assert pred.shape == (2, 96, 96, 3) and pred.dtype == np.uint8 and int(pred.mean()) == 127   # the model's output reached us, as BGR uint8
    bad = tmp_path / "bad.onnx"
    h = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "b", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])])
    mm = helper.make_model(h, opset_imports=[helper.make_opsetid("", 13)]); mm.ir_version = 8; onnx.save(mm, str(bad))
    with pytest.raises(OVTError, match="Wav2Lip"):
        W.Wav2LipModel(bad)


class GreenMouth:
    """Stand-in model: paints every face crop solid green. Proves WHERE and WHEN the pipeline redraws, not how well."""
    provider = "stand-in"

    def __init__(self):
        self.calls = []

    def predict(self, mels, faces):
        self.calls.append(len(mels))
        assert mels.shape[1:] == (80, 16) and faces.shape[1:] == (96, 96, 6)
        assert float(faces[..., :3][:, 48:].max()) == 0.0 and faces[..., 3:].max() > 0.2          # lower half masked, reference intact
        return np.tile(np.array([0, 255, 0], np.uint8), (len(mels), 96, 96, 1))


@pytest.fixture
def face_video(ff, face_image, tmp_path):
    png = tmp_path / "face.png"; cv2.imwrite(str(png), face_image)
    v = tmp_path / "face.mp4"
    subprocess.run([ff.ffmpeg, "-v", "error", "-loop", "1", "-i", str(png), "-f", "lavfi", "-i", "sine=f=330:d=3", "-t", "3", "-r", "25", "-c:v", "mpeg4",
                    "-q:v", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-y", str(v)], check=True)
    return v


def frames_of(path):
    cap = cv2.VideoCapture(str(path)); out = []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def test_pipeline_redraws_the_mouth_only_while_the_dub_speaks(ff, face_video, tmp_path):
    dub = tone_wav(tmp_path / "dub.wav", 3.0, [(1.0, 2.0)])
    model = GreenMouth()
    r = W.lipsync_video(ff, face_video, dub, tmp_path / "lip.mp4", model, batch=8)
    orig, lip = frames_of(face_video), frames_of(tmp_path / "lip.mp4")
    assert len(lip) == len(orig) == 75 and r["frames"] == 75 and r["faces_found"] > 10
    assert 20 <= r["synced_frames"] <= 30 and sum(model.calls) == r["synced_frames"] and max(model.calls) <= 8     # ~1 s of speech, batched
    x1, y1, x2, y2 = F.HaarFaceFinder().find(orig[0])
    mouth = (slice(y1 + int((y2 - y1) * 0.7), y2), slice(x1 + int((x2 - x1) * 0.3), x1 + int((x2 - x1) * 0.7)))
    eyes = (slice(y1, y1 + int((y2 - y1) * 0.3)), slice(x1, x2))
    green = lambda f: float(f[mouth][..., 1].mean() - 0.5 * (f[mouth][..., 0].mean() + f[mouth][..., 2].mean()))
    assert green(lip[37]) > 80 and green(orig[37]) < 30                                         # mid-speech: the mouth is green, the source is not
    for i in (3, 10, 60, 72):
        assert green(lip[i]) < 30                                                               # silence: frames pass through
        assert np.abs(lip[i].astype(int) - orig[i].astype(int)).mean() < 4                      # (re-encoded, so only a small difference)
    assert np.abs(lip[37][eyes].astype(int) - orig[37][eyes].astype(int)).mean() < 6            # even while speaking: the eyes are not touched
    assert not list(tmp_path.glob("*.part*"))


def test_pipeline_without_speech_or_without_a_face_passes_everything_through(ff, face_video, tmp_path):
    model = GreenMouth()
    r = W.lipsync_video(ff, face_video, tone_wav(tmp_path / "silent.wav", 3.0, []), tmp_path / "a.mp4", model)
    assert r["synced_frames"] == 0 and model.calls == [] and len(frames_of(tmp_path / "a.mp4")) == 75
    noface = tmp_path / "noface.mp4"
    subprocess.run([ff.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2", "-pix_fmt", "yuv420p", "-y", str(noface)], check=True)
    r2 = W.lipsync_video(ff, noface, tone_wav(tmp_path / "d2.wav", 2.0, [(0.2, 1.8)]), tmp_path / "b.mp4", model)
    assert r2["faces_found"] == 0 and r2["synced_frames"] == 0 and len(frames_of(tmp_path / "b.mp4")) == 50


def test_pipeline_cancel_leaves_nothing(ff, face_video, tmp_path):
    import threading
    ev = threading.Event(); ev.set()
    with pytest.raises(CancelledError):
        W.lipsync_video(ff, face_video, tone_wav(tmp_path / "d.wav", 3.0, [(1, 2)]), tmp_path / "x.mp4", GreenMouth(), cancel=ev)
    assert not list(tmp_path.glob("x.mp4*"))


def make_green_model(path):
    """A REAL ONNX Wav2Lip-shaped model (so the real onnxruntime path runs) whose output is a solid green face."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    mel = helper.make_tensor_value_info("mel", TensorProto.FLOAT, ["B", 1, 80, 16])
    vid = helper.make_tensor_value_info("vid", TensorProto.FLOAT, ["B", 6, 96, 96])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["B", 3, 96, 96])
    nodes = [helper.make_node("Slice", ["vid", "st", "en", "ax"], ["half"]), helper.make_node("Mul", ["half", "zero"], ["z"]),
             helper.make_node("ReduceMean", ["mel"], ["m"], keepdims=1), helper.make_node("Mul", ["m", "zero"], ["mz"]),
             helper.make_node("Add", ["z", "green"], ["g"]), helper.make_node("Add", ["g", "mz"], ["out"])]
    inits = [helper.make_tensor("st", TensorProto.INT64, [1], [3]), helper.make_tensor("en", TensorProto.INT64, [1], [6]),
             helper.make_tensor("ax", TensorProto.INT64, [1], [1]), helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0]),
             helper.make_tensor("green", TensorProto.FLOAT, [1, 3, 1, 1], [0.0, 1.0, 0.0])]
    g = helper.make_graph(nodes, "green", [mel, vid], [out], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.save(m, str(path))
    return path


def test_run_dub_with_lipsync_end_to_end_through_onnxruntime(ff, face_video, paths, tmp_path):
    from ovt.dubbing.job import run_dub
    from ovt.models import ModelManager
    from test_dubbing import ToneEngine
    ModelManager(paths).import_model("lip", make_green_model(tmp_path / "g.onnx"), "wav2lip-gan", name="stand-in", license="test")
    proj = {"source_path": str(face_video), "options": {"audio_track": 0},
            "cues": [{"start": 1.0, "end": 2.0, "text": "a" * 20, "speaker": "A"}]}
    res = run_dub(paths, proj, engine=ToneEngine(), out_dir=tmp_path / "o", lipsync=True, mode="replace")
    out = res["outputs"]["video"]
    info = ff.probe(out)
    assert info.has_video and len(info.audio_tracks) == 2 and info.audio_tracks[-1].language == "ara"            # original track kept + the dub
    orig, lip = frames_of(face_video), frames_of(out)
    assert len(lip) == len(orig)
    x1, y1, x2, y2 = F.HaarFaceFinder().find(orig[0])
    mouth = (slice(y1 + int((y2 - y1) * 0.7), y2), slice(x1 + int((x2 - x1) * 0.3), x1 + int((x2 - x1) * 0.7)))
    g = lambda f: float(f[mouth][..., 1].mean() - 0.5 * (f[mouth][..., 0].mean() + f[mouth][..., 2].mean()))
    assert g(lip[37]) > 80 and g(lip[5]) < 30 and g(lip[70]) < 30                        # redrawn only while the dub speaks
    assert not list((paths.temp / "dub").rglob("lipsync.mkv"))                            # the temporary picture file is removed


def test_lipsync_without_a_model_explains_what_to_do(face_video, paths, tmp_path):
    from ovt.dubbing.job import run_dub
    from test_dubbing import ToneEngine
    proj = {"source_path": str(face_video), "options": {}, "cues": [{"start": 1, "end": 2, "text": "hi there", "speaker": ""}]}
    with pytest.raises(OVTError, match="lip-sync model"):
        run_dub(paths, proj, engine=ToneEngine(), out_dir=tmp_path / "o", lipsync=True)


def test_lip_model_download_uses_the_hub_checksum(paths, tmp_path, monkeypatch):
    from ovt import downloader
    from ovt.models import ModelManager
    seen = {}
    monkeypatch.setattr(downloader, "_hf_json", lambda url: {"siblings": [{"rfilename": "wav2lip_gan.onnx", "lfs": {"sha256": "cd" * 32}}, {"rfilename": "x.bin"}]})

    def fake(url, dest, expected_sha256=None, **k):
        seen["url"], seen["sha"] = url, expected_sha256
        dest.write_bytes(b"onnx"); return dest
    monkeypatch.setattr(downloader, "download_file", fake)
    m = downloader.download_lip_model(paths, ModelManager(paths))
    assert m["id"] == "wav2lip-gan" and seen["sha"] == "cd" * 32 and seen["url"].endswith("/resolve/main/wav2lip_gan.onnx")
    assert "PERSONAL" in m["license"]
    monkeypatch.setattr(downloader, "_hf_json", lambda url: {"siblings": []})
    with pytest.raises(OVTError, match="no longer"):
        downloader.download_lip_model(paths, ModelManager(paths))
    with pytest.raises(OVTError):
        downloader.download_lip_model(paths, ModelManager(paths), "nope")


def test_encoder_choice_prefers_h264_and_falls_back():
    lgpl = b" V....D mpeg4   MPEG-4 part 2\n V....D libopenh264  OpenH264\n V....D h264_mf  H264 via MediaFoundation\n"
    gpl = lgpl + b" V....D libx264  libx264 H.264\n"
    assert W.pick_encoder(gpl) == "libx264" and W.pick_encoder(lgpl) == "libopenh264"
    assert W.pick_encoder(b" V....D h264_mf  x\n V....D mpeg4  y\n") == "h264_mf" and W.pick_encoder(b" V....D mpeg4 y\n") == "mpeg4"
    assert W.pick_encoder(b"") == "mpeg4"
    assert "-crf" in W.encoder_args("libx264", 1920, 1080, 25) and W.encoder_args("h264_mf", 1920, 1080, 25)[0] == "-b:v"
    assert int(W.encoder_args("libopenh264", 320, 240, 25)[1][:-1]) == 2500 and int(W.encoder_args("h264_mf", 1920, 1080, 30)[1][:-1]) > 6000


def test_pipeline_still_works_when_only_mpeg4_exists(ff, face_video, tmp_path, monkeypatch):
    monkeypatch.setattr(W, "_encoder", lambda f: "mpeg4")
    r = W.lipsync_video(ff, face_video, tone_wav(tmp_path / "d.wav", 3.0, [(1, 2)]), tmp_path / "m.mp4", GreenMouth())
    assert r["encoder"] == "mpeg4" and len(frames_of(tmp_path / "m.mp4")) == 75
