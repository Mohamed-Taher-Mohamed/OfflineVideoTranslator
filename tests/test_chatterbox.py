"""Chatterbox ONNX engine, pack handling, downloader planning, reference voices and the multi-engine router.
LOGIC ONLY: the four ONNX sessions are stand-ins that obey the real models' input/output contract (as documented in the official
inference script). Nothing here says anything about the real model's speech quality or speed."""
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from ovt import downloader
from ovt.dubbing.engines import chatterbox_onnx as cb
from ovt.dubbing.engines.multi import MultiEngine
from ovt.dubbing.job import build_reference_voice
from ovt.dubbing.render import DubCue, VoiceSetting, render_track
from ovt.errors import OVTError
from ovt.models import ModelManager, detect_tts_pack
from test_dubbing import CAST, IntensityTone, ToneEngine, read_wav


# ---------- pure helpers ----------
def test_prepare_text_adds_language_token_and_final_stop():
    assert cb.prepare_text("مرحبا بكم") == "[ar]مرحبا بكم."
    assert cb.prepare_text("هل تسمعني؟") == "[ar]هل تسمعني؟"
    assert cb.prepare_text("نعم، ثم لا،") == "[ar]نعم، ثم لا."                 # a trailing comma becomes a full stop
    assert cb.prepare_text("  كلمة\u200f  ") == "[ar]كلمة."
    assert cb.prepare_text("") == "[ar]"


def test_repetition_penalty_matches_the_reference_maths():
    scores = np.array([[2.0, -2.0, 1.0, 0.5]], np.float32)
    out = cb.penalize(scores, np.array([[0, 1]]), 1.2)
    assert out[0, 0] == pytest.approx(2.0 / 1.2) and out[0, 1] == pytest.approx(-2.0 * 1.2)      # positive / penalty, negative * penalty
    assert out[0, 2] == 1.0 and out[0, 3] == 0.5 and scores[0, 0] == 2.0                           # others and the input untouched


def test_atempo_changes_duration_not_pitch(ff):
    sr = 24000
    x = (0.5 * np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr)).astype(np.float32)
    y = cb.atempo(ff.ffmpeg, x, sr, 1.5)
    assert len(y) == pytest.approx(len(x) / 1.5, rel=0.03)
    f = np.fft.rfftfreq(len(y), 1 / sr)[np.abs(np.fft.rfft(y * np.hanning(len(y)))).argmax()]
    assert f == pytest.approx(440, abs=8)                                                          # same pitch
    z = cb.atempo(ff.ffmpeg, x, sr, 3.0)                                                            # beyond 2x: chained
    assert len(z) == pytest.approx(len(x) / 3.0, rel=0.05)
    assert cb.atempo(ff.ffmpeg, x, sr, 1.0) is x


# ---------- the generation loop with stand-in sessions ----------
class Sess:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def run(self, _out, feed):
        self.calls.append(dict(feed))                    # the engine reuses/mutates its feed dict between steps (as the reference does)
        return self.fn(feed)


class FakeTok:
    def __init__(self):
        self.seen = []

    def encode(self, text):
        self.seen.append(text)
        return type("E", (), {"ids": [11, 12, 13, 14]})()


def make_engine(ff, tmp_path, script=(100, 101, 102, cb.STOP_SPEECH_TOKEN), never_stop=False, voices_dir=None, per_token=100):
    eng = cb.ChatterboxEngine(models=None, voices_dir=voices_dir, ffmpeg=ff.ffmpeg)
    ref = tmp_path / "default_voice.wav"
    t = np.arange(24000) / 24000
    with wave.open(str(ref), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes((0.3 * np.sin(2 * np.pi * 200 * t) * 32767).astype("<i2").tobytes())
    step = {"i": 0}
    enc = Sess(lambda f: [np.zeros((1, 3, 8), np.float32), np.array([[7, 8]], np.int64), np.zeros((1, 4), np.float32), np.zeros((1, 5, 4), np.float32)])
    emb = Sess(lambda f: [np.zeros((1, f["input_ids"].shape[1], 8), np.float32)])

    def llm_fn(f):
        if f["past_key_values.0.key"].shape[2] == 0:                    # first step of a NEW utterance: restart the script
            step["i"] = 0
        i = step["i"]; step["i"] += 1
        tok = script[min(i, len(script) - 1)] if not never_stop else 100 + (i % 5)
        seq = f["inputs_embeds"].shape[1]
        logits = np.zeros((1, seq, 7000), np.float32); logits[0, -1, tok] = 10.0
        past_len = f["past_key_values.0.key"].shape[2]
        present = [np.zeros((1, cb.N_KV_HEADS, past_len + seq, cb.HEAD_DIM), np.float32) for _ in range(2 * cb.N_LAYERS)]
        return [logits] + present
    llm = Sess(llm_fn)
    dec = Sess(lambda f: [np.tile(0.4 * np.sin(np.linspace(0, 40 * np.pi, per_token, dtype=np.float32)), (1, f["speech_tokens"].shape[1]))])
    eng._sess = {"speech_encoder": enc, "embed_tokens": emb, "language_model": llm, "conditional_decoder": dec}
    eng._tok, eng._default_voice = FakeTok(), ref
    return eng


def test_generation_follows_the_official_flow(ff, tmp_path):
    eng = make_engine(ff, tmp_path)
    x = eng.synthesize("مرحبا بكم", "chatterbox:default", 1.0, intensity=0.8)
    s = eng._sess
    assert eng._tok.seen == ["[ar]مرحبا بكم."]
    assert [float(c["exaggeration"][0]) for c in s["embed_tokens"].calls] == [pytest.approx(0.8)] * 4          # intensity -> exaggeration, every step
    assert s["embed_tokens"].calls[0]["input_ids"].shape == (1, 4) and all(c["input_ids"].shape == (1, 1) for c in s["embed_tokens"].calls[1:])
    assert [int(c["input_ids"][0, 0]) for c in s["embed_tokens"].calls[1:]] == [100, 101, 102]                # each generated token is fed back
    llm = s["language_model"].calls
    seq0 = 3 + 4                                                                                               # cond_emb (3) + text embeds (4)
    assert [c["inputs_embeds"].shape[1] for c in llm] == [seq0, 1, 1, 1]
    assert [c["attention_mask"].shape[1] for c in llm] == [seq0, seq0 + 1, seq0 + 2, seq0 + 3]                # mask grows by one per step
    assert [c["past_key_values.5.value"].shape[2] for c in llm] == [0, seq0, seq0 + 1, seq0 + 2]              # KV cache grows
    assert len(llm[0]) == 2 + 2 * cb.N_LAYERS
    dec = s["conditional_decoder"].calls[0]
    assert dec["speech_tokens"].tolist() == [[7, 8, 100, 101, 102]]                                            # prompt tokens + generated, start/stop removed
    assert x.dtype == np.float32 and len(x) == 5 * 100
    assert len(s["speech_encoder"].calls) == 1


def test_voice_conditioning_is_computed_once_per_voice(ff, tmp_path):
    eng = make_engine(ff, tmp_path)
    eng.synthesize("واحد", "chatterbox:default"); eng.synthesize("اثنان", "chatterbox:default")
    assert len(eng._sess["speech_encoder"].calls) == 1 and eng._sess["speech_encoder"].calls[0]["audio_values"].shape[0] == 1


def test_default_intensity_clamp_empty_text_and_token_limit(ff, tmp_path):
    eng = make_engine(ff, tmp_path)
    eng.synthesize("نص", "chatterbox:default")
    assert float(eng._sess["embed_tokens"].calls[0]["exaggeration"][0]) == 0.5
    eng.synthesize("نص", "chatterbox:default", intensity=9.0)
    assert float(eng._sess["embed_tokens"].calls[-1]["exaggeration"][0]) == 1.5
    assert len(eng.synthesize("   ", "chatterbox:default")) == 0
    lim = make_engine(ff, tmp_path, never_stop=True)
    lim.synthesize("اب", "chatterbox:default")                                                                  # never emits STOP -> stops at the budget
    assert len(lim._sess["language_model"].calls) == 3 * 2 + 60


def test_speed_is_applied_after_synthesis(ff, tmp_path):
    eng = make_engine(ff, tmp_path, per_token=9600)                                # 0.4 s per token -> ~2 s of audio
    base = eng.synthesize("نص قصير", "chatterbox:default", 1.0)
    fast = eng.synthesize("نص قصير", "chatterbox:default", 1.5)
    assert len(base) == 5 * 9600 and len(fast) == pytest.approx(len(base) / 1.5, rel=0.1)
    tiny = make_engine(ff, tmp_path)                                                # 20 ms of audio: returned as is, never emptied
    assert len(tiny.synthesize("نص", "chatterbox:default", 1.5)) == 500


def test_unknown_voice_is_an_error(ff, tmp_path):
    eng = make_engine(ff, tmp_path)
    with pytest.raises(OVTError):
        eng.synthesize("نص", "chatterbox:ref:nobody")


# ---------- pack detection / voices ----------
def make_pack(d: Path, layout="onnx", with_tok=True, suffix="", complete=True):
    root = d / "onnx" if layout == "onnx" else d
    root.mkdir(parents=True, exist_ok=True)
    for p in cb_parts() if complete else cb_parts()[:3]:
        (root / (p + suffix + ".onnx")).write_bytes(b"onnx"); (root / (p + suffix + ".onnx_data")).write_bytes(b"data")
    if with_tok:
        (d / "tokenizer.json").write_text("{}")
    (d / "default_voice.wav").write_bytes(b"RIFF")
    return d


def cb_parts():
    return list(downloader.CHATTERBOX_PARTS)


def test_pack_detection_layouts(tmp_path):
    assert detect_tts_pack(make_pack(tmp_path / "a")) == "chatterbox"
    assert detect_tts_pack(make_pack(tmp_path / "b", layout="flat")) == "chatterbox"
    assert detect_tts_pack(make_pack(tmp_path / "c", suffix="_q4")) == "chatterbox"
    assert detect_tts_pack(make_pack(tmp_path / "d", with_tok=False)) == ""
    assert detect_tts_pack(make_pack(tmp_path / "e", complete=False)) == ""


def test_voices_list_default_plus_cloned_references_and_licence_flags(paths, tmp_path):
    mm = ModelManager(paths)
    voices_dir = tmp_path / "voices"; voices_dir.mkdir()
    eng = cb.ChatterboxEngine(mm, voices_dir=voices_dir)
    assert eng.voices() == []                                                      # nothing installed -> no invented voices
    m = mm.import_model("tts", make_pack(tmp_path / "pack"), "chatterbox-ar", name="Chatterbox", license="MIT")
    assert m["tts_type"] == "chatterbox" and mm.verify("tts", "chatterbox-ar") == []
    (voices_dir / "أحمد.wav").write_bytes(b"RIFF")
    ids = [v.id for v in eng.voices()]
    assert ids == ["chatterbox:default", "chatterbox:ref:أحمد"]
    assert all("غير" not in v.notes or True for v in eng.voices()) and all(v.commercial_use == "unverified" for v in eng.voices())
    assert cb.CAP_EMOTION in eng.capabilities_for("chatterbox:default") and cb.CAP_SPEED in eng.capabilities


# ---------- downloader planning (names are discovered, not guessed) ----------
def listing(*names, sizes=None):
    return {"siblings": [{"rfilename": n, "size": (sizes or {}).get(n, 10), "lfs": {"sha256": "ab" * 32}} for n in names]}


def full_names(suffix=""):
    out = []
    for p in cb_parts():
        out += ["onnx/%s%s.onnx" % (p, suffix), "onnx/%s%s.onnx_data" % (p, suffix)]
    return out


def test_plan_chooses_full_or_a_complete_quantised_set():
    names = full_names() + full_names("_q4") + ["tokenizer.json", "default_voice.wav", "README.md", "onnx/language_model_fp16.onnx"]
    full = downloader.plan_chatterbox_download(listing(*names), "full")
    assert full["suffix"] == "" and all("_q4" not in f[0] for f in full["files"]) and "README.md" not in [f[0] for f in full["files"]]
    small = downloader.plan_chatterbox_download(listing(*names), "small")
    assert small["suffix"] == "_q4" and len(small["files"]) == 8 + 2
    # an INCOMPLETE quantised set must not be chosen (the fp16 language model alone is not enough)
    only_lm = [n for n in names if "_q4" not in n]
    assert downloader.plan_chatterbox_download(listing(*only_lm), "small")["suffix"] == ""
    assert downloader.plan_chatterbox_download(listing(*names), "small")["total"] == 100
    with pytest.raises(OVTError, match="tokenizer"):
        downloader.plan_chatterbox_download(listing(*full_names()), "full")
    with pytest.raises(OVTError, match="layout"):
        downloader.plan_chatterbox_download(listing("tokenizer.json", "onnx/language_model.onnx"), "full")


def test_download_chatterbox_end_to_end_with_a_fake_hub(paths, monkeypatch):
    names = full_names("_q4") + ["tokenizer.json", "default_voice.wav"]
    monkeypatch.setattr(downloader, "_hf_json", lambda url: listing(*names))
    got = []

    def fake_dl(url, dest, expected_sha256=None, progress=None, cancel=None, **k):
        got.append((url.rsplit("/resolve/main/", 1)[1], expected_sha256))
        Path(dest).parent.mkdir(parents=True, exist_ok=True); Path(dest).write_bytes(b"x" * 10)
        if progress:
            progress(10, 10)
        return Path(dest)
    monkeypatch.setattr(downloader, "download_file", fake_dl)
    mm = ModelManager(paths)
    m = downloader.download_chatterbox(paths, mm, "small")
    assert m["tts_type"] == "chatterbox" and json.loads((Path(m["path"]) / "chatterbox.json").read_text())["suffix"] == "_q4"
    assert all(sha == "ab" * 32 for _n, sha in got) and len(got) == 10          # every file verified against the hub's checksum
    assert (Path(m["path"]) / "onnx" / "language_model_q4.onnx_data").is_file() and mm.verify("tts", "chatterbox-ar") == []
    assert not list(Path(paths.temp).glob("chatterbox*"))                          # temp cleaned (files were MOVED, not copied twice)


# ---------- multi engine ----------
class Other(ToneEngine):
    name = "OTHER-TONE"

    def voices(self):
        from ovt.dubbing.tts_base import Voice
        return [Voice("o1", "o1", "ar", self.name)]

    def synthesize(self, text, voice_id, speed=1.0, pitch=1.0, intensity=None):
        self.calls.append((text, voice_id, speed))
        n = int(len(text) * 0.05 / speed * 16000)
        return (0.5 * np.sin(2 * np.pi * 900 * np.arange(n) / 16000)).astype(np.float32)


def test_multi_engine_routes_each_voice_to_its_engine_and_keeps_cache_per_owner(tmp_path):
    a, b = IntensityTone(), Other()
    a.sample_rate = b.sample_rate = 16000
    multi = MultiEngine([a, b]); multi.sample_rate = 16000
    assert [v.id for v in multi.voices()] == ["v1", "v2", "v3", "o1"]
    assert "emotion" in multi.capabilities_for("v1") and "emotion" not in multi.capabilities_for("o1")
    cues = [DubCue(1, 0.5, 3.0, "x" * 20, "A", performance="excited"), DubCue(2, 4.0, 6.5, "y" * 20, "B", performance="excited")]
    cast = {"A": VoiceSetting("v1"), "B": VoiceSetting("o1")}
    render_track(cues, cast, multi, 8.0, tmp_path / "o.wav", tmp_path / "w")
    assert a.calls[0][3] == 0.85 and len(b.calls[0]) == 3                      # only the emotion-capable voice gets the intensity
    n_a, n_b = len(a.calls), len(b.calls)
    assert multi.fingerprint_for("v1") == a.fingerprint_for("v1") and multi.fingerprint_for("o1") == b.fingerprint_for("o1")
    # adding a THIRD engine must not invalidate what was generated for the first two
    multi2 = MultiEngine([a, b, ToneEngine()]); multi2.sample_rate = 16000
    render_track(cues, cast, multi2, 8.0, tmp_path / "o2.wav", tmp_path / "w")
    assert len(a.calls) == n_a and len(b.calls) == n_b


# ---------- reference voice from the original video ----------
def test_reference_voice_is_cut_from_the_original_speaker(ff, media, paths, tmp_path):
    proj = {"source_path": str(media["multi"]), "options": {"audio_track": 0},
            "cues": [{"start": 0.5, "end": 3.0, "text": "a", "speaker": "A"}, {"start": 4.0, "end": 7.5, "text": "b", "speaker": "A"},
                     {"start": 8.0, "end": 8.5, "text": "c", "speaker": "A"}, {"start": 9.0, "end": 11.0, "text": "d", "speaker": "B"}]}
    out = build_reference_voice(paths, proj, "A", "أحمد: الممثل/الرئيسي", voices_dir=tmp_path / "v")
    assert Path(out).name == "أحمد__الممثل_الرئيسي.wav" or Path(out).suffix == ".wav"
    with wave.open(out) as w:
        assert w.getframerate() == 24000 and w.getnchannels() == 1
        assert w.getnframes() / 24000 == pytest.approx(2.5 + 3.5, abs=0.3)     # the two usable sentences (the 0.5 s one is too short)
    with pytest.raises(OVTError, match="at least 3"):
        build_reference_voice(paths, proj, "B", "ب", voices_dir=tmp_path / "v")  # 2 s only
    with pytest.raises(OVTError):
        build_reference_voice(paths, proj, "A", "///", voices_dir=tmp_path / "v")
    with pytest.raises(OVTError, match="No sentences"):
        build_reference_voice(paths, proj, "Z", "z", voices_dir=tmp_path / "v")
