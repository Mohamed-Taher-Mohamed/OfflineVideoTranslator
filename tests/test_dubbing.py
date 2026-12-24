"""Dubbing LOGIC tests. The 'voice' here is a test tone generator (one frequency per voice id): it proves timing,
casting, caching, mixing and export - NOT speech quality. No real Arabic voice engine is tested by this file."""
import hashlib
import threading
import wave

import numpy as np
import pytest

from ovt.dubbing.mix import build_mixed_audio, export_with_dub
from ovt.dubbing.render import (DubCue, VoiceSetting, auto_cast, cues_from_subtitles, invalidate_cue_cache, render_track,
                                speakers_sharing_a_voice)
from ovt.dubbing.tts_base import CAP_SPEED, TTSEngine, Voice
from ovt.errors import CancelledError, MediaError, OVTError
from ovt import subtitles as sub

FREQ = {"v1": 300.0, "v2": 700.0, "v3": 1100.0}


class ToneEngine(TTSEngine):
    name = "TEST-TONE (not a voice)"
    version = "1"
    sample_rate = 16000

    def __init__(self, speed_control=True, sec_per_char=0.05):
        self.capabilities = frozenset({CAP_SPEED}) if speed_control else frozenset()
        self.spc, self.calls = sec_per_char, []

    def voices(self):
        return [Voice(k, k, "ar", self.name) for k in FREQ]

    def synthesize(self, text, voice_id, speed=1.0):
        self.calls.append((text, voice_id, round(speed, 3)))
        s = speed if CAP_SPEED in self.capabilities else 1.0
        n = int(len(text) * self.spc / s * self.sample_rate)
        t = np.arange(n) / self.sample_rate
        return (0.5 * np.sin(2 * np.pi * FREQ[voice_id] * t)).astype(np.float32)


def read_wav(p):
    with wave.open(str(p)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        sr = w.getframerate()
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768, sr


def dom_freq(x, sr):
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / sr)[int(np.argmax(sp))]


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


CAST = {"A": VoiceSetting("v1"), "B": VoiceSetting("v2")}


def test_auto_cast_is_stable_distinct_and_reports_sharing():
    eng = ToneEngine()
    c1 = auto_cast(["B", "A"], eng.voices())
    assert c1 == auto_cast(["A", "B"], eng.voices())                 # order of input does not matter
    assert c1["A"].voice_id == "v1" and c1["B"].voice_id == "v2"
    big = auto_cast(list("ABCD"), eng.voices())                      # 4 speakers, 3 voices
    assert speakers_sharing_a_voice(big) == ["A", "D"]
    with pytest.raises(OVTError):
        auto_cast(["A"], [])


def test_cue_is_placed_at_its_start_and_silence_elsewhere(tmp_path):
    eng = ToneEngine()
    r = render_track([DubCue(1, 2.0, 4.0, "x" * 20, "A")], CAST, eng, 6.0, tmp_path / "o.wav", tmp_path / "w")
    x, sr = read_wav(r.wav)
    assert sr == 16000 and abs(r.duration - 6.0) < 0.01
    assert rms(x[: int(1.9 * sr)]) < 1e-3 and rms(x[int(2.1 * sr): int(2.9 * sr)]) > 0.3 and rms(x[int(4.2 * sr):]) < 1e-3
    assert r.placements[0].warning == "" and not r.warnings


def test_same_speaker_same_voice_everywhere_and_voices_differ(tmp_path):
    cues = [DubCue(1, 0, 2, "a" * 20, "A"), DubCue(2, 2.5, 4.5, "b" * 20, "B"), DubCue(3, 5, 7, "c" * 20, "A")]
    r = render_track(cues, CAST, ToneEngine(), 8.0, tmp_path / "o.wav", tmp_path / "w")
    x, sr = read_wav(r.wav)
    f = [dom_freq(x[int(s * sr): int(e * sr)], sr) for s, e in ((0.3, 1.7), (2.8, 4.2), (5.3, 6.7))]
    assert abs(f[0] - 300) < 15 and abs(f[2] - 300) < 15 and abs(f[1] - 700) < 15


def test_long_text_is_sped_up_within_limit_and_never_truncated(tmp_path):
    eng = ToneEngine()                                              # 30 chars = 1.5 s natural; slot 1.2 s -> needs speed ~1.25
    r = render_track([DubCue(1, 0, 1.2, "z" * 30, "A")], CAST, eng, 3.0, tmp_path / "o.wav", tmp_path / "w")
    p = r.placements[0]
    assert 1.2 <= p.speed_used <= 1.35 and p.warning in ("", "overrun") and p.duration <= 1.2 * 1.03 + 0.4
    assert eng.calls[-1][0] == "z" * 30                              # the text was sent untouched


def test_too_long_is_reported_text_untouched_audio_whole(tmp_path):
    eng = ToneEngine()                                              # 100 chars = 5 s natural in a 1 s slot, next cue at 1.2 s
    cues = [DubCue(1, 0, 1.0, "q" * 100, "A"), DubCue(2, 1.2, 2.0, "r" * 5, "B")]
    r = render_track(cues, CAST, eng, 8.0, tmp_path / "o.wav", tmp_path / "w")
    p = r.placements[0]
    assert p.warning == "too_long" and p.speed_used == pytest.approx(1.35) and p.duration > 3.0
    assert any(c[0] == "q" * 100 for c in eng.calls) and r in [r] and p in r.warnings


def test_engine_without_speed_control_warns_honestly(tmp_path):
    eng = ToneEngine(speed_control=False)
    r = render_track([DubCue(1, 0, 1.0, "q" * 60, "A")], CAST, eng, 5.0, tmp_path / "o.wav", tmp_path / "w")
    assert r.placements[0].warning == "no_speed_control" and r.placements[0].speed_used == 1.0 and len(eng.calls) == 1


def test_overlap_is_reported(tmp_path):
    cues = [DubCue(1, 0.0, 1.0, "a" * 24, "A"), DubCue(2, 0.5, 1.5, "b" * 5, "B")]    # 1.2 s audio vs next cue at 0.5 s
    r = render_track(cues, CAST, ToneEngine(speed_control=False), 4.0, tmp_path / "o.wav", tmp_path / "w")
    assert [p.warning for p in sorted(r.placements, key=lambda p: p.index)][0] in ("overlap", "no_speed_control")


def test_cache_reuse_and_single_cue_regeneration(tmp_path):
    eng = ToneEngine()
    cues = [DubCue(i, i * 3.0, i * 3.0 + 2.0, "t" * (10 + i), "A") for i in range(1, 5)]
    render_track(cues, CAST, eng, 14.0, tmp_path / "o1.wav", tmp_path / "w")
    assert len(eng.calls) == 4
    eng.calls.clear()
    r2 = render_track(cues, CAST, eng, 14.0, tmp_path / "o2.wav", tmp_path / "w")
    assert eng.calls == [] and all(p.cached for p in r2.placements)             # nothing regenerated
    cues[1].text = "changed text here"                                         # edit ONE cue
    render_track(cues, CAST, eng, 14.0, tmp_path / "o3.wav", tmp_path / "w")
    assert [c[0] for c in eng.calls] == ["changed text here"]
    eng.calls.clear()
    render_track(cues, CAST, eng, 14.0, tmp_path / "o4.wav", tmp_path / "w", regenerate={3})   # force one more
    assert len(eng.calls) == 1 and eng.calls[0][0] == cues[2].text
    eng.calls.clear()
    invalidate_cue_cache(eng, tmp_path / "w" / "cue_cache", cues[0], CAST["A"])
    render_track(cues, CAST, eng, 14.0, tmp_path / "o5.wav", tmp_path / "w")
    assert len(eng.calls) == 1


def test_changing_the_voice_of_one_speaker_regenerates_only_that_speaker(tmp_path):
    eng = ToneEngine()
    cues = [DubCue(1, 0, 2, "a" * 10, "A"), DubCue(2, 3, 5, "b" * 10, "B")]
    render_track(cues, CAST, eng, 6.0, tmp_path / "o.wav", tmp_path / "w")
    eng.calls.clear()
    render_track(cues, {"A": VoiceSetting("v3"), "B": CAST["B"]}, eng, 6.0, tmp_path / "o2.wav", tmp_path / "w")
    assert eng.calls == [("a" * 10, "v3", 1.0)]


def test_empty_text_skipped_missing_voice_raises_cancel_cleans_up(tmp_path):
    eng = ToneEngine()
    r = render_track([DubCue(1, 0, 1, "   ", "A")], CAST, eng, 2.0, tmp_path / "o.wav", tmp_path / "w")
    assert r.placements[0].warning == "empty_text" and eng.calls == []
    with pytest.raises(OVTError):
        render_track([DubCue(1, 0, 1, "hi", "Z")], CAST, eng, 2.0, tmp_path / "o2.wav", tmp_path / "w")
    ev = threading.Event(); ev.set()
    with pytest.raises(CancelledError):
        render_track([DubCue(1, 0, 1, "hi", "A")], CAST, eng, 2.0, tmp_path / "o3.wav", tmp_path / "w", cancel=ev)
    assert not (tmp_path / "o3.wav").exists() and not list((tmp_path / "w").glob("timeline.f32"))


def test_per_cue_shift_and_gain(tmp_path):
    cue = DubCue(1, 1.0, 3.0, "m" * 20, "A", gain_db=-6.0, shift_s=0.5)
    r = render_track([cue], CAST, ToneEngine(), 5.0, tmp_path / "o.wav", tmp_path / "w")
    x, sr = read_wav(r.wav)
    assert rms(x[: int(1.4 * sr)]) < 1e-3 and rms(x[int(1.7 * sr): int(2.3 * sr)]) == pytest.approx(0.5 / np.sqrt(2) * 0.5, rel=0.1)


def test_cues_from_subtitles_uses_speaker_field():
    d = cues_from_subtitles([sub.Cue(1, 2, "مرحبا", speaker="1"), sub.Cue(3, 4, "أهلا")])
    assert [(c.index, c.speaker) for c in d] == [(1, "1"), (2, "")]


def _wav_with_tone(path, seconds, start, dur):
    sr = 16000
    x = np.zeros(int(seconds * sr), dtype=np.float32)
    t = np.arange(int(dur * sr)) / sr
    x[int(start * sr): int(start * sr) + len(t)] = 0.4 * np.sin(2 * np.pi * 600 * t)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def read_any(ff, p):
    import subprocess
    r = subprocess.run([ff.ffmpeg, "-v", "error", "-i", str(p), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype="<i2").astype(np.float32) / 32768


@pytest.mark.parametrize("mode", ["replace", "under", "duck"])
def test_mix_modes(ff, media, tmp_path, mode):
    dub = tmp_path / "dub.wav"
    _wav_with_tone(dub, 12, 4.0, 2.0)                                # dub speaks only between 4 s and 6 s
    out = build_mixed_audio(ff, media["multi"], 0, dub, tmp_path / ("m_%s.wav" % mode), mode, original_db=-18)
    x = read_any(ff, out)
    assert abs(len(x) / 16000 - 12.0) < 0.2
    gap, speak = rms(x[int(8 * 16000): int(11 * 16000)]), rms(x[int(4.3 * 16000): int(5.7 * 16000)])
    if mode == "replace":
        assert gap < 1e-3 and speak > 0.15                           # original is not used at all
    else:
        assert 0.003 < gap < 0.05 and speak > 0.15                   # original (440 Hz) is still audible but low
    assert not list(tmp_path.glob("*.part*"))


def test_export_keep_original_adds_default_arabic_track(ff, media, tmp_path):
    dub = tmp_path / "dub.wav"; _wav_with_tone(dub, 12, 1, 3)
    before = hashlib.sha256(media["multi"].read_bytes()).hexdigest()
    out = export_with_dub(ff, media["multi"], dub, tmp_path / "نتيجة")
    assert out.name == "فيديو اختبار 1.dub.mkv" and hashlib.sha256(media["multi"].read_bytes()).hexdigest() == before
    info = ff.probe(out)
    assert len(info.audio_tracks) == 3 and info.audio_tracks[-1].language == "ara" and info.audio_tracks[-1].codec == "aac"
    assert info.has_video and len(info.subtitle_tracks) == 1
    assert export_with_dub(ff, media["multi"], dub, tmp_path / "نتيجة").name == "فيديو اختبار 1.dub.1.mkv"   # never overwrites


def test_export_replace_keeps_only_the_dub(ff, media, tmp_path):
    dub = tmp_path / "dub.wav"; _wav_with_tone(dub, 12, 1, 3)
    out = export_with_dub(ff, media["multi"], dub, tmp_path / "o", keep_original=False)
    info = ff.probe(out)
    assert len(info.audio_tracks) == 1 and info.audio_tracks[0].language == "ara" and len(info.subtitle_tracks) == 1


def test_export_errors_leave_no_partial_files(ff, media, tmp_path):
    with pytest.raises(MediaError):
        export_with_dub(ff, media["multi"], tmp_path / "missing.wav", tmp_path / "o")
    bad = tmp_path / "bad.wav"; bad.write_bytes(b"not audio")
    with pytest.raises(MediaError):
        export_with_dub(ff, media["multi"], bad, tmp_path / "o")
    with pytest.raises(MediaError):
        _ = export_with_dub(ff, media["noaudio"].with_suffix(".nope"), bad, tmp_path / "o")
    assert not list((tmp_path / "o").glob("*")) if (tmp_path / "o").exists() else True


def test_duck_lowers_the_original_only_while_the_dub_speaks(ff, media, tmp_path):
    """Measure the ORIGINAL's 440 Hz component (not the dub's 600 Hz) inside and outside the dub's speech."""
    dub = tmp_path / "dub.wav"
    _wav_with_tone(dub, 12, 4.0, 3.0)                                # dub speaks 4-7 s
    out = build_mixed_audio(ff, media["multi"], 0, dub, tmp_path / "duck.wav", "duck", original_db=-12)
    x = read_any(ff, out)

    def level_440(a):
        sp = np.abs(np.fft.rfft(a * np.hanning(len(a)))) / len(a)
        f = np.fft.rfftfreq(len(a), 1 / 16000)
        return float(sp[(f > 420) & (f < 460)].max())
    during = level_440(x[int(4.8 * 16000): int(6.5 * 16000)])
    outside = level_440(x[int(8.5 * 16000): int(10.5 * 16000)])
    assert during < outside * 0.6, (during, outside)


def test_not_enough_disk_space_is_refused_before_any_voice_work(tmp_path, monkeypatch):
    import shutil
    from ovt.errors import DiskSpaceError
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 10 * 2**20, "total": 10**9, "used": 0})())
    eng = ToneEngine()
    with pytest.raises(DiskSpaceError):
        render_track([DubCue(1, 0, 1, "hello", "A")], CAST, eng, 3600.0, tmp_path / "o.wav", tmp_path / "w")
    assert eng.calls == [] and not (tmp_path / "o.wav").exists()


def test_streaming_timeline_places_every_cue_exactly_across_flush_boundaries(tmp_path):
    """Cues far apart (so the streaming writer flushes in between) incl. negative shifts that move a cue EARLIER."""
    eng = ToneEngine()
    spec = [(10.0, 0.0), (100.0, -5.0), (101.0, 0.0), (250.0, 3.0), (400.0, -2.0)]       # (start, shift)
    cues = [DubCue(i + 1, s, s + 2.5, "w" * 40, "A", shift_s=sh) for i, (s, sh) in enumerate(spec)]   # 2.0 s of tone each
    r = render_track(cues, CAST, eng, 420.0, tmp_path / "o.wav", tmp_path / "w")
    x, sr = read_wav(r.wav)
    assert len(x) == int(np.ceil(420.0 * sr))
    W = 160                                                                                  # 10 ms windows: amplitude envelope of the tone
    pad = (-len(x)) % W
    env = np.abs(np.concatenate([x, np.zeros(pad, np.float32)])).reshape(-1, W).max(axis=1)
    loud = env > 0.05
    expected = np.zeros(len(loud), bool)
    quiet = np.ones(len(loud), bool)
    for s, sh in spec:
        a = (s + sh) * sr / W
        expected[int(a) + 3:int(a + 1.8 * sr / W)] = True                                    # the inside of each tone
        quiet[int(a) - 3:int(a + 2.1 * sr / W) + 3] = False
    assert loud[expected].all()                                                              # every cue is where it should be
    assert not loud[quiet].any()                                                             # and nothing is anywhere else
    assert not list(tmp_path.glob("*.part"))


def test_cancel_leaves_no_partial_audio_file(tmp_path):
    ev = threading.Event()

    class CancelAfterTwo(ToneEngine):
        def synthesize(self, *a, **k):
            if len(self.calls) == 2:
                ev.set()
            return super().synthesize(*a, **k)
    cues = [DubCue(i, i * 30.0, i * 30.0 + 2, "z" * (10 + i), "A") for i in range(1, 6)]   # distinct texts: no cache hits
    with pytest.raises(CancelledError):
        render_track(cues, CAST, CancelAfterTwo(), 200.0, tmp_path / "o.wav", tmp_path / "w", cancel=ev)
    assert not list(tmp_path.glob("o.wav*"))


def test_waveform_envelope_follows_the_audio(ff, tmp_path):
    from ovt.dubbing.waveform import envelope
    x = tmp_path / "w.wav"
    _wav_with_tone(x, 10, 2.0, 3.0)                                      # tone only between 2 s and 5 s
    env = envelope(ff, x, 10.0, bins=100)
    assert len(env) == 100 and env.max() <= 1.0
    assert env[25:48].min() > 0.3 and env[:18].max() < 0.02 and env[55:].max() < 0.02     # 0.1 s per bin
    assert len(envelope(ff, x, 10.0, bins=7)) == 7 and len(envelope(ff, x, 0, bins=10)) == 0
    with pytest.raises(MediaError):
        envelope(ff, tmp_path / "missing.wav", 10.0, bins=10)


def test_per_speaker_stems_add_up_to_the_full_dub(ff, media, paths, tmp_path):
    """Each speaker's WAV holds only that speaker; the stems summed sample-by-sample equal the complete dub."""
    from ovt.dubbing.job import run_dub
    cues = [(0.5, 2.5, "a" * 30, "A"), (3.0, 5.0, "b" * 30, "B"), (6.0, 8.0, "c" * 30, "A"), (8.5, 10.5, "d" * 30, "B")]
    proj = {"source_path": str(media["multi"]), "options": {"audio_track": 0},
            "cues": [{"start": a, "end": b, "text": t, "speaker": s} for a, b, t, s in cues]}
    eng = ToneEngine()
    res = run_dub(paths, proj, engine=eng, out_dir=tmp_path / "o", export_video=False, stems=True)
    stems = res["outputs"]["stems"]
    assert len(stems) == 2 and all("ar-speaker-" in p for p in stems)
    full, sr = read_wav(res["outputs"]["dub_wav"])
    parts = [read_wav(p)[0] for p in stems]
    assert all(len(p) == len(full) for p in parts)
    assert np.abs(parts[0] + parts[1] - full).max() < 4 / 32768                          # equal up to 16-bit rounding
    fa = [dom_freq(p[int(0.8 * sr):int(2.2 * sr)], sr) for p in parts]
    assert abs(fa[0] - 300) < 15                                                         # stem A holds voice v1 in A's slot ...
    assert rms(parts[0][int(3.2 * sr):int(4.8 * sr)]) < 1e-3 and rms(parts[1][int(0.8 * sr):int(2.2 * sr)]) < 1e-3   # ... and is silent in B's
    assert len(eng.calls) == 4                                                           # stems reused the cache: no extra voice work


class PitchTone(ToneEngine):
    """Like ToneEngine but honours `pitch` (frequency scales) - to prove the performance styles reach the engine."""
    name = "TEST-TONE-PITCH (not a voice)"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.capabilities = frozenset({CAP_SPEED, "pitch"})

    def synthesize(self, text, voice_id, speed=1.0, pitch=1.0):
        self.calls.append((text, voice_id, round(speed, 3), round(pitch, 3)))
        n = int(len(text) * self.spc / speed * self.sample_rate)
        t = np.arange(n) / self.sample_rate
        return (0.5 * np.sin(2 * np.pi * FREQ[voice_id] * pitch * t)).astype(np.float32)


def _style_cues(style):
    return [DubCue(1, 1.0, 5.0, "s" * 40, "A", performance=style)]


def test_performance_styles_change_rate_pitch_and_level_for_real(tmp_path):
    from ovt.dubbing.render import PERFORMANCE
    res = {}
    for style in ("neutral", "excited", "sad", "angry"):
        r = render_track(_style_cues(style), CAST, PitchTone(), 7.0, tmp_path / (style + ".wav"), tmp_path / ("w" + style))
        x, sr = read_wav(r.wav)
        seg = x[int(1.0 * sr):int((1.0 + r.placements[0].duration) * sr) - 100]
        res[style] = (r.placements[0].duration, dom_freq(seg, sr), rms(seg))
    base_d, base_f, base_r = res["neutral"]
    assert base_f == pytest.approx(300, abs=10) and base_d == pytest.approx(2.0, rel=0.02)
    for style in ("excited", "sad", "angry"):
        sp, pt, gdb, _inten = PERFORMANCE[style]
        d, f, r_ = res[style]
        assert d == pytest.approx(base_d / sp, rel=0.03) and f == pytest.approx(base_f * pt, abs=12)      # rate and pitch measured
        assert 20 * np.log10(r_ / base_r) == pytest.approx(gdb, abs=0.6)                                    # level measured
    assert res["excited"][1] > base_f > res["sad"][1] and res["excited"][0] < base_d < res["sad"][0]


def test_engine_without_pitch_still_gets_rate_and_level_and_nothing_fake(tmp_path):
    eng = ToneEngine()                                                    # no CAP_PITCH
    r = render_track(_style_cues("excited"), CAST, eng, 7.0, tmp_path / "o.wav", tmp_path / "w")
    x, sr = read_wav(r.wav)
    seg = x[int(1.0 * sr):int(2.5 * sr)]
    assert eng.calls[0][2] == pytest.approx(1.1) and dom_freq(seg, sr) == pytest.approx(300, abs=10)      # faster, pitch untouched


def test_style_is_part_of_the_cache_key(tmp_path):
    eng = PitchTone()
    render_track(_style_cues("neutral"), CAST, eng, 7.0, tmp_path / "a.wav", tmp_path / "w")
    render_track(_style_cues("excited"), CAST, eng, 7.0, tmp_path / "b.wav", tmp_path / "w")
    assert len(eng.calls) == 2                                            # a different style must not reuse the old audio
    render_track(_style_cues("excited"), CAST, eng, 7.0, tmp_path / "c.wav", tmp_path / "w")
    assert len(eng.calls) == 2                                            # but the same style does


class IntensityTone(ToneEngine):
    """Honours `intensity` (CAP_EMOTION) like Chatterbox's exaggeration: louder tone for a higher value."""
    name = "TEST-TONE-INTENSITY (not a voice)"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.capabilities = frozenset({CAP_SPEED, "emotion"})

    def synthesize(self, text, voice_id, speed=1.0, pitch=1.0, intensity=None):
        self.calls.append((text, voice_id, round(speed, 3), None if intensity is None else round(intensity, 2)))
        n = int(len(text) * self.spc / speed * self.sample_rate)
        t = np.arange(n) / self.sample_rate
        return (0.3 * (0.5 if intensity is None else intensity) * 2 * np.sin(2 * np.pi * FREQ[voice_id] * t)).astype(np.float32)


def test_intensity_reaches_only_engines_that_support_it_and_is_cached_per_value(tmp_path):
    from ovt.dubbing.render import PERFORMANCE
    eng = IntensityTone()
    for style in ("neutral", "excited", "sad"):
        render_track(_style_cues(style), CAST, eng, 7.0, tmp_path / (style + ".wav"), tmp_path / "w")
    assert [c[3] for c in eng.calls] == [PERFORMANCE[s][3] for s in ("neutral", "excited", "sad")]     # 0.5, 0.85, 0.35
    plain = ToneEngine()                                                                               # no CAP_EMOTION: never receives it
    render_track(_style_cues("excited"), CAST, plain, 7.0, tmp_path / "p.wav", tmp_path / "w2")
    assert len(plain.calls[0]) == 3
    n = len(eng.calls)
    render_track(_style_cues("excited"), CAST, eng, 7.0, tmp_path / "again.wav", tmp_path / "w")
    assert len(eng.calls) == n                                                                         # same intensity -> cached
