"""Voice casting + timing fit + rendering of the Arabic dubbing track.

Design rules (from the product brief):
 * a speaker keeps the SAME voice for the whole video (the cast is explicit, never random);
 * the Arabic text is NEVER shortened or edited to make it fit; if it cannot fit, a warning is reported and the
   audio is left whole (the user edits the text/timing);
 * one cue can be regenerated without regenerating the others (per-cue audio cache);
 * the whole track is written to a disk-backed buffer, never held in RAM (3-hour videos).
"""
import hashlib
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set

import numpy as np

from ..errors import CancelledError, OVTError
from ..fsutil import ensure_free_space
from .textnorm import speakable
from .tts_base import CAP_EMOTION, CAP_PITCH, CAP_SPEED, TTSEngine, Voice

MAX_SPEED = 1.35          # beyond this, speech stops sounding natural: report instead of rushing it
OVERRUN_ALLOWED_S = 0.4   # audio may run this long past its slot if the next cue starts later than that
TOLERANCE = 1.03          # engines do not hit a requested duration exactly
FADE_S = 0.005            # 5 ms fades: no clicks where a cue starts/ends


# Performance styles. HONEST NAME: these are real, measurable changes of speaking RATE, PITCH and LEVEL - not synthesized
# emotion (the available voices cannot do that). Deviations are kept small because pitch shifting costs some clarity.
# style: (speed multiplier, pitch multiplier, gain dB, expressiveness for engines with CAP_EMOTION such as Chatterbox).
# The expressiveness value is an INTENSITY (how dramatic), not an emotion name: the emotion itself comes from the text.
PERFORMANCE = {
    "neutral": (1.00, 1.00, 0.0, 0.5), "calm": (0.92, 0.97, -2.0, 0.3), "excited": (1.10, 1.05, 2.0, 0.85), "angry": (1.06, 0.96, 3.0, 0.9),
    "sad": (0.88, 0.95, -3.0, 0.35), "happy": (1.08, 1.04, 1.5, 0.7), "formal": (0.97, 1.00, 0.0, 0.4), "fast": (1.20, 1.00, 0.0, 0.5),
    "slow": (0.80, 1.00, 0.0, 0.5),
}


@dataclass
class VoiceSetting:
    voice_id: str
    speed: float = 1.0
    gain_db: float = 0.0


@dataclass
class DubCue:
    index: int
    start: float
    end: float
    text: str
    speaker: str = ""
    voice_id: Optional[str] = None      # per-cue override
    speed: Optional[float] = None       # per-cue override
    gain_db: float = 0.0
    shift_s: float = 0.0                # move the audio earlier/later without changing the subtitle time
    performance: str = "neutral"        # key of PERFORMANCE


@dataclass
class Placement:
    index: int
    start: float
    duration: float
    voice_id: str
    speed_used: float
    cached: bool
    warning: str = ""                   # "", "overrun", "too_long", "overlap", "no_speed_control", "empty_text", "silent_audio"


@dataclass
class RenderResult:
    wav: Path
    sample_rate: int
    duration: float
    placements: List[Placement] = field(default_factory=list)

    @property
    def warnings(self):
        return [p for p in self.placements if p.warning in ("too_long", "overlap", "silent_audio", "no_speed_control", "empty_text")]


def cues_from_subtitles(cues) -> List[DubCue]:
    """subtitles.Cue -> DubCue (uses Cue.speaker, which the speaker-detection stage fills in)."""
    return [DubCue(i, c.start, c.end, c.text, getattr(c, "speaker", "") or "") for i, c in enumerate(cues, 1)]


def auto_cast(speakers: Sequence[str], voices: Sequence[Voice]) -> Dict[str, VoiceSetting]:
    """Deterministic first suggestion: speakers in sorted order get the voices in listed order. The user can change
    every entry. The first speakers get the first voices, so a re-run gives the same cast. We never guess gender/age."""
    if not voices:
        raise OVTError("No voice is installed. Install a voice in the Models page first.")
    order = sorted({s for s in speakers})
    return {s: VoiceSetting(voices[i % len(voices)].id) for i, s in enumerate(order)}


def speakers_sharing_a_voice(cast: Dict[str, VoiceSetting]) -> List[str]:
    seen, shared = {}, []
    for spk, vs in cast.items():
        if vs.voice_id in seen:
            shared += [seen[vs.voice_id], spk]
        seen.setdefault(vs.voice_id, spk)
    return sorted(set(shared))


def _key(engine: TTSEngine, voice_id: str, speed: float, text: str, pitch: float = 1.0, intensity=None) -> str:
    raw = "%s\n%s\n%.3f\n%.3f\n%s\n%s" % (engine.fingerprint_for(voice_id), voice_id, speed, pitch, "-" if intensity is None else "%.2f" % intensity, text)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class _Synth:
    def __init__(self, engine: TTSEngine, cache_dir: Path, force: Set[int]):
        self.engine, self.dir, self.force = engine, Path(cache_dir), force
        self.dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def get(self, cue_index: int, text: str, voice_id: str, speed: float, pitch: float = 1.0, intensity=None):
        f = self.dir / (_key(self.engine, voice_id, speed, text, pitch, intensity) + ".npy")
        if f.is_file() and cue_index not in self.force:
            try:
                return np.load(f), True
            except Exception:
                f.unlink(missing_ok=True)            # damaged cache entry: just regenerate
        kw = {}
        if pitch != 1.0:
            kw["pitch"] = pitch
        if intensity is not None:
            kw["intensity"] = intensity
        audio = np.asarray(self.engine.synthesize(text, voice_id, speed, **kw), dtype=np.float32).reshape(-1)
        self.calls += 1
        tmp = f.with_suffix(".tmp.npy")
        np.save(tmp, audio)
        tmp.replace(f)
        return audio, False


def invalidate_cue_cache(engine: TTSEngine, cache_dir, cue: DubCue, setting: VoiceSetting) -> None:
    """Drop the cached audio of one cue (the next render regenerates only this one)."""
    sp = cue.speed if cue.speed is not None else setting.speed
    p_speed, p_pitch, _g, p_int = PERFORMANCE.get(cue.performance, PERFORMANCE["neutral"])
    vid = cue.voice_id or setting.voice_id
    caps = engine.capabilities_for(vid)
    pitch = p_pitch if CAP_PITCH in caps else 1.0
    inten = p_int if CAP_EMOTION in caps else None
    (Path(cache_dir) / (_key(engine, vid, round(min(1.5, max(0.6, sp * p_speed)), 3), speakable(cue.text), pitch, inten) + ".npy")).unlink(missing_ok=True)


class _StreamTimeline:
    """Mono timeline written straight to a 16-bit WAV. Only the not-yet-final window (about a minute of audio) is in
    memory, so a 3-hour video needs a few MB of RAM, not gigabytes."""

    def __init__(self, tmp_path: Path, sr: int):
        self.sr, self.origin, self.buf = sr, 0, np.zeros(0, np.float32)
        self.w = wave.open(str(tmp_path), "wb")
        self.w.setnchannels(1); self.w.setsampwidth(2); self.w.setframerate(sr)

    def add(self, i0: int, seg: np.ndarray) -> None:
        if i0 < self.origin:                                   # cannot happen (flush is bounded by the earliest pending start)
            seg, i0 = seg[self.origin - i0:], self.origin
        end = i0 + len(seg) - self.origin
        if end > len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros(end - len(self.buf), np.float32)])
        self.buf[i0 - self.origin:end] += seg

    def flush_to(self, upto: int) -> None:
        if upto <= self.origin:
            return
        n = upto - self.origin
        chunk = self.buf[:n] if len(self.buf) >= n else np.concatenate([self.buf, np.zeros(n - len(self.buf), np.float32)])
        self.w.writeframes((np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
        self.buf, self.origin = self.buf[n:], upto

    def close(self, total_samples: int) -> int:
        self.flush_to(max(total_samples, self.origin + len(self.buf)))
        n = self.origin
        self.w.close()
        return n

    def abort(self) -> None:
        try:
            self.w.close()
        except Exception:
            pass


def render_track(cues: Sequence[DubCue], cast: Dict[str, VoiceSetting], engine: TTSEngine, total_duration: float,
                 out_wav, work_dir, progress: Optional[Callable] = None, cancel: Optional[threading.Event] = None,
                 regenerate: Optional[Set[int]] = None, default_voice: Optional[str] = None) -> RenderResult:
    """Synthesize every cue, fit it into its time slot, place it on a silent timeline and write a mono 16-bit WAV."""
    out_wav, work_dir = Path(out_wav), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sr = int(engine.sample_rate)
    synth = _Synth(engine, work_dir / "cue_cache", set(regenerate or ()))
    ordered = sorted(cues, key=lambda c: (c.start, c.index))
    starts = [c.start for c in ordered]
    ensure_free_space(out_wav.parent, int((max(total_duration, 0.0) + 60) * sr * 2) + 100 * 2**20, "the dubbing audio")
    # earliest moment any not-yet-placed cue can still write to (a negative shift moves a cue earlier)
    suffix_min = [0.0] * (len(ordered) + 1)
    suffix_min[-1] = float("inf")
    for k in range(len(ordered) - 1, -1, -1):
        suffix_min[k] = min(suffix_min[k + 1], max(0.0, ordered[k].start + ordered[k].shift_s))
    tmp_wav = out_wav.with_name(out_wav.name + ".part")
    tl = _StreamTimeline(tmp_wav, sr)
    placements: List[Placement] = []
    last_end = float(total_duration)
    try:
        for n, cue in enumerate(ordered):
            if cancel is not None and cancel.is_set():
                raise CancelledError("Dubbing cancelled")
            if progress:
                progress(n, len(ordered), "Voicing cue %d/%d" % (n + 1, len(ordered)))
            setting = cast.get(cue.speaker) or cast.get("") or (VoiceSetting(default_voice) if default_voice else None)
            voice_id = cue.voice_id or (setting.voice_id if setting else None)
            if not voice_id:
                raise OVTError("No voice is assigned to speaker %r (cue %d)." % (cue.speaker, cue.index))
            spoken = speakable(cue.text)                 # numbers/symbols as words; sound-effect annotations -> nothing
            if not spoken.strip():
                placements.append(Placement(cue.index, cue.start, 0.0, voice_id, 1.0, False, "empty_text"))
            else:
                caps = engine.capabilities_for(voice_id)
                can_speed, can_pitch = CAP_SPEED in caps, CAP_PITCH in caps
                p_speed, p_pitch, p_gain, p_int = PERFORMANCE.get(cue.performance, PERFORMANCE["neutral"])
                intensity = p_int if CAP_EMOTION in caps else None
                speed = round(min(1.5, max(0.6, (cue.speed if cue.speed is not None else (setting.speed if setting else 1.0)) * p_speed)), 3)
                pitch = p_pitch if can_pitch else 1.0
                gain = 10 ** (((setting.gain_db if setting else 0.0) + cue.gain_db + p_gain) / 20.0)
                slot = max(cue.end - cue.start, 0.2)
                nxt = next((s for s in starts[n + 1:] if s > cue.start), None)
                audio, cached = synth.get(cue.index, spoken, voice_id, speed, pitch, intensity)
                warn = ""
                dur = len(audio) / sr
                if dur > slot * TOLERANCE:
                    if can_speed and speed < MAX_SPEED:
                        want = min(MAX_SPEED, speed * dur / slot)
                        a2, c2 = synth.get(cue.index, spoken, voice_id, round(want, 3), pitch, intensity)
                        audio, cached, speed, dur = a2, cached and c2, round(want, 3), len(a2) / sr
                    elif not can_speed:
                        warn = "no_speed_control"
                allowed = slot + (min(OVERRUN_ALLOWED_S, nxt - cue.end) if nxt is not None and nxt > cue.end else
                                  (OVERRUN_ALLOWED_S if nxt is None else 0.0))
                if dur > slot * TOLERANCE and not warn:
                    warn = "overrun" if dur <= allowed * TOLERANCE else "too_long"
                if len(audio) == 0 or float(np.abs(audio).max()) < 1e-4:
                    warn = "silent_audio"
                start_s = max(0.0, cue.start + cue.shift_s)
                if nxt is not None and start_s + dur > nxt + 0.05 and warn not in ("too_long", "silent_audio"):
                    warn = "overlap"
                if len(audio):
                    seg = audio * np.float32(gain)
                    k = min(int(FADE_S * sr), len(seg) // 2)
                    if k:
                        ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
                        seg[:k] *= ramp
                        seg[-k:] *= ramp[::-1]
                    tl.add(int(start_s * sr), seg)
                    last_end = max(last_end, start_s + len(seg) / sr)
                placements.append(Placement(cue.index, start_s, len(audio) / sr, voice_id, float(speed), cached, warn))
            safe = int(suffix_min[n + 1] * sr) if suffix_min[n + 1] != float("inf") else tl.origin + len(tl.buf)
            if safe - tl.origin > 20 * sr:                       # batch the writes: flush once 20 s are final
                tl.flush_to(safe)
        n_out = tl.close(int(np.ceil(last_end * sr)))
        tmp_wav.replace(out_wav)
    except BaseException:
        tl.abort()
        tmp_wav.unlink(missing_ok=True)
        raise
    if progress:
        progress(len(ordered), len(ordered), "Done")
    return RenderResult(out_wav, sr, n_out / sr, placements)
