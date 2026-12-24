"""Several voice engines behind one TTSEngine: the dubbing code sees one list of voices; each voice is routed to its engine."""
from typing import List

import numpy as np

from ..tts_base import TTSEngine, Voice


class MultiEngine(TTSEngine):
    name = "multi"
    sample_rate = 24000                      # every member must produce 24 kHz (sherpa voices are resampled to it)

    def __init__(self, engines: List[TTSEngine]):
        self.engines = list(engines)
        self.capabilities = frozenset().union(*[e.capabilities for e in self.engines]) if self.engines else frozenset()
        self._owner = {}

    def voices(self) -> List[Voice]:
        out = []
        self._owner = {}
        for e in self.engines:
            for v in e.voices():
                out.append(v); self._owner[v.id] = e
        return out

    def _engine(self, voice_id: str) -> TTSEngine:
        if voice_id not in self._owner:
            self.voices()
        if voice_id not in self._owner:
            raise KeyError("no engine for voice %s" % voice_id)
        return self._owner[voice_id]

    def capabilities_for(self, voice_id: str) -> frozenset:
        return self._engine(voice_id).capabilities_for(voice_id)

    def synthesize(self, text, voice_id, speed=1.0, pitch=1.0, intensity=None) -> np.ndarray:
        e = self._engine(voice_id)
        kw = {}
        if pitch != 1.0:
            kw["pitch"] = pitch
        if intensity is not None:
            kw["intensity"] = intensity
        return e.synthesize(text, voice_id, speed, **kw)

    def fingerprint_for(self, voice_id: str) -> str:
        return self._engine(voice_id).fingerprint_for(voice_id)

    def fingerprint(self) -> str:
        return "multi[" + ";".join(e.fingerprint() for e in self.engines) + "]"


def default_engine(paths, models, ffmpeg: str = "ffmpeg", device: str = "cpu") -> TTSEngine:
    """All voice engines the program knows; engines without installed voices simply contribute nothing."""
    from .chatterbox_onnx import ChatterboxEngine
    from .sherpa_tts import SherpaTTSEngine
    return MultiEngine([SherpaTTSEngine(models), ChatterboxEngine(models, voices_dir=paths.home / "voices", ffmpeg=ffmpeg, device=device)])
