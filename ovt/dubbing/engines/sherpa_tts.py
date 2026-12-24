"""Arabic voices through sherpa-onnx (Kokoro-style 'Nabra' and Piper/VITS voice packs installed as models/tts/<id>).

IMPORTANT version note: these packs need sherpa-onnx 1.x. From 2.0 the built-in espeak-ng phonemizer was removed, so
Kokoro/Piper voices cannot speak (verified: 'phoneme_codepoints is empty'). requirements.txt therefore pins <2.

Voices: every installed pack gives its base voice. Single-speaker Kokoro packs also give two DERIVED variants
(deeper / higher) made by shifting the pitch of the same voice. They are real, audibly different voices for casting
different characters, but they are variants of one voice, not different people; the list says so.

Speed is real (the model's own speed input). Pitch is a small continuous multiplier (used by the performance styles) on top of the variant.
There is no real emotion control."""
import threading
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..tts_base import CAP_PITCH, CAP_SPEED, TTSEngine, Voice
from ...errors import ModelIntegrityError, OVTError

OUT_SR = 24000
VARIANTS = {"base": 1.0, "deep": 0.88, "high": 1.12}      # pitch factor (<1 deeper, >1 higher)
VARIANT_NAMES_AR = {"base": "أساسي", "deep": "أعمق", "high": "أرفع"}


def resample(x: np.ndarray, new_len: int) -> np.ndarray:
    """Linear-interpolation resample to `new_len` samples (adequate for the small ratios used here)."""
    if new_len <= 0 or len(x) == 0:
        return np.zeros(0, np.float32)
    if new_len == len(x):
        return x.astype(np.float32, copy=False)
    pos = np.linspace(0, len(x) - 1, new_len)
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


def prepare_text(text: str) -> str:
    return " ".join(text.replace("\u200f", "").replace("\u200e", "").split())


class SherpaTTSEngine(TTSEngine):
    name = "sherpa-onnx TTS"
    sample_rate = OUT_SR
    capabilities = frozenset({CAP_SPEED, CAP_PITCH})

    def __init__(self, models, threads: int = 4):
        self.models, self.threads = models, threads
        self._tts: Dict[str, object] = {}
        self._lock = threading.Lock()
        try:
            import sherpa_onnx
            self.version = sherpa_onnx.__version__
        except Exception:
            self.version = "unavailable"

    # ---- voices ----
    def _packs(self) -> List[dict]:
        return self.models.list("tts")

    def voices(self) -> List[Voice]:
        out = []
        for m in self._packs():
            lic = m.get("license", "UNSPECIFIED")
            nc = "NON-commercial" in lic.upper() or "-NC" in lic.upper()
            commercial = "no" if nc else "unverified"
            if m.get("tts_type") == "kokoro":
                for var in VARIANTS:
                    note = "نفس الصوت الأصلي بنبرة مختلفة (أقل وضوحًا قليلًا من الأساسي)" if var != "base" else "الفصحى، الأوضح في اختباري"
                    out.append(Voice("%s:%s" % (m["id"], var), "%s — %s" % (m["name"], VARIANT_NAMES_AR[var]), "ar", self.name, lic, commercial, note))
            else:
                out.append(Voice("%s:base" % m["id"], m["name"], "ar", self.name, lic, commercial,
                                 "سريع؛ مدرَّب على نص مُشكَّل فقد يضعف مع النص بلا تشكيل"))
        return out

    # ---- synthesis ----
    def _load(self, model_id: str):
        with self._lock:
            if model_id in self._tts:
                return self._tts[model_id]
            try:
                import sherpa_onnx
            except Exception as e:
                raise OVTError("sherpa-onnx is not available: %s" % e)
            if int(sherpa_onnx.__version__.split(".")[0]) >= 2:
                raise OVTError("Arabic voices need sherpa-onnx 1.x (found %s): the espeak phonemizer was removed in 2.0. "
                               "Install the version pinned in requirements.txt." % sherpa_onnx.__version__)
            m = self.models.require("tts", model_id)
            d = Path(m["path"])
            from ...pathutil import ascii_path, ascii_tree
            if m.get("tts_type") == "kokoro":
                model = next((f for f in ("model.int8.onnx", "model.onnx") if (d / f).is_file()), None) or next(d.glob("*.onnx")).name
                cfg_m = sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=ascii_path(d / model), voices=ascii_path(d / "voices.bin"), tokens=ascii_path(d / "tokens.txt"),
                        data_dir=ascii_tree(d / "espeak-ng-data")),
                    num_threads=self.threads, provider="cpu")
            else:
                model = next(f for f in d.glob("*.onnx"))
                cfg_m = sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=ascii_path(model), tokens=ascii_path(d / "tokens.txt"), data_dir=ascii_tree(d / "espeak-ng-data")),
                    num_threads=self.threads, provider="cpu")
            cfg = sherpa_onnx.OfflineTtsConfig(model=cfg_m)
            if not cfg.validate():
                raise ModelIntegrityError("The voice '%s' could not be loaded (damaged or incompatible files)." % model_id)
            tts = sherpa_onnx.OfflineTts(cfg)
            self._tts[model_id] = tts
            return tts

    def _split(self, voice_id: str) -> Tuple[str, str]:
        mid, _, var = voice_id.partition(":")
        if var not in VARIANTS:
            raise OVTError("Unknown voice: %s" % voice_id)
        return mid, var

    def synthesize(self, text: str, voice_id: str, speed: float = 1.0, pitch: float = 1.0, intensity: float = None) -> np.ndarray:
        mid, var = self._split(voice_id)
        text = prepare_text(text)
        if not text:
            return np.zeros(0, np.float32)
        tts = self._load(mid)
        f = VARIANTS[var] * min(1.25, max(0.8, float(pitch)))
        # Pitch variant: speak f times slower, then play it f times faster -> pitch x f, same duration as requested.
        a = tts.generate(text, sid=0, speed=float(speed) / f)
        x = np.asarray(a.samples, dtype=np.float32)
        if len(x) == 0:
            return x
        sr = int(a.sample_rate)
        target_len = int(round(len(x) / f * OUT_SR / sr))
        return resample(x, target_len)
