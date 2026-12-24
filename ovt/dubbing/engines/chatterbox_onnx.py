"""Chatterbox Multilingual (Resemble AI, MIT) through onnxruntime: Arabic speech with voice cloning and an expressiveness control.

STATUS: UNVERIFIED. Written from the official ONNX inference script (onnx-community/chatterbox-multilingual-ONNX README), whose
control flow is reproduced here. The flow/shape plumbing is covered by tests with stand-in sessions; the REAL model has not been
run by the author (Hugging Face is unreachable from the build sandbox): speech quality, speed and memory are unmeasured.

How it works (4 ONNX models):
  speech_encoder   reference voice (24 kHz) -> conditioning (cond_emb, prompt_token, ref_x_vector, prompt_feat)   [cached per voice]
  embed_tokens     text token ids (+ `exaggeration`) -> embeddings
  language_model   Llama-0.5B with KV cache: generates SPEECH tokens one by one (greedy + repetition penalty 1.2 => deterministic)
  conditional_decoder  speech tokens + voice -> 24 kHz waveform
Controls: `intensity` -> the model's `exaggeration` (how dramatic; NOT an emotion name - the emotion comes from the text/voice);
speed -> ffmpeg `atempo` after synthesis (the model has no speed input); no pitch control.
Voices: 'default' (the pack's default_voice.wav) and any reference WAV in <program>/voices (cloning). Clone only voices you have the
right to use. The optional PerTh watermark of the reference script is NOT applied (needs an extra package).
Speed warning: a 0.5B language model on a CPU is slow (tens of seconds per sentence is plausible); use a GPU provider if possible."""
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...errors import ModelIntegrityError, OVTError
from ...media import _NO_WINDOW
from ..tts_base import CAP_EMOTION, CAP_SPEED, TTSEngine, Voice

SR = 24000
START_SPEECH_TOKEN, STOP_SPEECH_TOKEN = 6561, 6562
N_LAYERS, N_KV_HEADS, HEAD_DIM = 30, 16, 64
REPETITION_PENALTY = 1.2
SENTENCE_END = tuple(".!?…؟。!?")


def prepare_text(text: str, language: str = "ar") -> str:
    """Language token + a sentence-ending mark (the original model's punctuation normaliser always ends with one)."""
    t = " ".join(text.replace("\u200f", "").replace("\u200e", "").split())
    if t and not t.endswith(SENTENCE_END) and not t.endswith(("،", ",", ";", "؛")):
        t += "."
    elif t.endswith(("،", ",", ";", "؛")):
        t = t[:-1] + "."
    return "[%s]%s" % (language, t)


def penalize(scores: np.ndarray, seen: np.ndarray, penalty: float = REPETITION_PENALTY) -> np.ndarray:
    """Repetition penalty on tokens already generated (same maths as transformers' processor)."""
    out = scores.copy()
    sc = np.take_along_axis(scores, seen, axis=1)
    np.put_along_axis(out, seen, np.where(sc < 0, sc * penalty, sc / penalty), axis=1)
    return out


def atempo(ffmpeg: str, x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Pitch-preserving speed change (factor > 1 = faster) with ffmpeg's atempo, chained when outside 0.5..2."""
    if abs(factor - 1.0) < 0.01 or len(x) < int(0.15 * sr):          # too short to stretch (the filter would return nothing)
        return x
    parts, f = [], float(factor)
    while f > 2.0:
        parts.append(2.0); f /= 2.0
    while f < 0.5:
        parts.append(0.5); f /= 0.5
    parts.append(f)
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
           "-af", ",".join("atempo=%.4f" % p for p in parts), "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1"]
    r = subprocess.run(cmd, input=x.astype("<f4").tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_NO_WINDOW)
    if r.returncode != 0:
        raise OVTError("Speed change failed: " + r.stderr.decode("utf-8", "replace")[-200:])
    return np.frombuffer(r.stdout, dtype="<f4").copy()


def load_reference(ffmpeg: str, path) -> np.ndarray:
    """Any audio file -> (1, n) float32 mono at 24 kHz (what the speech encoder expects)."""
    r = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        raise OVTError("Cannot read the reference voice: %s" % path)
    return np.frombuffer(r.stdout, dtype="<f4").copy()[None, :]


def _find(root: Path, stem: str, suffix: str) -> Path:
    f = root / (stem + suffix + ".onnx")
    if f.is_file():
        return f
    found = sorted(root.glob(stem + "*.onnx"))
    if not found:
        raise ModelIntegrityError("Missing %s*.onnx in the Chatterbox pack." % stem)
    return found[0]


class ChatterboxEngine(TTSEngine):
    name = "Chatterbox (ONNX, unverified)"
    sample_rate = SR
    capabilities = frozenset({CAP_SPEED, CAP_EMOTION})

    def __init__(self, models, voices_dir=None, ffmpeg: str = "ffmpeg", device: str = "cpu", threads: int = 0):
        self.models, self.voices_dir, self.ffmpeg, self.device, self.threads = models, Path(voices_dir) if voices_dir else None, ffmpeg, device, threads
        self._lock = threading.Lock()
        self._sess: Optional[Dict] = None
        self._tok = None
        self._feat: Dict[str, Tuple] = {}
        self.version = "onnx"

    # ---- voices ----
    def _pack(self) -> Optional[dict]:
        for m in self.models.list("tts"):
            if m.get("tts_type") == "chatterbox":
                return m
        return None

    def voices(self) -> List[Voice]:
        m = self._pack()
        if not m:
            return []
        note = "تجريبي: لم يُختبر على النموذج الحقيقي"
        out = [Voice("chatterbox:default", "Chatterbox — الصوت الافتراضي", "ar", self.name, "MIT (النموذج)", "unverified", note)]
        if self.voices_dir and self.voices_dir.is_dir():
            for f in sorted(self.voices_dir.glob("*.wav")):
                out.append(Voice("chatterbox:ref:" + f.stem, "Chatterbox — %s (استنساخ)" % f.stem, "ar", self.name,
                                 "النموذج MIT؛ الصوت المرجعي مسؤوليتك", "unverified", note))
        return out

    def capabilities_for(self, voice_id: str) -> frozenset:
        return self.capabilities

    # ---- loading ----
    def _load(self):
        with self._lock:
            if self._sess is not None:
                return
            m = self.models.require("tts", self._pack()["id"]) if self._pack() else None
            if m is None:
                raise OVTError("The Chatterbox pack is not installed.")
            d = Path(m["path"])
            root = d / "onnx" if (d / "onnx").is_dir() else d
            cfg = {}
            if (d / "chatterbox.json").is_file():
                import json
                cfg = json.loads((d / "chatterbox.json").read_text(encoding="utf-8"))
            suffix = cfg.get("suffix", "")
            import onnxruntime as ort
            from ...separation.mdx import make_session, providers_for
            so = ort.SessionOptions()
            if self.threads:
                so.intra_op_num_threads = self.threads
            prov = providers_for(self.device)
            try:
                self._sess = {k: make_session(_find(root, k, suffix), so, prov)
                              for k in ("speech_encoder", "embed_tokens", "language_model", "conditional_decoder")}
            except Exception as e:
                raise ModelIntegrityError("Cannot load the Chatterbox models: %s" % str(e)[:300])
            from tokenizers import Tokenizer
            tk = d / "tokenizer.json"
            if not tk.is_file() and (root / "tokenizer.json").is_file():
                tk = root / "tokenizer.json"
            self._tok = Tokenizer.from_file(str(tk))
            self._default_voice = d / "default_voice.wav"

    def _voice_path(self, voice_id: str) -> Path:
        _, _, rest = voice_id.partition(":")
        if rest == "default":
            return self._default_voice
        if rest.startswith("ref:") and self.voices_dir:
            p = self.voices_dir / (rest[4:] + ".wav")
            if p.is_file():
                return p
        raise OVTError("Unknown or missing voice: %s" % voice_id)

    def _features(self, voice_id: str):
        if voice_id not in self._feat:
            audio = load_reference(self.ffmpeg, self._voice_path(voice_id))
            cond_emb, prompt_token, ref_x_vector, prompt_feat = self._sess["speech_encoder"].run(None, {"audio_values": audio})
            self._feat[voice_id] = (cond_emb, prompt_token, ref_x_vector, prompt_feat)
        return self._feat[voice_id]

    # ---- generation (the official loop) ----
    def generate_tokens(self, text: str, voice_id: str, exaggeration: float, max_new_tokens: int):
        s = self._sess
        cond_emb, prompt_token, ref_x_vector, prompt_feat = self._features(voice_id)
        ids = np.array([self._tok.encode(prepare_text(text)).ids], dtype=np.int64)
        position_ids = np.where(ids >= START_SPEECH_TOKEN, 0, np.arange(ids.shape[1])[np.newaxis, :] - 1)
        embed_in = {"input_ids": ids, "position_ids": position_ids.astype(np.int64), "exaggeration": np.array([exaggeration], dtype=np.float32)}
        generated = np.array([[START_SPEECH_TOKEN]], dtype=np.int64)
        past, attn = None, None
        for i in range(max_new_tokens):
            embeds = s["embed_tokens"].run(None, embed_in)[0]
            if i == 0:
                embeds = np.concatenate((cond_emb, embeds), axis=1)
                b, seq, _ = embeds.shape
                past = {"past_key_values.%d.%s" % (l, kv): np.zeros([b, N_KV_HEADS, 0, HEAD_DIM], dtype=np.float32)
                        for l in range(N_LAYERS) for kv in ("key", "value")}
                attn = np.ones((b, seq), dtype=np.int64)
            logits, *present = s["language_model"].run(None, dict(inputs_embeds=embeds, attention_mask=attn, **past))
            nxt = np.argmax(penalize(logits[:, -1, :], generated), axis=-1, keepdims=True).astype(np.int64)
            generated = np.concatenate((generated, nxt), axis=-1)
            if int(nxt.flatten()[0]) == STOP_SPEECH_TOKEN:
                break
            embed_in["input_ids"] = nxt
            embed_in["position_ids"] = np.full((ids.shape[0], 1), i + 1, dtype=np.int64)
            attn = np.concatenate([attn, np.ones((attn.shape[0], 1), dtype=np.int64)], axis=1)
            for j, k in enumerate(past):
                past[k] = present[j]
        tokens = generated[:, 1:-1] if int(generated[0, -1]) == STOP_SPEECH_TOKEN else generated[:, 1:]
        return np.concatenate([prompt_token, tokens], axis=1), ref_x_vector, prompt_feat

    def synthesize(self, text: str, voice_id: str, speed: float = 1.0, pitch: float = 1.0, intensity: float = None) -> np.ndarray:
        if not text.strip():
            return np.zeros(0, np.float32)
        self._load()
        exag = 0.5 if intensity is None else float(min(1.5, max(0.0, intensity)))
        tokens, xvec, feat = self.generate_tokens(text, voice_id, exag, max_new_tokens=int(min(800, 3 * len(text) + 60)))
        wav = self._sess["conditional_decoder"].run(None, {"speech_tokens": tokens, "speaker_embeddings": xvec, "speaker_features": feat})[0]
        x = np.squeeze(wav, axis=0).astype(np.float32).reshape(-1)
        return atempo(self.ffmpeg, x, SR, speed) if abs(speed - 1.0) >= 0.01 else x
