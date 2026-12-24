"""Dialogue vs music+effects separation with UVR MDX-Net ONNX models (pure numpy + onnxruntime, no torch).

The model predicts the INSTRUMENTAL stem (everything that is not the voice) of a stereo 44.1 kHz mix:
    background = model(mix)        # music + effects, dialogue removed (as far as the model can)
    voices     = mix - background  # the original dialogue (leaks a little music)
The background is what the Arabic dub is mixed over, so the ORIGINAL dialogue is really gone, not just lowered.

Honest limits: these models were trained on music (singing voice). They remove speech well but not perfectly: some
speech leaks into the background and quiet effects can be dulled. The result is measured in tests/test_separation.py.

Memory: the file is decoded and processed in segments (default 5 min), so a 3-hour film needs a few hundred MB."""
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..errors import CancelledError, MediaError, OVTError
from ..media import FFmpeg, _NO_WINDOW

SR = 44100
N_FFT, HOP, DIM_F, DIM_T = 6144, 1024, 3072, 256
CHUNK = HOP * (DIM_T - 1)                       # 261120 samples = 5.92 s: exactly DIM_T STFT frames
COMPENSATE = 1.035                              # UVR's calibrated gain for the MDX-Net Inst models
_WIN = np.hanning(N_FFT + 1)[:-1].astype(np.float32)          # periodic Hann (== torch.hann_window)


def stft(x: np.ndarray) -> np.ndarray:
    """(C, N) -> complex (C, N_FFT//2+1, frames); same as torch.stft(center=True, reflect)."""
    pad = N_FFT // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    frames = 1 + (xp.shape[1] - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    spec = np.fft.rfft(xp[:, idx] * _WIN, axis=-1)                  # (C, frames, bins)
    return np.transpose(spec, (0, 2, 1))


def istft(spec: np.ndarray, length: int) -> np.ndarray:
    """complex (C, bins, frames) -> (C, length)."""
    c, _, frames = spec.shape
    fr = np.fft.irfft(np.transpose(spec, (0, 2, 1)), n=N_FFT, axis=-1) * _WIN       # (C, frames, N_FFT)
    total = N_FFT + HOP * (frames - 1)
    out = np.zeros((c, total), np.float32)
    norm = np.zeros(total, np.float32)
    w2 = _WIN ** 2
    for i in range(frames):
        out[:, i * HOP:i * HOP + N_FFT] += fr[:, i]
        norm[i * HOP:i * HOP + N_FFT] += w2
    out /= np.maximum(norm, 1e-8)
    pad = N_FFT // 2
    return out[:, pad:pad + length]


def _to_model(spec: np.ndarray) -> np.ndarray:
    """complex (2, 3073, T) -> float (1, 4, 3072, T)  [L re, L im, R re, R im]."""
    s = spec[:, :DIM_F]
    return np.stack([s[0].real, s[0].imag, s[1].real, s[1].imag])[None].astype(np.float32)


def _from_model(y: np.ndarray) -> np.ndarray:
    """float (1, 4, 3072, T) -> complex (2, 3073, T) (the missing top bin is zero)."""
    z = np.zeros((2, N_FFT // 2 + 1, y.shape[-1]), np.complex64)
    z[0, :DIM_F] = y[0, 0] + 1j * y[0, 1]
    z[1, :DIM_F] = y[0, 2] + 1j * y[0, 3]
    return z


def make_session(path, so=None, providers=None):
    """onnxruntime session that survives non-English folder names: if the normal open fails for a non-ASCII path, retry on a
    cached copy under an ASCII path (the whole folder when the model keeps its weights in a sibling '.onnx_data' file)."""
    import onnxruntime as ort
    p = Path(path)
    try:
        return ort.InferenceSession(str(p), so, providers=providers)
    except Exception as first:
        if str(p).isascii():
            raise
        from ..pathutil import ascii_path, ascii_tree
        try:
            external = any(p.parent.glob(p.stem + "*.onnx_data")) or any(p.parent.glob(p.name + "_data"))
            alt = Path(ascii_tree(p.parent)) / p.name if external else Path(ascii_path(p))
            return ort.InferenceSession(str(alt), so, providers=providers)
        except Exception:
            raise first


def providers_for(device: str = "cpu") -> list:
    import onnxruntime as ort
    have = ort.get_available_providers()
    order = {"cuda": ["CUDAExecutionProvider", "DmlExecutionProvider"], "dml": ["DmlExecutionProvider"],
             "auto": ["CUDAExecutionProvider", "DmlExecutionProvider"], "cpu": []}.get(device, [])
    return [p for p in order if p in have] + ["CPUExecutionProvider"]


class MDXSeparator:
    def __init__(self, model_path, device: str = "cpu", threads: int = 0, overlap: float = 0.25):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        try:
            self.sess = make_session(model_path, so, providers_for(device))
        except Exception as e:
            raise OVTError("Cannot load the separation model: %s" % e)
        self.provider = self.sess.get_providers()[0]
        self.overlap = overlap
        self.step = int(CHUNK * (1.0 - overlap))
        self.in_name = self.sess.get_inputs()[0].name

    def _run(self, chunk: np.ndarray) -> np.ndarray:
        """(2, CHUNK) -> (2, CHUNK) background of one chunk."""
        n = chunk.shape[1]
        if n < CHUNK:
            chunk = np.pad(chunk, ((0, 0), (0, CHUNK - n)))
        y = self.sess.run(None, {self.in_name: _to_model(stft(chunk))})[0]
        return (istft(_from_model(y), CHUNK) * COMPENSATE)[:, :n]

    def separate_array(self, mix: np.ndarray, progress: Optional[Callable] = None,
                       cancel: Optional[threading.Event] = None) -> np.ndarray:
        """mix: (2, N) float32 at 44.1 kHz -> background (2, N). Chunks overlap and are cross-faded."""
        n = mix.shape[1]
        acc = np.zeros((2, n), np.float32)
        wsum = np.zeros(n, np.float32)
        ov = CHUNK - self.step
        fade = np.linspace(0.0, 1.0, max(ov, 1), dtype=np.float32)
        starts = list(range(0, max(n - ov, 1), self.step)) or [0]
        for k, s0 in enumerate(starts):
            if cancel is not None and cancel.is_set():
                raise CancelledError("Separation cancelled")
            piece = mix[:, s0:s0 + CHUNK]
            y = self._run(piece)
            m = y.shape[1]
            w = np.ones(m, np.float32)
            if k > 0:
                w[:min(ov, m)] = fade[:min(ov, m)] + 1e-3
            if k < len(starts) - 1 and m > ov:
                w[m - ov:] = np.minimum(w[m - ov:], fade[::-1] + 1e-3)
            acc[:, s0:s0 + m] += y * w
            wsum[s0:s0 + m] += w
            if progress:
                progress(k + 1, len(starts), "Separating")
        return acc / np.maximum(wsum, 1e-6)


def _decode(ff: FFmpeg, source, audio_index: int, start: float, dur: float) -> np.ndarray:
    cmd = [ff.ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-ss", "%.3f" % start, "-t", "%.3f" % dur,
           "-i", str(source), "-map", "0:a:%d" % audio_index, "-vn", "-sn", "-dn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
    if r.returncode != 0:
        raise MediaError("Cannot decode the audio for separation: " + r.stderr.decode("utf-8", "replace")[-200:])
    x = np.frombuffer(r.stdout, dtype="<f4")
    return x[: len(x) // 2 * 2].reshape(-1, 2).T.copy()


def separate_file(ff: FFmpeg, model_path, source, out_background, out_voices=None, audio_index: int = 0, device: str = "cpu",
                  segment_s: float = 300.0, xfade_s: float = 2.0, progress: Optional[Callable] = None,
                  cancel: Optional[threading.Event] = None, max_duration: Optional[float] = None) -> dict:
    """Write the background (and optionally the voices) of `source`'s audio track as 44.1 kHz stereo 16-bit WAV."""
    import wave
    from ..fsutil import ensure_free_space
    info = ff.probe(source)
    if not info.audio_tracks:
        raise MediaError("The file has no audio to separate.")
    total = min(info.duration, max_duration) if max_duration else info.duration
    out_background = Path(out_background)
    out_background.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_space(out_background.parent, int(total * SR * 4 * (2 if out_voices else 1)) + 50 * 2**20, "the separated audio")
    sep = MDXSeparator(model_path, device)
    outs = [(out_background, "bg")] + ([(Path(out_voices), "voice")] if out_voices else [])
    tmps = {k: p.with_name(p.name + ".part") for p, k in outs}
    ws = {}
    for p, k in outs:
        w = wave.open(str(tmps[k]), "wb")
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        ws[k] = w
    xf = int(xfade_s * SR)
    tail = {k: None for k in ws}               # the last xf samples are held back and cross-faded into the next segment
    try:
        n_seg = max(1, int(np.ceil(total / segment_s)))
        for si in range(n_seg):
            start = si * segment_s                         # segment si covers [start, start+segment+xfade]; its last xfade seconds
            last = si == n_seg - 1                         # are held back and cross-faded with the head of segment si+1
            dur = (total - start) if last else min(segment_s + xfade_s, total - start)
            if dur <= 0:
                break
            mix = _decode(ff, source, audio_index, start, dur)
            bg = sep.separate_array(mix, progress=(lambda d, t, m, si=si: progress(si + d / t, n_seg, m)) if progress else None,
                                    cancel=cancel)
            parts = {"bg": bg, "voice": mix - bg}
            for _p, k in outs:
                y = parts[k]
                if si > 0 and tail[k] is not None:                         # cross-fade the held-back tail with this segment's head
                    n = min(xf, y.shape[1], tail[k].shape[1])
                    ramp = np.linspace(0, 1, n, dtype=np.float32)
                    y = y.copy()
                    y[:, :n] = tail[k][:, :n] * (1 - ramp) + y[:, :n] * ramp
                hold = 0 if last else min(xf, y.shape[1])
                body = y[:, : y.shape[1] - hold] if hold else y
                ws[k].writeframes((np.clip(body.T, -1, 1) * 32767).astype("<i2").tobytes())
                tail[k] = y[:, y.shape[1] - hold:] if hold else None
        for k in ws:
            ws[k].close()
        for p, k in outs:
            tmps[k].replace(p)
    except BaseException:
        for k in ws:
            try:
                ws[k].close()
            except Exception:
                pass
            tmps[k].unlink(missing_ok=True)
        raise
    return {"background": str(out_background), "voices": str(out_voices) if out_voices else None, "provider": sep.provider,
            "seconds": total}
