"""Mel spectrogram exactly as Wav2Lip computes it (numpy only), so the model sees what it was trained on.

Parameters of the original project (hparams.py): 16 kHz, pre-emphasis 0.97, n_fft 800, hop 200, win 800, 80 mel bands 55-7600 Hz
(Slaney scale), amplitude->dB with a 1e-5 floor, ref_level_db 20, min_level_db -100, symmetric normalisation to [-4, 4].
STFT padding is 'reflect' (the original used librosa 0.7, whose default was reflect)."""
import numpy as np

SR, N_FFT, HOP, WIN, N_MELS, FMIN, FMAX = 16000, 800, 200, 800, 80, 55.0, 7600.0
PREEMPH, REF_DB, MIN_DB, MAX_ABS = 0.97, 20.0, -100.0, 4.0
MEL_STEP = 16                                    # mel frames the model looks at per video frame


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-9) / min_log_hz) / logstep, f / f_sp)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), m * f_sp)


def mel_filterbank() -> np.ndarray:
    """(80, 401) Slaney-scale, Slaney-normalised triangular filters (== librosa.filters.mel with these parameters)."""
    fft_f = np.linspace(0, SR / 2.0, 1 + N_FFT // 2)
    pts = _mel_to_hz(np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), N_MELS + 2))
    fdiff = np.diff(pts)
    ramps = np.subtract.outer(pts, fft_f)
    w = np.zeros((N_MELS, len(fft_f)))
    for i in range(N_MELS):
        w[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    return (w * (2.0 / (pts[2:N_MELS + 2] - pts[:N_MELS]))[:, None]).astype(np.float32)


_FB = None


def melspectrogram(wav: np.ndarray) -> np.ndarray:
    """mono float32 at 16 kHz -> (80, frames) normalised mel."""
    global _FB
    if _FB is None:
        _FB = mel_filterbank()
    x = np.asarray(wav, dtype=np.float64)
    x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]]) if len(x) else x                 # scipy lfilter([1,-a],[1],x)
    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad), mode="reflect") if len(x) > pad else np.pad(x, (pad, pad))
    frames = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    win = np.hanning(WIN + 1)[:-1]                                                          # periodic Hann
    mag = np.abs(np.fft.rfft(xp[idx] * win, axis=-1)).T                                     # (401, frames)
    mel = _FB @ mag
    s = 20.0 * np.log10(np.maximum(1e-5, mel)) - REF_DB
    return np.clip((2 * MAX_ABS) * ((s - MIN_DB) / (-MIN_DB)) - MAX_ABS, -MAX_ABS, MAX_ABS).astype(np.float32)


def mel_chunks(mel: np.ndarray, fps: float) -> list:
    """One (80, 16) window per VIDEO frame, as in Wav2Lip's inference script (the last window is reused at the end)."""
    out, mult, i = [], 80.0 / fps, 0
    if mel.shape[1] < MEL_STEP:
        mel = np.pad(mel, ((0, 0), (0, MEL_STEP - mel.shape[1])), constant_values=-MAX_ABS)
    while True:
        s = int(i * mult)
        if s + MEL_STEP > mel.shape[1]:
            out.append(mel[:, mel.shape[1] - MEL_STEP:])
            break
        out.append(mel[:, s:s + MEL_STEP])
        i += 1
    return out
