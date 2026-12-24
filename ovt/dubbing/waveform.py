"""Amplitude envelope of any audio/video file for the timeline view. Decoded by ffmpeg to 8 kHz mono and reduced on the
fly in blocks, so a 3-hour file needs a few MB of RAM."""
import subprocess
from typing import Optional

import numpy as np

from ..errors import MediaError
from ..media import FFmpeg, _NO_WINDOW

ENV_SR = 8000


def envelope(ff: FFmpeg, source, duration: float, bins: int = 2000, audio_index: int = 0) -> np.ndarray:
    """`bins` values in 0..1: the peak amplitude of each equal slice of `duration` seconds."""
    if duration <= 0 or bins <= 0:
        return np.zeros(0, np.float32)
    total = int(round(duration * ENV_SR))
    spb = max(1, -(-total // bins))                                   # samples per bin (ceil)
    cmd = [ff.ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(source),
           "-map", "0:a:%d" % audio_index, "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(ENV_SR), "-f", "s16le", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
    out, carry = [], np.zeros(0, np.float32)
    try:
        while True:
            raw = p.stdout.read(1 << 20)
            if not raw:
                break
            x = np.abs(np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32)) / 32768.0
            buf = np.concatenate([carry, x]) if len(carry) else x
            n = len(buf) // spb
            if n:
                out.append(buf[: n * spb].reshape(n, spb).max(axis=1))
            carry = buf[n * spb:]
        if len(carry):
            out.append(np.array([carry.max()], np.float32))
        err = p.stderr.read().decode("utf-8", "replace")
        if p.wait() != 0 and not out:
            raise MediaError("Cannot read the audio for the timeline: " + err[-200:])
    finally:
        if p.poll() is None:
            p.kill()
    env = np.concatenate(out) if out else np.zeros(0, np.float32)
    if len(env) < bins:
        env = np.concatenate([env, np.zeros(bins - len(env), np.float32)])
    return env[:bins]
