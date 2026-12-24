"""Wav2Lip lip-sync through onnxruntime. Takes a video + the Arabic dub audio and returns a video whose speaking face
(largest face) has its mouth redrawn to follow the dub.

STATUS: the whole pipeline (face finding, mel, batching, blending, encoding, muxing, pass-through of silent parts) is tested
with a stand-in model on a real face. The REAL Wav2Lip weights were not available to the author, so mouth QUALITY is unmeasured.

Honest limits of the method: one face per frame (the largest); frontal faces only (Haar cascade); 96 px mouth detail
(visibly soft on HD video); weights are research/personal-use only; a CPU is slow (GPU strongly recommended)."""
import subprocess
import threading
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from ..errors import CancelledError, MediaError, OVTError
from ..media import FFmpeg, _NO_WINDOW
from . import audio as A
from .faces import HaarFaceFinder, blend_mouth, fill_and_smooth, padded_box

IMG = 96
SPEECH_GATE = 0.008           # RMS of the dub in the frame's time slice above which the mouth is redrawn


class Wav2LipModel:
    def __init__(self, model_path, device: str = "cpu"):
        import onnxruntime as ort
        from ..separation.mdx import make_session, providers_for
        try:
            self.sess = make_session(model_path, None, providers_for(device))
        except Exception as e:
            raise OVTError("Cannot load the lip-sync model: %s" % str(e)[:300])
        self.provider = self.sess.get_providers()[0]
        ins = self.sess.get_inputs()
        # identify inputs by shape instead of trusting names: mel has an 80 axis, the face has 6 channels
        self.mel_in = next((i for i in ins if 80 in [d for d in i.shape if isinstance(d, int)]), None)
        self.face_in = next((i for i in ins if 6 in [d for d in i.shape if isinstance(d, int)]), None)
        if self.mel_in is None or self.face_in is None:
            raise OVTError("This does not look like a Wav2Lip model (inputs: %s)." % [(i.name, i.shape) for i in ins])
        self.face_nchw = (self.face_in.shape[1] == 6)
        self.mel_nchw = (self.mel_in.shape[-2:] == [80, 16] or self.mel_in.shape[-1] == 16)

    def predict(self, mels: np.ndarray, faces_6: np.ndarray) -> np.ndarray:
        """mels (B,80,16) float, faces_6 (B,96,96,6) BGR 0..1 (masked|reference) -> (B,96,96,3) BGR uint8."""
        mel = mels[:, None, :, :].astype(np.float32) if self.mel_nchw else mels[:, :, :, None].astype(np.float32)
        face = np.transpose(faces_6, (0, 3, 1, 2)) if self.face_nchw else faces_6
        out = self.sess.run(None, {self.mel_in.name: mel, self.face_in.name: face.astype(np.float32)})[0]
        if out.shape[1] == 3:
            out = np.transpose(out, (0, 2, 3, 1))
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def decode_mono16k(ff: FFmpeg, path) -> np.ndarray:
    r = subprocess.run([ff.ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        raise MediaError("Cannot read the dub audio for lip-sync.")
    return np.frombuffer(r.stdout, dtype="<f4").copy()


ENCODER_PREFERENCE = ("libx264", "libopenh264", "h264_mf", "mpeg4")      # LGPL ffmpeg builds usually lack libx264


def pick_encoder(listing: bytes) -> str:
    """First available H.264 encoder (mpeg4 as the last resort that every build has)."""
    for e in ENCODER_PREFERENCE:
        if (b" " + e.encode() + b" ") in listing:
            return e
    return "mpeg4"


def encoder_args(enc: str, w: int, h: int, fps: float) -> list:
    bitrate = "%dk" % max(2500, int(w * h * fps * 0.10 / 1000))          # for encoders without a quality (CRF) mode
    if enc == "libx264":
        return ["-crf", "17", "-preset", "veryfast"]
    if enc in ("libopenh264", "h264_mf"):
        return ["-b:v", bitrate]
    return ["-q:v", "2"]


def _encoder(ff: FFmpeg) -> str:
    r = subprocess.run([ff.ffmpeg, "-hide_banner", "-encoders"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_NO_WINDOW)
    return pick_encoder(r.stdout)


def lipsync_video(ff: FFmpeg, video, speech_wav, out_video, model: Wav2LipModel, batch: int = 16, finder=None,
                  progress: Optional[Callable] = None, cancel: Optional[threading.Event] = None) -> dict:
    """Writes a VIDEO-ONLY file (same size/fps/frame count as the input) with the mouth redrawn where the dub speaks."""
    import cv2
    video, out_video = Path(video), Path(out_video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise MediaError("Cannot open the video for lip-sync.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wav = decode_mono16k(ff, speech_wav)
    chunks = A.mel_chunks(A.melspectrogram(wav), fps)
    spf = int(16000 / fps)
    finder = finder or HaarFaceFinder()
    # ---- pass 1: where is the face in every frame (cheap, no model) ----
    raw = []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        speaks = i < len(chunks) and float(np.sqrt(np.mean(wav[i * spf:(i + 1) * spf] ** 2) + 1e-12)) > SPEECH_GATE
        raw.append(finder.find(fr) if speaks or (i % 5 == 0) else None)     # only search near speech, plus sparse keyframes for smoothing
        i += 1
        if cancel is not None and cancel.is_set():
            cap.release(); raise CancelledError("Lip-sync cancelled")
        if progress and i % 25 == 0:
            progress(i, max(n_frames, i) * 2, "Finding faces")
    total = i
    boxes = fill_and_smooth(raw)
    cap.release()
    # ---- pass 2: render ----
    enc = _encoder(ff)
    tmp = out_video.with_name(out_video.name + ".part" + out_video.suffix)
    cmd = [ff.ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", "%.5f" % fps, "-i", "pipe:0",
           "-an", "-c:v", enc, "-pix_fmt", "yuv420p"] + encoder_args(enc, W, H, fps) + ["-y", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **_NO_WINDOW)
    cap = cv2.VideoCapture(str(video))
    synced = 0
    try:
        pending: List[tuple] = []                      # (frame, box, mel) waiting for the model

        def flush():
            nonlocal synced
            if not pending:
                return
            faces, mels = [], []
            for fr, bx, ml in pending:
                x1, y1, x2, y2 = bx
                crop = cv2.resize(fr[y1:y2, x1:x2], (IMG, IMG))
                masked = crop.copy(); masked[IMG // 2:] = 0
                faces.append(np.concatenate([masked, crop], axis=2).astype(np.float32) / 255.0)
                mels.append(ml)
            pred = model.predict(np.stack(mels), np.stack(faces))
            for (fr, bx, _m), p in zip(pending, pred):
                proc.stdin.write(blend_mouth(fr, p, bx).tobytes())
                synced += 1
            pending.clear()
        for i in range(total):
            if cancel is not None and cancel.is_set():
                raise CancelledError("Lip-sync cancelled")
            ok, fr = cap.read()
            if not ok:
                break
            bx = boxes[i] if i < len(boxes) else None
            speaks = bx is not None and i < len(chunks) and float(np.sqrt(np.mean(wav[i * spf:(i + 1) * spf] ** 2) + 1e-12)) > SPEECH_GATE
            if speaks:
                pb = padded_box(bx, fr.shape)
                if pb[2] - pb[0] >= 16 and pb[3] - pb[1] >= 16:
                    pending.append((fr, pb, chunks[i]))
                    if len(pending) >= batch:
                        flush()
                    continue
            flush()                                    # keep frame ORDER: write everything queued before a pass-through frame
            proc.stdin.write(fr.tobytes())
            if progress and i % 10 == 0:
                progress(total + i, total * 2, "Lip-sync")
        flush()
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            raise MediaError("Video encoding failed: " + err[-250:])
        tmp.replace(out_video)
    except BaseException:
        try:
            proc.kill()
        except Exception:
            pass
        tmp.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
    return {"frames": total, "synced_frames": synced, "faces_found": sum(1 for b in raw if b), "fps": fps, "provider": model.provider,
            "encoder": enc}
