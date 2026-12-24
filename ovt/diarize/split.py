"""Split ONE detected speaker into two when the diarizer merged two different people.

Method: a voice fingerprint (speaker embedding, the same model family the diarizer uses) of every sentence of that
speaker, then 2-means clustering on the unit sphere (cosine). Short sentences give unreliable fingerprints: they are not
used to decide the clusters, they are only assigned to the nearest cluster afterwards.

It is a PROPOSAL: the program applies it, the user can undo it with 'merge speakers'. When the voices are not clearly
different (`separable` False) nothing should be split."""
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import MediaError, OVTError

MIN_RELIABLE_S = 1.0
MIN_CUES = 4
# Decision thresholds, calibrated on ONE recording with the 3D-Speaker ERes2Net model (6 merged real pairs: margin 0.62-0.93,
# centroid cosine <= 0.22; 2 single real speakers: margin 0.26-0.34, cosine 0.59-0.72). Small sample: other embedding models or
# noisy audio may need other values, so a refusal is only advice and the GUI lets the user split anyway.
MIN_MARGIN = 0.45
MAX_CENTROID_COSINE = 0.40


@dataclass
class SplitResult:
    labels: List[int]             # 0 / 1 per input cue
    separable: bool
    centroid_cosine: float        # similarity of the two centroids (lower = more different)
    sizes: Tuple[int, int]
    margin: float = 0.0           # mean(similarity to own centroid - similarity to the other centroid)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def two_means(emb: np.ndarray, seed: int = 0, restarts: int = 8, iters: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Spherical 2-means. Returns (labels, centroids). Deterministic for a given seed."""
    x = _unit(emb.astype(np.float64))
    rng = np.random.RandomState(seed)
    best = None
    for _ in range(restarts):
        i = rng.randint(len(x))
        d = 1 - x @ x[i]                                        # farthest-point start (k-means++ for k=2, greedy)
        j = int(np.argmax(d + 1e-9 * rng.rand(len(x))))
        c = np.stack([x[i], x[j]])
        lab = np.zeros(len(x), int)
        for _ in range(iters):
            new = np.argmax(x @ c.T, axis=1)
            if (new == lab).all() and _ > 0:
                break
            lab = new
            for k in (0, 1):
                if (lab == k).any():
                    c[k] = _unit(x[lab == k].mean(axis=0))
        inertia = float((1 - (x * c[lab]).sum(axis=1)).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab.copy(), c.copy())
    return best[1], best[2]


def split_embeddings(emb: np.ndarray, durations: Sequence[float]) -> SplitResult:
    """Cluster by the reliable (long enough) sentences, then place the short ones."""
    emb = np.asarray(emb, dtype=np.float64)
    dur = np.asarray(durations, dtype=float)
    strong = dur >= MIN_RELIABLE_S
    if strong.sum() < MIN_CUES:                                  # too little reliable material: use everything
        strong = np.ones(len(emb), bool)
    lab_s, cen = two_means(emb[strong])
    cos = float(cen[0] @ cen[1])
    labels = np.argmax(_unit(emb) @ cen.T, axis=1)
    labels[np.where(strong)[0]] = lab_s
    sizes = (int((labels == 0).sum()), int((labels == 1).sum()))
    x = _unit(emb)
    own, other = (x * cen[labels]).sum(axis=1), (x * cen[1 - labels]).sum(axis=1)
    margin = float((own - other).mean())
    separable = cos < MAX_CENTROID_COSINE and margin >= MIN_MARGIN and min(sizes) >= 1
    return SplitResult([int(v) for v in labels], bool(separable), cos, sizes, margin)


def embed_segments(ff, video, audio_index: int, segments: Sequence[Tuple[float, float]], embedding_model,
                   threads: int = 2, progress: Optional[Callable] = None) -> np.ndarray:
    """One fingerprint per (start, end) of the ORIGINAL audio."""
    import tempfile
    import sherpa_onnx
    from ..pathutil import ascii_path
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=ascii_path(embedding_model), num_threads=threads)
    if not cfg.validate():
        raise OVTError("The speaker model could not be loaded (damaged or incompatible).")
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    out = []
    tmp = Path(tempfile.mkdtemp(prefix="ovt_spk_"))
    try:
        for i, (a, b) in enumerate(segments):
            wav = tmp / ("s%d.wav" % i)
            ff.extract_wav(video, audio_index, max(0.0, a), max(0.3, b - a), wav)
            with wave.open(str(wav)) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
                sr = w.getframerate()
            st = ex.create_stream()
            st.accept_waveform(sample_rate=sr, waveform=x)
            st.input_finished()
            out.append(np.array(ex.compute(st), dtype=np.float64) if ex.is_ready(st) else np.zeros(ex.dim))
            wav.unlink(missing_ok=True)
            if progress:
                progress(i + 1, len(segments), "Fingerprinting")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return np.stack(out) if out else np.zeros((0, 1))


def split_speaker_in_video(ff, video, audio_index: int, segments, embedding_model, progress=None) -> SplitResult:
    if len(segments) < MIN_CUES:
        raise OVTError("This speaker has only %d sentences; at least %d are needed to tell two voices apart." % (len(segments), MIN_CUES))
    emb = embed_segments(ff, video, audio_index, segments, embedding_model, progress=progress)
    return split_embeddings(emb, [b - a for a, b in segments])
