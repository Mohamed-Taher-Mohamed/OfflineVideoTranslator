"""Splitting one detected speaker into two. Unit tests use synthetic fingerprints; the opt-in test uses a REAL 4-speaker
recording and the real models (OVT_TEST_SPK_DIR = folder with sherpa-onnx-pyannote-segmentation-3-0/model.onnx, emb.onnx, test.wav)."""
import itertools
import os

import numpy as np
import pytest

from ovt.diarize import split as sp


def blob(center, n, noise, rng):
    v = center + noise * rng.randn(n, len(center))
    return v


def test_two_clearly_different_voices_are_separated_perfectly():
    rng = np.random.RandomState(0)
    a, b = np.zeros(64), np.zeros(64); a[0] = 1; b[1] = 1
    emb = np.vstack([blob(a, 6, 0.15, rng), blob(b, 5, 0.15, rng)])
    truth = np.array([0] * 6 + [1] * 5)
    r = sp.split_embeddings(emb, [2.0] * 11)
    lab = np.array(r.labels)
    assert r.separable and max((lab == truth).mean(), (lab != truth).mean()) == 1.0 and sorted(r.sizes) == [5, 6]


def test_one_voice_is_not_split():
    rng = np.random.RandomState(1)
    a = np.zeros(64); a[0] = 1
    r = sp.split_embeddings(blob(a, 10, 0.25, rng), [2.0] * 10)
    assert not r.separable                                           # the clusterer always makes two groups; the verdict says they are one voice


def test_short_sentences_are_placed_but_do_not_decide_the_clusters():
    rng = np.random.RandomState(2)
    a, b = np.zeros(64), np.zeros(64); a[0] = 1; b[1] = 1
    strong = np.vstack([blob(a, 5, 0.1, rng), blob(b, 5, 0.1, rng)])
    short = np.vstack([blob(a, 2, 0.1, rng), blob(b, 2, 0.1, rng)])              # 4 short ones, true labels 0,0,1,1
    emb = np.vstack([strong, short]); dur = [2.0] * 10 + [0.4] * 4
    r = sp.split_embeddings(emb, dur)
    lab = np.array(r.labels); truth = np.array([0] * 5 + [1] * 5 + [0, 0, 1, 1])
    assert max((lab == truth).mean(), (lab != truth).mean()) == 1.0


def test_two_means_is_deterministic():
    rng = np.random.RandomState(3)
    emb = rng.randn(12, 32)
    assert (sp.two_means(emb)[0] == sp.two_means(emb)[0]).all()


def test_too_few_sentences_are_refused(ff, tmp_path):
    from ovt.errors import OVTError
    with pytest.raises(OVTError, match="at least"):
        sp.split_speaker_in_video(ff, tmp_path / "x.wav", 0, [(0, 1), (2, 3)], tmp_path / "emb.onnx")


@pytest.mark.skipif(not os.environ.get("OVT_TEST_SPK_DIR"), reason="opt-in: set OVT_TEST_SPK_DIR")
def test_real_recording_merged_pairs_split_and_single_speakers_do_not(ff):
    from ovt.diarize.sherpa_backend import SherpaDiarizer
    d = os.environ["OVT_TEST_SPK_DIR"]
    turns = SherpaDiarizer(d + "/sherpa-onnx-pyannote-segmentation-3-0/model.onnx", d + "/emb.onnx", num_speakers=4, threshold=0.8).diarize(d + "/test.wav")
    segs = [(t.start, t.end) for t in turns]
    truth = np.array([t.speaker for t in turns])
    dur = np.array([b - a for a, b in segs])
    emb = sp.embed_segments(ff, d + "/test.wav", 0, segs, d + "/emb.onnx")
    ids, tested = sorted(set(truth.tolist())), 0
    for a, b in itertools.combinations(ids, 2):
        m = (truth == a) | (truth == b)
        if m.sum() < 4:
            continue
        r = sp.split_embeddings(emb[m], dur[m]); lab = np.array(r.labels); t = truth[m]
        assert r.separable and max((lab == (t == a)).mean(), (lab == (t == b)).mean()) >= 0.9, (a, b, r)
        tested += 1
    for s in ids:
        m = truth == s
        if m.sum() >= 4:
            assert not sp.split_embeddings(emb[m], dur[m]).separable, s                       # one real person is NOT split
            tested += 1
    assert tested >= 6
