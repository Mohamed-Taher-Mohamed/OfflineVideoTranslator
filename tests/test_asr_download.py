"""Whisper model download through the program's own downloader (replaces huggingface_hub.snapshot_download)."""
from pathlib import Path

import pytest

from ovt import downloader, netguard
from ovt.errors import OfflineViolation, OVTError
from ovt.models import ASR_CATALOG, ModelManager


def listing(names, lfs=("model.bin",), size=100):
    return {"siblings": [{"rfilename": n, "size": size, **({"lfs": {"sha256": "ab" * 32, "size": size}} if n in lfs else {})} for n in names]}


FULL = ["config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "vocabulary.txt", "README.md", ".gitattributes",
        "onnx/extra.bin"]


def test_plan_takes_exactly_the_files_faster_whisper_needs():
    plan = downloader.plan_asr_download(listing(FULL))
    assert sorted(p[0] for p in plan) == ["config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "vocabulary.txt"]
    by = {p[0]: p for p in plan}
    assert by["model.bin"][2] == "ab" * 32 and by["config.json"][2] is None                     # big files are checksum-verified, tiny ones are not LFS
    with pytest.raises(OVTError, match="expected files"):
        downloader.plan_asr_download(listing(["config.json", "README.md"]))
    with pytest.raises(OVTError):
        downloader.plan_asr_download({"siblings": []})


def test_download_installs_the_model_verifies_checksums_and_cleans_up(paths, monkeypatch):
    monkeypatch.setattr(downloader, "_hf_json", lambda url: (calls.append(url) or listing(FULL)))
    calls, got, prog = [], [], []

    def fake(url, dest, expected_sha256=None, progress=None, cancel=None, **k):
        got.append((url.split("/resolve/main/")[1], expected_sha256))
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(b"x" * 100)
        if progress:
            progress(100, 100)
        return dest
    monkeypatch.setattr(downloader, "download_file", fake)
    mm = ModelManager(paths)
    key = next(iter(ASR_CATALOG))
    m = mm.download_asr(key, allow_network=True, progress=lambda d, t: prog.append((d, t)))
    assert m["id"] == key and mm.list("asr")[0]["id"] == key and mm.verify("asr", key) == []
    assert calls == ["https://huggingface.co/api/models/%s?blobs=true" % ASR_CATALOG[key]["repo"]]
    assert dict(got)["model.bin"] == "ab" * 32 and len(got) == 6                                # one request per needed file, not for README
    assert prog[-1] == (600, 600) and all(t == 600 for _d, t in prog)                           # cumulative progress over the whole model
    assert not list(Path(paths.temp).glob("dl-*"))                                               # temporary folder removed


def test_a_failed_file_leaves_nothing_installed(paths, monkeypatch):
    monkeypatch.setattr(downloader, "_hf_json", lambda url: listing(FULL))

    def fake(url, dest, **k):
        if url.endswith("model.bin"):
            raise OVTError("Download failed (HTTP 403) for " + url)
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(b"x")
        return dest
    monkeypatch.setattr(downloader, "download_file", fake)
    mm = ModelManager(paths)
    with pytest.raises(OVTError, match="HTTP 403"):
        mm.download_asr(next(iter(ASR_CATALOG)), allow_network=True)
    assert mm.list("asr") == [] and not list(Path(paths.temp).glob("dl-*"))


def test_offline_mode_still_blocks_it_unless_the_user_approves(paths, monkeypatch):
    mm = ModelManager(paths)
    netguard.enable_offline(paths.logs / "network.log")
    try:
        with pytest.raises(OfflineViolation):
            mm.download_asr(next(iter(ASR_CATALOG)))
        with pytest.raises(OVTError, match="unknown catalog model"):
            mm.download_asr("no-such-model", allow_network=True)
        # approved: the online window opens only for the listing + files, and closes again
        monkeypatch.setattr(downloader, "_hf_json", lambda url: (_ for _ in ()).throw(OVTError("stop here")) if netguard.is_offline() else listing(FULL))
        monkeypatch.setattr(downloader, "download_file", lambda url, dest, **k: (dest.parent.mkdir(parents=True, exist_ok=True), dest.write_bytes(b"x"), dest)[2])
        mm.download_asr(next(iter(ASR_CATALOG)), allow_network=True)
        assert netguard.is_offline()
    finally:
        netguard.disable_offline()
