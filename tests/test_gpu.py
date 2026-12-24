"""GPU module: detection parsing, device decision, the pack downloader (fake wheels, fake PyPI), version matching, and the
CPU fallback when CUDA fails at run time. Real hardware is NOT available here: what these tests prove is the logic."""
import io
import json
import zipfile
from pathlib import Path

import pytest

from ovt import gpu
from ovt.errors import ModelIntegrityError, OVTError


def make_wheel(path: Path, files: dict):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def dll_with_version(ver: str) -> bytes:
    """A stand-in DLL whose bytes carry a UTF-16 FileVersion resource string like the real ones."""
    return b"MZ" + b"\0" * 64 + "FileVersion".encode("utf-16le") + b"\0\0\0\0" + ver.encode("utf-16le") + b"\0\0" + b"x" * 50


def test_file_version_reader_handles_real_style_resources(tmp_path):
    p = tmp_path / "cudnn64_9.dll"; p.write_bytes(dll_with_version("9.10.2.21"))
    assert gpu.file_version(p) == "9.10.2.21"
    assert gpu.file_version(tmp_path / "missing.dll") == ""
    (tmp_path / "x.dll").write_bytes(b"MZ no version here"); assert gpu.file_version(tmp_path / "x.dll") == ""


def test_nvidia_smi_output_is_parsed(monkeypatch):
    monkeypatch.setattr(gpu.shutil, "which", lambda n: "/usr/bin/nvidia-smi")
    out = b"NVIDIA GeForce RTX 3060, 12288, 551.86\nNVIDIA T400, 4096, 551.86\n"
    monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0, "stdout": out})())
    g = gpu.nvidia_gpus()
    assert g[0] == {"name": "NVIDIA GeForce RTX 3060", "vram_mb": 12288, "driver": "551.86"} and len(g) == 2
    monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 9, "stdout": b""})())
    assert gpu.nvidia_gpus() == []
    monkeypatch.setattr(gpu.shutil, "which", lambda n: None)
    assert gpu.nvidia_gpus() == []                                    # no driver installed -> no GPUs, no crash


def test_driver_check():
    assert gpu.driver_ok("551.86") and gpu.driver_ok("528.33") and not gpu.driver_ok("472.12") and not gpu.driver_ok("garbage")


def _fake_pack(paths, cudnn="9.10.2.21"):
    d = gpu.cuda_dir(paths); d.mkdir(parents=True, exist_ok=True)
    (d / "cublas64_12.dll").write_bytes(b"MZ1"); (d / "cublasLt64_12.dll").write_bytes(b"MZ2")
    (d / "cudnn64_9.dll").write_bytes(dll_with_version(cudnn))


def test_pack_status_ready_missing_and_version_mismatch(paths, monkeypatch):
    monkeypatch.setattr(gpu, "bundled_cudnn_version", lambda: "9.10.2.21")
    assert gpu.pack_status(paths)["ready"] is False and "cublas64_12.dll" in gpu.pack_status(paths)["missing"]
    _fake_pack(paths)
    assert gpu.pack_status(paths)["ready"] is True
    _fake_pack(paths, cudnn="9.29.0.40")                              # mixing cuDNN versions breaks at run time: must not count as ready
    st = gpu.pack_status(paths)
    assert st["ready"] is False and st["mismatch"] and st["cudnn"] == "9.29.0.40" and st["cudnn_wanted"] == "9.10.2.21"
    monkeypatch.setattr(gpu, "bundled_cudnn_version", lambda: "")       # unknown (not frozen / no DLL): do not block
    assert gpu.pack_status(paths)["ready"] is True


def _fake_pypi(monkeypatch, tmp_path, cudnn_pack_version="9.10.2.21", bad_hash=False):
    wheels = {
        "nvidia-cublas-cu12": ("12.9.2.10", {"nvidia/cublas/bin/cublas64_12.dll": b"MZ-cublas", "nvidia/cublas/bin/cublasLt64_12.dll": b"MZ-lt",
                                              "nvidia/cublas/include/cublas.h": b"header", "nvidia/cublas/lib/x64/cublas.lib": b"lib"}),
        "nvidia-cudnn-cu12": (cudnn_pack_version, {"nvidia/cudnn/bin/cudnn64_9.dll": dll_with_version(cudnn_pack_version),
                                                   "nvidia/cudnn/bin/cudnn_ops64_9.dll": b"MZ-ops"}),
    }
    metas = {}
    for pkg, (ver, files) in wheels.items():
        fn = "%s-%s-py3-none-win_amd64.whl" % (pkg.replace("-", "_"), ver)
        w = make_wheel(tmp_path / "srv" / fn, files) if (tmp_path / "srv").mkdir(exist_ok=True) or True else None
        import hashlib
        sha = hashlib.sha256(w.read_bytes()).hexdigest()
        metas[pkg] = {"releases": {ver: [{"filename": fn, "url": "file://" + str(w), "digests": {"sha256": ("0" * 64) if bad_hash else sha},
                                          "size": w.stat().st_size}],
                                   "9.99.0": [{"filename": "x-linux.whl", "url": "u", "digests": {"sha256": "a"}, "size": 1}]}}
    monkeypatch.setattr(gpu, "_fetch_json", lambda url: metas[url.split("/pypi/")[1].split("/")[0]])

    def fake_download(url, dest, expected_sha256=None, progress=None, cancel=None, **k):
        import hashlib
        data = Path(url[len("file://"):]).read_bytes()
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ModelIntegrityError("checksum mismatch")
        Path(dest).parent.mkdir(parents=True, exist_ok=True); Path(dest).write_bytes(data)
        if progress:
            progress(len(data), len(data))
        return Path(dest)
    monkeypatch.setattr("ovt.downloader.download_file", fake_download)


def test_download_pack_picks_windows_wheels_extracts_only_dlls_and_matches_cudnn(paths, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "bundled_cudnn_version", lambda: "9.10.2.21")
    _fake_pypi(monkeypatch, tmp_path)
    seen = []
    st = gpu.download_cuda_pack(paths, progress=lambda d, t: seen.append((d, t)))
    d = gpu.cuda_dir(paths)
    assert st["ready"] and st["cudnn"] == "9.10.2.21"
    assert sorted(p.name for p in d.glob("*.dll")) == ["cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll", "cudnn_ops64_9.dll"]
    assert not list(d.glob("*.h")) and not list(d.glob("*.lib")) and not list(d.glob("*.part"))       # headers/libs are not extracted
    assert seen and seen[-1][0] == seen[-1][1] and not list(Path(paths.temp).glob("cuda-pack*"))       # progress reaches 100%, temp cleaned
    assert "cudnn" in " ".join(json.loads((d / "VERSIONS.json").read_text()).keys())


def test_download_pack_replaces_an_old_mismatching_pack_without_mixing(paths, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "bundled_cudnn_version", lambda: "9.10.2.21")
    _fake_pack(paths, cudnn="9.29.0.40")
    (gpu.cuda_dir(paths) / "stale_old_lib64_9.dll").write_bytes(b"old")
    _fake_pypi(monkeypatch, tmp_path)
    st = gpu.download_cuda_pack(paths)
    assert st["ready"] and not (gpu.cuda_dir(paths) / "stale_old_lib64_9.dll").exists()


def test_download_pack_with_a_wrong_checksum_is_refused(paths, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "bundled_cudnn_version", lambda: "")
    _fake_pypi(monkeypatch, tmp_path, bad_hash=True)
    with pytest.raises(ModelIntegrityError):
        gpu.download_cuda_pack(paths)
    assert not gpu.pack_status(paths)["ready"]


def test_extraction_never_writes_outside_the_pack_folder(tmp_path):
    w = make_wheel(tmp_path / "evil.whl", {"nvidia/x/bin/../../evil.dll": b"x", "nvidia/x/bin/ok64_12.dll": b"MZ",
                                           "elsewhere/bin/other.dll": b"no", "nvidia/x/lib/not_bin.dll": b"no"})
    dest = tmp_path / "d"; dest.mkdir()
    gpu._extract_dlls(w, dest)
    assert not (tmp_path / "evil.dll").exists()                                   # names are flattened to the file name only
    assert sorted(p.name for p in dest.iterdir()) == ["evil.dll", "ok64_12.dll"]  # and only nvidia/*/bin/*.dll is taken
    assert (dest / "evil.dll").read_bytes() == b"x" and not (dest / "other.dll").exists()


def test_resolve_device_decisions(paths, monkeypatch):
    monkeypatch.setattr(gpu, "bundled_cudnn_version", lambda: "")
    monkeypatch.setattr(gpu, "nvidia_gpus", lambda: [])
    assert gpu.resolve_device("cpu", paths)[0] == "cpu"
    assert gpu.resolve_device("auto", paths) == ("cpu", "no NVIDIA GPU")           # auto never fails
    with pytest.raises(OVTError, match="No NVIDIA"):
        gpu.resolve_device("cuda", paths)
    monkeypatch.setattr(gpu, "nvidia_gpus", lambda: [{"name": "RTX", "vram_mb": 8192, "driver": "472.12"}])
    assert gpu.resolve_device("auto", paths)[1] == "NVIDIA driver too old"
    with pytest.raises(OVTError, match="too old"):
        gpu.resolve_device("cuda", paths)
    monkeypatch.setattr(gpu, "nvidia_gpus", lambda: [{"name": "RTX", "vram_mb": 8192, "driver": "551.86"}])
    assert gpu.resolve_device("auto", paths)[1] == "GPU pack not installed"
    with pytest.raises(OVTError, match="GPU pack"):
        gpu.resolve_device("cuda", paths)
    _fake_pack(paths)
    # Behave like Windows on any OS and decide the DLL-loading question ourselves (the fake pack DLLs are not real libraries;
    # on the real Windows CI they cannot be loaded, which is exactly the 'not loadable' branch below).
    monkeypatch.setattr(gpu, "_IS_WINDOWS", True)
    monkeypatch.setattr(gpu, "_loadable", lambda names: {n: True for n in names})
    assert gpu.resolve_device("auto", paths) == ("cuda", "NVIDIA RTX") and gpu.resolve_device("cuda", paths)[0] == "cuda"
    monkeypatch.setattr(gpu, "_loadable", lambda names: {n: n != "cudnn64_9.dll" for n in names})
    assert gpu.resolve_device("auto", paths) == ("cpu", "GPU libraries not loadable")              # never fails in auto mode
    with pytest.raises(OVTError, match="cudnn64_9.dll"):
        gpu.resolve_device("cuda", paths)                                                          # forced cuda says exactly what is wrong


def test_cuda_failure_classifier():
    assert gpu.is_cuda_failure(RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"))
    assert gpu.is_cuda_failure(RuntimeError("CUDA failed with error out of memory"))
    assert not gpu.is_cuda_failure(ValueError("unsupported audio format"))


def test_whisper_backend_falls_back_to_cpu_once_when_cuda_fails(monkeypatch, tmp_path):
    """No real model needed: the backend's own load/transcribe retry logic is driven with a stand-in faster_whisper."""
    import sys
    import types
    from ovt.asr import faster_whisper_backend as fwb
    builds = []

    class Boom(RuntimeError):
        pass

    class FakeModel:
        def __init__(self, path, device, compute_type, cpu_threads, local_files_only):
            builds.append((device, compute_type))
            self.device = device

        def transcribe(self, audio, **kw):
            if self.device == "cuda":
                raise Boom("Library cublas64_12.dll is not found")
            seg = types.SimpleNamespace(start=0.0, end=1.0, text=" hello ", avg_logprob=-0.1, no_speech_prob=0.01, words=None)
            return iter([seg]), types.SimpleNamespace(language="en", language_probability=0.9)
    sys.modules["faster_whisper"] = types.SimpleNamespace(WhisperModel=FakeModel)
    monkeypatch.setattr(fwb, "read_wav_float32", lambda p: [0.0])
    try:
        b = fwb.FasterWhisperBackend(str(tmp_path), device="cuda", compute_type="auto")
        lang, prob, segs = b.transcribe("x.wav")
    finally:
        del sys.modules["faster_whisper"]
    assert builds == [("cuda", "float16"), ("cpu", "int8")]                       # tried the GPU, then rebuilt on the CPU
    assert segs[0].text == "hello" and b.device == "cpu" and "continued on the CPU" in b.fallback_note
