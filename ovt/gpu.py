"""GPU support: detection, the NVIDIA runtime pack (downloaded from inside the program), and a safe device choice.

What runs where
  * Whisper (speech->text) and the translation model use CTranslate2: NVIDIA/CUDA only. They need cuBLAS 12 and cuDNN 9
    DLLs, which are NOT bundled (about 1.2 GB). 'Download GPU pack' fetches NVIDIA's official wheels from PyPI (checksum
    verified), extracts only the DLLs into <program folder>/libs/cuda and registers that folder. Nothing is downloaded
    without the user's approval.
  * Dialogue separation uses onnxruntime: with the DirectML build it runs on ANY GPU (NVIDIA/AMD/Intel) without the pack.
  * Arabic voices (sherpa-onnx CPU wheel) stay on the CPU.
Whatever happens, the program falls back to the CPU: a missing driver/DLL never stops a job."""
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import netguard
from .errors import ModelIntegrityError, OVTError

CUDA_PACKAGES = ("nvidia-cublas-cu12", "nvidia-cudnn-cu12")
CUDA_REQUIRED = ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll")
MIN_DRIVER = (528, 33)                           # NVIDIA driver needed for CUDA 12 on Windows (minor-version compatibility)
_IS_WINDOWS = sys.platform == "win32"
_NO_WINDOW = {"creationflags": 0x08000000} if _IS_WINDOWS else {}


def _loadable(names) -> Dict[str, bool]:
    """name -> can Windows actually load this DLL (always True elsewhere). A separate function so tests can cover both outcomes."""
    from .winlibs import probe_dlls
    return probe_dlls(list(names))


def file_version(path) -> str:
    """FileVersion string of a Windows DLL (read from its version resource; no extra libraries). '' if not found."""
    import re
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    i = data.find("FileVersion".encode("utf-16le"))
    if i < 0:
        return ""
    m = re.search(rb"((?:\d\x00)+(?:\.\x00(?:\d\x00)+){3})", data[i:i + 200])
    return m.group(1).decode("utf-16le") if m else ""


def bundled_cudnn_version() -> str:
    """cuDNN version of the dispatcher DLL that the INSTALLED ctranslate2 ships. cuDNN 9 needs its sub-libraries to be the
    same version, so the pack must match this one (a mismatch gives CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH)."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("ctranslate2")
        base = Path(spec.origin).parent if spec and spec.origin else None
    except Exception:
        base = None
    if base is None and getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", ".")) / "ctranslate2"
    return file_version(base / "cudnn64_9.dll") if base and (base / "cudnn64_9.dll").is_file() else ""


def cuda_dir(paths) -> Path:
    return Path(paths.home) / "libs" / "cuda"


# ---- detection ----
def nvidia_gpus() -> List[Dict]:
    """[{name, vram_mb, driver}] from nvidia-smi (installed with the NVIDIA driver). Empty list = no NVIDIA GPU/driver."""
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        for c in (r"C:\Windows\System32\nvidia-smi.exe", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
            if os.path.isfile(c):
                exe = c
                break
    if not exe:
        return []
    try:
        r = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                           capture_output=True, timeout=15, stdin=subprocess.DEVNULL, **_NO_WINDOW)
    except Exception:
        return []
    out = []
    if r.returncode == 0:
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[1].replace(".", "").isdigit():
                out.append({"name": parts[0], "vram_mb": int(float(parts[1])), "driver": parts[2]})
    return out


def driver_ok(driver: str) -> bool:
    try:
        nums = tuple(int(x) for x in driver.split(".")[:2])
    except ValueError:
        return False
    return nums >= MIN_DRIVER


def onnx_providers() -> List[str]:
    try:
        import onnxruntime as ort
        return ort.get_available_providers()
    except Exception:
        return []


def describe(paths) -> Dict:
    g = nvidia_gpus()
    st = pack_status(paths)
    return {"gpus": g, "driver_ok": bool(g) and driver_ok(g[0]["driver"]), "pack_ready": st["ready"], "pack_missing": st["missing"],
            "onnx_providers": onnx_providers()}


# ---- the CUDA pack ----
def pack_status(paths) -> Dict:
    d = cuda_dir(paths)
    have = {f.name.lower() for f in d.glob("*.dll")} if d.is_dir() else set()
    missing = [n for n in CUDA_REQUIRED if n.lower() not in have]
    size = sum(f.stat().st_size for f in d.glob("*.dll")) if d.is_dir() else 0
    have_v, want_v = (file_version(d / "cudnn64_9.dll") if not missing else ""), bundled_cudnn_version()
    mismatch = bool(want_v and have_v and have_v != want_v)
    return {"ready": not missing and not mismatch, "missing": missing, "size_bytes": size, "dir": str(d),
            "cudnn": have_v, "cudnn_wanted": want_v, "mismatch": mismatch}


def activate(paths) -> bool:
    """Make the pack's DLLs loadable (call BEFORE ctranslate2/onnxruntime are first used). True if the pack is present."""
    if not pack_status(paths)["ready"]:
        return False
    d = str(cuda_dir(paths))
    if sys.platform == "win32":
        try:
            os.add_dll_directory(d)
        except (OSError, AttributeError):
            pass
    if d not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    return True


def _vkey(v: str):
    return tuple(int(p) if p.isdigit() else 0 for p in v.replace("-", ".").split("."))


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "OfflineVideoTranslator"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def newest_windows_wheel(pkg: str, prefer: str = "") -> Dict:
    """The win_amd64 wheel of `pkg` on PyPI: exactly version `prefer` when given and available, else the newest
    non-yanked one (not every release has a Windows build)."""
    meta = _fetch_json("https://pypi.org/pypi/%s/json" % pkg)
    best = None
    for ver, files in meta.get("releases", {}).items():
        for f in files:
            if f["filename"].endswith("win_amd64.whl") and not f.get("yanked"):
                cand = {"version": ver, "url": f["url"], "filename": f["filename"], "sha256": f["digests"]["sha256"], "size": f["size"]}
                if prefer and ver == prefer:
                    return cand
                if best is None or _vkey(ver) > _vkey(best["version"]):
                    best = cand
    if best is None:
        raise OVTError("PyPI has no Windows build of %s." % pkg)
    return best


def download_cuda_pack(paths, progress: Optional[Callable] = None, cancel=None) -> Dict:
    from .downloader import download_file
    from .fsutil import ensure_free_space
    dest = cuda_dir(paths)
    dest.mkdir(parents=True, exist_ok=True)
    tmp = Path(paths.temp) / "cuda-pack"
    tmp.mkdir(parents=True, exist_ok=True)
    with netguard.temporarily_online("download the GPU pack (NVIDIA cuBLAS + cuDNN from PyPI)"):
        want_cudnn = bundled_cudnn_version()
        wheels = [newest_windows_wheel(p, prefer=want_cudnn if "cudnn" in p else "") for p in CUDA_PACKAGES]
        for old in dest.glob("*.dll"):                       # never mix versions: start from an empty folder
            old.unlink(missing_ok=True)
        ensure_free_space(tmp, int(sum(w["size"] for w in wheels) * 2.6), "the GPU pack")
        done_bytes = 0
        total = sum(w["size"] for w in wheels)
        try:
            for w in wheels:
                f = download_file(w["url"], tmp / w["filename"], expected_sha256=w["sha256"],
                                  progress=(lambda d, t, base=done_bytes: progress(base + d, total)) if progress else None, cancel=cancel)
                done_bytes += w["size"]
                _extract_dlls(f, dest)
                Path(f).unlink(missing_ok=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    st = pack_status(paths)
    if not st["ready"]:
        raise ModelIntegrityError("The GPU pack is not usable after extraction (missing: %s; cuDNN %s, wanted %s)."
                                  % (", ".join(st["missing"]) or "none", st["cudnn"], st["cudnn_wanted"]))
    (dest / "VERSIONS.json").write_text(json.dumps({w["filename"]: w["sha256"] for w in wheels}, indent=1), encoding="utf-8")
    activate(paths)
    return st


def _extract_dlls(wheel, dest: Path) -> int:
    """Only `nvidia/<lib>/bin/*.dll`, flat into dest; refuses odd names."""
    n = 0
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            parts = info.filename.replace("\\", "/").split("/")
            if len(parts) >= 4 and parts[0] == "nvidia" and parts[2] == "bin" and parts[-1].lower().endswith(".dll"):
                name = parts[-1]
                if "/" in name or ".." in name or not name.replace("_", "").replace(".", "").isalnum():
                    raise ModelIntegrityError("Unexpected file name in the wheel: %s" % info.filename)
                tmp = dest / (name + ".part")
                with z.open(info) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                tmp.replace(dest / name)
                n += 1
    return n


def remove_cuda_pack(paths) -> None:
    shutil.rmtree(cuda_dir(paths), ignore_errors=True)


def is_cuda_failure(exc: BaseException) -> bool:
    """Did this error come from the GPU side (missing/mismatched CUDA library, out of memory, driver)? Then the job is
    retried once on the CPU instead of failing."""
    t = str(exc).lower()
    return any(k in t for k in ("cublas", "cudnn", "cuda", "cudart", "out of memory", "no kernel image", "nvrtc", "device-side"))


# ---- the device decision ----
def resolve_device(setting: str, paths) -> Tuple[str, str]:
    """(device, reason). device is 'cuda' or 'cpu'. 'auto' never fails: it uses CUDA only when everything is in place."""
    setting = (setting or "auto").lower()
    if setting == "cpu":
        return "cpu", "CPU chosen"
    gpus = nvidia_gpus()
    if not gpus:
        if setting == "cuda":
            raise OVTError("No NVIDIA GPU/driver was found, so CUDA cannot be used. Choose 'auto' or 'cpu' in Settings.")
        return "cpu", "no NVIDIA GPU"
    if not driver_ok(gpus[0]["driver"]):
        if setting == "cuda":
            raise OVTError("The NVIDIA driver %s is too old for CUDA 12 (needs %d.%d or newer). Update the driver." % ((gpus[0]["driver"],) + MIN_DRIVER))
        return "cpu", "NVIDIA driver too old"
    if not activate(paths):
        if setting == "cuda":
            raise OVTError("The GPU pack (NVIDIA cuBLAS/cuDNN) is not installed. Settings -> 'Download GPU pack'.")
        return "cpu", "GPU pack not installed"
    if _IS_WINDOWS:
        bad = [n for n, ok in _loadable(CUDA_REQUIRED).items() if not ok]
        if bad:
            if setting == "cuda":
                raise OVTError("These GPU libraries cannot be loaded: %s. Re-download the GPU pack." % ", ".join(bad))
            return "cpu", "GPU libraries not loadable"
    return "cuda", "NVIDIA %s" % gpus[0]["name"]
