# PyInstaller spec: one folder containing the GUI exe + a console CLI exe sharing the same libraries.
# Build:  pyinstaller --noconfirm --clean packaging/ovt.spec
import sys
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

datas, binaries, hidden = [], [], []
sys.path.insert(0, SPECPATH)                      # SPECPATH is provided by PyInstaller: the folder of this spec
from spec_helpers import libs_binaries            # noqa: E402
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "av", "tokenizers", "sentencepiece", "sherpa_onnx"):
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hidden += h
# Download / network stack: huggingface_hub (imported by faster_whisper itself) loads its submodules lazily, hf_xet is a native
# extension, httpx2/httpcore2/anyio/truststore are its HTTP stack in hub 2.x: PyInstaller does not see them by itself. Missing ones are skipped.
for pkg in ("huggingface_hub", "hf_xet", "httpx2", "httpcore2", "httpx", "httpcore", "anyio", "h11", "truststore", "certifi", "idna",
            "tqdm", "filelock", "fsspec", "yaml", "packaging", "typing_extensions", "cv2", "tokenizers"):
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hidden += h
    except Exception as _e:                       # not installed in this environment
        print("spec: skipping %s (%s)" % (pkg, _e))
if sys.platform == "win32":                       # Visual C++ runtime: several native packages import it; ship it explicitly
    import os
    _seen = set()
    for _d in (sys.base_prefix, os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")):
        for _n in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "concrt140.dll"):
            _p = os.path.join(_d, _n)
            if _n not in _seen and os.path.exists(_p):
                binaries.append((_p, "."))
                _seen.add(_n)
# delvewheel wheels (Windows) keep their DLLs in '<package>.libs' beside the package: PyInstaller does not collect them
binaries += libs_binaries(["sentencepiece", "ctranslate2", "onnxruntime", "av", "tokenizers", "sherpa_onnx", "faster_whisper", "numpy"])
hidden += ["ovt.gui.main_window", "ovt.gui.pages_preview", "ovt.cli", "ovt.diagnostics", "ovt.diarize.sherpa_backend", "ovt.report", "ovt.netcheck", "ovt.debuglog", "ovt.dubbing.job", "ovt.lipsync.wav2lip", "ovt.lipsync.faces", "ovt.lipsync.audio", "ovt.dubbing.engines.chatterbox_onnx", "ovt.dubbing.engines.multi", "tokenizers", "ovt.gpu", "ovt.separation.mdx", "ovt.diarize.split", "ovt.dubbing.waveform", "ovt.gui.timeline", "ovt.dubbing.render", "ovt.dubbing.mix", "ovt.dubbing.engines.sherpa_tts", "ovt.gui.pages_dubbing",
           "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets"]

excludes = ["torch", "torchaudio", "torchvision", "tensorflow", "stanza", "spacy", "argostranslate",
            "matplotlib", "pandas", "scipy", "IPython", "notebook", "tkinter", "PySide6.QtWebEngineCore",
            "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml"]

common = dict(pathex=[".."], binaries=binaries, datas=datas, hiddenimports=hidden, excludes=excludes, noarchive=False)
a_gui = Analysis(["../OfflineVideoTranslator.py"], **common)
a_cli = Analysis(["cli_entry.py"], **common)
MERGE((a_gui, "OfflineVideoTranslator", "OfflineVideoTranslator"), (a_cli, "ovt-cli", "ovt-cli"))

pyz_gui, pyz_cli = PYZ(a_gui.pure), PYZ(a_cli.pure)
exe_gui = EXE(pyz_gui, a_gui.scripts, [], exclude_binaries=True, name="OfflineVideoTranslator", console=False)
exe_cli = EXE(pyz_cli, a_cli.scripts, [], exclude_binaries=True, name="ovt-cli", console=True)
coll = COLLECT(exe_gui, a_gui.binaries, a_gui.datas, exe_cli, a_cli.binaries, a_cli.datas,
               strip=False, upx=False, name="OfflineVideoTranslator")
