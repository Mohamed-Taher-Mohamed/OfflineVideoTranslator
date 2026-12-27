"""Explicit model downloads (never called implicitly). Resumable, size-checked, cancellable.
Network access is only opened inside `netguard.temporarily_online(...)`, so offline mode is restored
afterwards no matter what happens."""
import http.client
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

from . import debuglog, netguard
from .errors import CancelledError, ModelIntegrityError, OVTError
from .models import sha256_file
from .pinned_hashes import PINNED_SHA256

ARGOS_INDEX_URL = "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"
UA = {"User-Agent": "OfflineVideoTranslator/0.1"}
_log = debuglog.get("download")


def _open(url, start=0, timeout=30):
    req = urllib.request.Request(url, headers=dict(UA, **({"Range": "bytes=%d-" % start} if start else {})))
    return urllib.request.urlopen(req, timeout=timeout)


def download_file(url: str, dest, expected_sha256: Optional[str] = None,
                  progress: Optional[Callable[[int, int], None]] = None,
                  cancel: Optional[threading.Event] = None, chunk: int = 1 << 20) -> Path:
    dest = Path(dest)
    expected_sha256 = expected_sha256 or PINNED_SHA256.get(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    _log.info("GET %s -> %s (resume from %d bytes, offline-guard=%s)", url, dest, have, netguard.is_offline())
    try:
        resp = _open(url, have)
        _log.info("  HTTP %s final-url=%s length=%s type=%s", resp.status, resp.geturl(), resp.headers.get("Content-Length"), resp.headers.get("Content-Type"))
    except urllib.error.HTTPError as e:
        _log.error("  HTTP error %s for %s (final %s)", e.code, url, getattr(e, "url", ""))
        if e.code == 416 and have:                        # nothing left to fetch: .part already complete
            resp = None
        else:
            raise OVTError("Download failed (HTTP %d) for %s" % (e.code, url)) from e
    except OSError as e:
        debuglog.failure("download", e)
        raise OVTError("Download failed (%s: %s). Check the connection and run it again: a partial download is resumed." % (type(e).__name__, e)) from e
    total = have
    if resp is not None:
        with resp:
            length = int(resp.headers.get("Content-Length") or 0)
            if resp.status == 206:
                total = have + length
            else:                                         # server ignored Range: start over
                have, total = 0, length
            mode = "ab" if resp.status == 206 else "wb"
            done = have
            with open(part, mode) as f:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise CancelledError("Download cancelled (partial file kept for resume).")
                    try:
                        b = resp.read(chunk)
                    except (OSError, http.client.HTTPException) as e:     # reset/abort/timeout mid-transfer
                        raise OVTError("Download interrupted (%s). Run it again to resume from %d bytes." % (e, done)) from e
                    if not b:
                        break
                    f.write(b)
                    done += len(b)
                    if progress:
                        progress(done, total)
            if total and done != total:
                raise OVTError("Download incomplete (%d of %d bytes); run it again to resume." % (done, total))
    if expected_sha256 and sha256_file(part) != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise ModelIntegrityError("Checksum mismatch after download; the partial file was removed.")
    part.replace(dest)
    _log.info("  saved %s (%d bytes)", dest, dest.stat().st_size)
    return dest


def list_argos_packages(index_url: str = ARGOS_INDEX_URL) -> List[dict]:
    with netguard.temporarily_online("fetch Argos package index"):
        with _open(index_url) as r:
            data = json.loads(r.read().decode("utf-8"))
    return [{"from": p["from_code"], "to": p["to_code"], "from_name": p.get("from_name", ""),
             "to_name": p.get("to_name", ""), "url": next((l for l in p["links"] if l.startswith("http")), ""),
             "version": str(p.get("package_version", ""))} for p in data]


def argos_route(index: List[dict], src: str, tgt: str = "ar") -> List[dict]:
    """Packages needed to go src -> tgt: direct, else via English. Empty list = impossible with Argos."""
    by = {(p["from"], p["to"]): p for p in index}
    if (src, tgt) in by:
        return [by[(src, tgt)]]
    if (src, "en") in by and ("en", tgt) in by:
        return [by[(src, "en")], by[("en", tgt)]]
    return []


def download_argos(paths, models, src: str, tgt: str = "ar", index=None, progress=None, cancel=None) -> List[dict]:
    """Download + import every package needed for src->tgt. Returns the imported manifests."""
    index = index if index is not None else list_argos_packages()
    route = argos_route(index, src, tgt)
    if not route:
        raise OVTError("Argos has no package chain from '%s' to '%s'." % (src, tgt))
    out = []
    for p in route:
        mid = "argos-%s-%s" % (p["from"], p["to"])
        if any(m["id"] == mid for m in models.list("mt")):
            continue
        tmp = paths.temp / (mid + ".argosmodel")
        with netguard.temporarily_online("download " + p["url"]):
            download_file(p["url"], tmp, progress=progress, cancel=cancel)
        out.append(models.import_model("mt", tmp, mid, license="see package metadata (Argos Open Tech)", source=p["url"]))
        tmp.unlink(missing_ok=True)
    return out


# ---- speaker (diarization) models: pyannote segmentation + a speaker-embedding model, from the sherpa-onnx releases ----
SPK_BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SPK_SEGMENTATION = "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
SPK_EMBEDDINGS = {
    "titanet-small": {"file": "speaker-recongition-models/nemo_en_titanet_small.onnx", "approx_mb": 38,
                      "desc": "NeMo TitaNet small (English voices) - the default, stable on a 2-speaker test clip"},
    "campplus-en": {"file": "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", "approx_mb": 28,
                    "desc": "3D-Speaker CAM++ (English voices) - smaller, less stable in my test"},
}      # tag 'speaker-recongition-models' is spelled that way in the upstream release


def _extract_segmentation(archive: Path, dest: Path) -> None:
    """Write model.onnx from the tar.bz2 to `dest` WITHOUT extracting anything else (no path traversal possible)."""
    import tarfile
    with tarfile.open(archive, "r:bz2") as tf:
        member = next((m for m in tf.getmembers() if m.isfile() and Path(m.name).name == "model.onnx"), None)
        if member is None:
            raise ModelIntegrityError("The segmentation archive does not contain model.onnx")
        data = tf.extractfile(member).read()
    dest.write_bytes(data)


def download_speaker_package(paths, models, key: str = "titanet-small", progress=None, cancel=None) -> dict:
    if key not in SPK_EMBEDDINGS:
        raise OVTError("unknown speaker model: %s (known: %s)" % (key, ", ".join(SPK_EMBEDDINGS)))
    import shutil
    tmp = paths.temp / ("spk-" + key)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        emb = SPK_EMBEDDINGS[key]
        with netguard.temporarily_online("download speaker models (" + key + ")"):
            arc = download_file("%s/%s" % (SPK_BASE_URL, SPK_SEGMENTATION), tmp / "seg.tar.bz2", progress=progress, cancel=cancel)
            download_file("%s/%s" % (SPK_BASE_URL, emb["file"]), tmp / "embedding.onnx", progress=progress, cancel=cancel)
        _extract_segmentation(arc, tmp / "segmentation.onnx")
        (tmp / "seg.tar.bz2").unlink()
        return models.import_model("spk", tmp, "spk-" + key, license="see sherpa-onnx / model cards",
                                   source="%s/%s" % (SPK_BASE_URL, emb["file"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- Arabic voices (text-to-speech) from the sherpa-onnx releases ----
TTS_BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
# Measured on 3 Arabic sentences by TTS -> Whisper-small -> word similarity (a rough proxy, not a listening test).
TTS_CATALOG = {
    "nabra-ar": {"file": "nabra-82m-arabic-int8.tar.bz2", "approx_mb": 83, "license": "see model card (check before commercial use)",
                 "desc": "Nabra-82M: Modern Standard Arabic (Fusha), the clearest voice in my test (similarity 0.69). Slower than real time on a weak CPU. Gives 3 voices: base / deeper / higher."},
    "piper-sa-miro": {"file": "vits-piper-ar_JO-SA_miro-high.tar.bz2", "approx_mb": 67, "license": "CC BY-NC-SA 4.0 (NON-commercial)",
                      "desc": "Piper 'miro' (Saudi, high). Fast (about 4x real time) but trained on diacritised text: weaker on plain text (0.55)."},
    "piper-sa-dii": {"file": "vits-piper-ar_JO-SA_dii-high.tar.bz2", "approx_mb": 67, "license": "CC BY-NC-SA 4.0 (NON-commercial)",
                     "desc": "Piper 'dii' (Saudi, high). Fast; weaker on plain text (0.46)."},
    "piper-kareem": {"file": "vits-piper-ar_JO-kareem-medium.tar.bz2", "approx_mb": 67, "license": "UNCLEAR (dataset licence not published)",
                     "desc": "Piper 'kareem' (Jordan, medium). Fast; weaker on plain text (0.43)."},
}


def _safe_extract_tar(archive: Path, dest: Path) -> Path:
    """Extract a .tar.bz2 refusing absolute paths, '..', links and devices (a hostile archive cannot escape `dest`).
    Returns the single top-level folder."""
    import tarfile
    dest = Path(dest).resolve()
    with tarfile.open(archive, "r:bz2") as tf:
        for m in tf.getmembers():
            target = (dest / m.name).resolve()
            if m.issym() or m.islnk() or m.isdev() or not str(target).startswith(str(dest)):
                raise ModelIntegrityError("Unsafe entry in the archive: %s" % m.name)
        try:
            tf.extractall(dest, filter="data")          # Python 3.12+ (the default becomes mandatory in 3.14)
        except TypeError:
            tf.extractall(dest)
    tops = [d for d in dest.iterdir() if d.is_dir()]
    if len(tops) != 1:
        raise ModelIntegrityError("Unexpected archive layout (expected one folder)")
    return tops[0]


def download_tts_voice(paths, models, key: str = "nabra-ar", progress=None, cancel=None) -> dict:
    if key not in TTS_CATALOG:
        raise OVTError("unknown voice: %s (known: %s)" % (key, ", ".join(TTS_CATALOG)))
    import shutil
    info = TTS_CATALOG[key]
    tmp = paths.temp / ("tts-" + key)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        url = "%s/%s" % (TTS_BASE_URL, info["file"])
        with netguard.temporarily_online("download voice (" + key + ")"):
            arc = download_file(url, tmp / "pack.tar.bz2", progress=progress, cancel=cancel)
        folder = _safe_extract_tar(arc, tmp / "x")
        return models.import_model("tts", folder, key, name=key, license=info["license"], source=url, languages=["ar"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- dialogue / music separation models (UVR MDX-Net, ONNX) ----
SEP_CATALOG = {
    "mdx-inst-hq3": {"url": "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_3.onnx",
                     "approx_mb": 64, "license": "UVR weights: none stated (code MIT) - fine for personal use, check before selling",
                     "desc": "UVR-MDX-NET Inst HQ 3: removes the voices and keeps music + effects. Trained on music; "
                             "measured here: speech-only passages drop by 23 dB, music-only passages are kept."},
}


def download_sep_model(paths, models, key: str = "mdx-inst-hq3", progress=None, cancel=None) -> dict:
    if key not in SEP_CATALOG:
        raise OVTError("unknown separation model: %s (known: %s)" % (key, ", ".join(SEP_CATALOG)))
    import shutil
    info = SEP_CATALOG[key]
    tmp = paths.temp / ("sep-" + key)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with netguard.temporarily_online("download separation model (" + key + ")"):
            f = download_file(info["url"], tmp / "model.onnx", progress=progress, cancel=cancel)
        return models.import_model("sep", f, key, name=key, license=info["license"], source=info["url"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- Chatterbox Multilingual (ONNX) from Hugging Face ----
CHATTERBOX_REPO = "onnx-community/chatterbox-multilingual-ONNX"
CHATTERBOX_PARTS = ("speech_encoder", "embed_tokens", "language_model", "conditional_decoder")
# quantised variants (smaller/faster, some quality loss) are preferred in this order for variant="small"
CHATTERBOX_SMALL_SUFFIXES = ("_q4f16", "_q4", "_int8", "_quantized", "_fp16")


def _hf_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "OfflineVideoTranslator"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def plan_chatterbox_download(listing: dict, variant: str = "full") -> dict:
    """From the repo's file listing (API with ?blobs=true) choose the files. Names are DISCOVERED: a variant is usable only if
    all four models exist with the same suffix. Returns {suffix, files: [(path, size, sha256|None)], total}."""
    files = {f["rfilename"]: f for f in listing.get("siblings", [])}

    def has(suffix):
        return all(("onnx/%s%s.onnx" % (p, suffix)) in files for p in CHATTERBOX_PARTS)
    suffix = None
    if variant == "small":
        suffix = next((x for x in CHATTERBOX_SMALL_SUFFIXES if has(x)), None)
    if suffix is None:
        if not has(""):
            raise OVTError("The Chatterbox repository layout is not what this program expects (no complete full-precision model set).")
        suffix = ""
    chosen = []
    for p in CHATTERBOX_PARTS:
        for ext in (".onnx", ".onnx_data"):
            name = "onnx/%s%s%s" % (p, suffix, ext)
            if name in files:
                chosen.append(name)
    for extra in ("tokenizer.json", "default_voice.wav"):
        if extra in files:
            chosen.append(extra)
    if "tokenizer.json" not in files:
        raise OVTError("The Chatterbox repository has no tokenizer.json.")
    out = [(n, int(files[n].get("size") or (files[n].get("lfs") or {}).get("size") or 0), (files[n].get("lfs") or {}).get("sha256")) for n in chosen]
    return {"suffix": suffix, "files": out, "total": sum(o[1] for o in out)}


def download_chatterbox(paths, models, variant: str = "full", progress=None, cancel=None) -> dict:
    import shutil
    from .fsutil import ensure_free_space
    tmp = paths.temp / "chatterbox"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "pack").mkdir(parents=True)
    try:
        with netguard.temporarily_online("download Chatterbox (Hugging Face)"):
            plan = plan_chatterbox_download(_hf_json("https://huggingface.co/api/models/%s?blobs=true" % CHATTERBOX_REPO), variant)
            ensure_free_space(tmp, int(plan["total"] * 2.2) + 200 * 2**20, "Chatterbox")
            done = 0
            for name, size, sha in plan["files"]:
                dest = tmp / "pack" / name
                download_file("https://huggingface.co/%s/resolve/main/%s" % (CHATTERBOX_REPO, name), dest, expected_sha256=sha,
                              progress=(lambda d, t, base=done: progress(base + d, plan["total"])) if progress else None, cancel=cancel)
                done += size
        (tmp / "pack" / "chatterbox.json").write_text(json.dumps({"suffix": plan["suffix"], "variant": variant}), encoding="utf-8")
        return models.import_model("tts", tmp / "pack", "chatterbox-ar", name="Chatterbox", license="MIT (Resemble AI)",
                                   source="huggingface.co/" + CHATTERBOX_REPO, languages=["ar"], move=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- lip-sync model (Wav2Lip, ONNX) from Hugging Face ----
LIP_CATALOG = {
    "wav2lip-gan": {"repo": "bluefoxcreation/Wav2lip-Onnx", "file": "wav2lip_gan.onnx",
                    "license": "Wav2Lip weights: research / PERSONAL use only (not for commercial use)",
                    "desc": "Wav2Lip GAN (ONNX). Redraws the mouth of the largest face to follow the dub. Experimental: untested on the real weights."},
}


def download_lip_model(paths, models, key: str = "wav2lip-gan", progress=None, cancel=None) -> dict:
    import shutil
    if key not in LIP_CATALOG:
        raise OVTError("unknown lip-sync model: %s (known: %s)" % (key, ", ".join(LIP_CATALOG)))
    info = LIP_CATALOG[key]
    tmp = paths.temp / ("lip-" + key)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with netguard.temporarily_online("download lip-sync model (" + key + ")"):
            listing = _hf_json("https://huggingface.co/api/models/%s?blobs=true" % info["repo"])
            entry = next((f for f in listing.get("siblings", []) if f["rfilename"] == info["file"]), None)
            if entry is None:
                raise OVTError("The model file %s is no longer in the repository %s." % (info["file"], info["repo"]))
            sha = (entry.get("lfs") or {}).get("sha256")
            f = download_file("https://huggingface.co/%s/resolve/main/%s" % (info["repo"], info["file"]), tmp / "model.onnx",
                              expected_sha256=sha, progress=progress, cancel=cancel)
        return models.import_model("lip", f, key, name=key, license=info["license"], source="huggingface.co/" + info["repo"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- Whisper (faster-whisper) models from Hugging Face, with the program's own downloader ----
ASR_FILE_PATTERNS = ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json")      # + vocabulary.*


def plan_asr_download(listing: dict) -> list:
    """[(file name, size, sha256 or None)] of the files a faster-whisper model needs, from the repo listing."""
    out = []
    for f in listing.get("siblings", []):
        n = f["rfilename"]
        if n in ASR_FILE_PATTERNS or (n.startswith("vocabulary.") and "/" not in n):
            out.append((n, int(f.get("size") or (f.get("lfs") or {}).get("size") or 0), (f.get("lfs") or {}).get("sha256")))
    names = {o[0] for o in out}
    if "model.bin" not in names or "config.json" not in names:
        raise OVTError("The model repository does not have the expected files (model.bin / config.json). Its layout may have changed.")
    return out


def download_asr_model(paths, models, key: str, progress=None, cancel=None) -> dict:
    import shutil
    from .fsutil import ensure_free_space
    from .models import ASR_CATALOG
    info = ASR_CATALOG[key]
    repo = info["repo"]
    tmp = paths.temp / ("dl-" + key)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with netguard.temporarily_online("download " + repo):
            plan = plan_asr_download(_hf_json("https://huggingface.co/api/models/%s?blobs=true" % repo))
            total = sum(p[1] for p in plan)
            ensure_free_space(tmp, int(total * 2.2) + 100 * 2**20, "the speech model")
            done = 0
            for name, size, sha in plan:
                download_file("https://huggingface.co/%s/resolve/main/%s" % (repo, name), tmp / name, expected_sha256=sha,
                              progress=(lambda d, t, base=done: progress(base + d, total)) if progress else None, cancel=cancel)
                done += size
        return models.import_model("asr", tmp, key, name=key, license=info["license"], source="https://huggingface.co/" + repo)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
