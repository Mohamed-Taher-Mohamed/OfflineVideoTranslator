"""One call that turns a finished translation project (*.ovtproject.json) into: Arabic dub WAV -> mixed track -> new video.
The GUI and the CLI both use this, so they behave the same."""
import re
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..errors import MediaError, OVTError
from ..fsutil import read_json, unique_path
from ..media import FFmpeg
from ..models import ModelManager
from .mix import build_mixed_audio, export_with_dub
from .render import DubCue, VoiceSetting, auto_cast, render_track, speakers_sharing_a_voice

_LABEL = re.compile(r"^\s*المتحدث\s+\d+\s*[:：]\s*")       # the subtitle label must not be read aloud


def load_project(path) -> dict:
    proj = read_json(Path(path))
    if not proj or "cues" not in proj:
        raise OVTError("Not a project file produced by this program: %s" % path)
    return proj


def cues_from_project(proj: dict) -> List[DubCue]:
    out = []
    for i, c in enumerate(proj["cues"], 1):
        text = _LABEL.sub("", c.get("text", "") or "")
        out.append(DubCue(i, float(c["start"]), float(c["end"]), text, str(c.get("speaker", "") or ""),
                          voice_id=c.get("dub_voice") or None, speed=c.get("dub_speed") or None,
                          gain_db=float(c.get("dub_gain_db", 0.0) or 0.0), shift_s=float(c.get("dub_shift", 0.0) or 0.0),
                          performance=c.get("dub_perf") or "neutral"))
    return out


def parse_cast(spec: str) -> Dict[str, VoiceSetting]:
    """'0=nabra-ar:deep,1=nabra-ar:high@1.1' -> {speaker: VoiceSetting}; '@x' sets the speed."""
    cast = {}
    for part in [p for p in (spec or "").split(",") if p.strip()]:
        spk, _, rest = part.partition("=")
        voice, _, sp = rest.partition("@")
        if not spk.strip() or not voice.strip():
            raise OVTError("Bad cast entry %r (use speaker=voice, e.g. 0=nabra-ar:deep)" % part)
        cast[spk.strip()] = VoiceSetting(voice.strip(), float(sp) if sp else 1.0)
    return cast


def _ensure_background(paths, ff, video: Path, audio_index: int, work: Path, device: str, progress, cancel) -> Path:
    """Dialogue-removed copy of the original audio. Expensive (about real time on a CPU), so it is cached per
    (file, size, time, track, model)."""
    import hashlib
    from ..separation.mdx import separate_file
    mm = ModelManager(paths)
    models = mm.list("sep")
    if not models:
        raise OVTError("No separation model is installed. Download one first (Models page, or: "
                       "ovt --allow-network models download-sep mdx-inst-hq3).")
    m = mm.require("sep", models[0]["id"])
    st = video.stat()
    key = hashlib.sha1(("%s|%d|%d|%d|%s" % (video.resolve(), st.st_size, int(st.st_mtime), audio_index, m["id"])).encode("utf-8")).hexdigest()[:16]
    out = work / ("background-%s.wav" % key)
    if out.is_file():
        return out
    work.mkdir(parents=True, exist_ok=True)
    separate_file(ff, Path(m["path"]) / "model.onnx", video, out, None, audio_index, device,
                  progress=(lambda d, t, msg: progress(int(100 * d / max(t, 1)), 100, "Separating the original dialogue (one time)")) if progress else None,
                  cancel=cancel)
    return out


def run_dub(paths, project, engine=None, cast: Optional[Dict[str, VoiceSetting]] = None, mode: str = "duck",
            original_db: Optional[float] = None, out_dir=None, video_dir=None, keep_original: bool = True, video=None, export_video: bool = True,
            progress: Optional[Callable] = None, cancel: Optional[threading.Event] = None, regenerate=None,
            stems: bool = False, device: str = "cpu", lipsync: bool = False) -> dict:
    if original_db is None:            # separated music/effects stay at full level; the original soundtrack is lowered
        original_db = 0.0 if mode == "background" else -18.0
    proj = load_project(project) if not isinstance(project, dict) else project
    project_path = Path(project) if not isinstance(project, dict) else None
    video = Path(video or proj.get("source_path", ""))
    if not video.is_file():
        raise MediaError("The original video was not found: %s (pass its path explicitly)" % video)
    ff = FFmpeg(paths.engines)
    info = ff.probe(video)
    cues = [c for c in cues_from_project(proj)]
    if not any(c.text.strip() for c in cues):
        raise OVTError("The project has no Arabic text to dub.")
    if engine is None:
        from .engines.multi import default_engine
        engine = default_engine(paths, ModelManager(paths), ff.ffmpeg, device)
    voices = engine.voices()
    if not voices:
        raise OVTError("No Arabic voice is installed. Download one first (Models page, or: ovt models download-tts nabra-ar).")
    speakers = sorted({c.speaker for c in cues})
    full_cast = auto_cast(speakers, voices)
    full_cast.update(cast or {})
    known = {v.id for v in voices}
    for spk, vs in full_cast.items():
        if vs.voice_id not in known:
            raise OVTError("Voice '%s' (speaker %r) is not installed. Installed: %s" % (vs.voice_id, spk, ", ".join(sorted(known))))
    lip_model = None
    if lipsync:
        if not info.has_video:
            raise MediaError("Lip-sync needs a video with a picture.")
        lm = ModelManager(paths).list("lip")
        if not lm:
            raise OVTError("No lip-sync model is installed. Download one first (Models page, or: ovt --allow-network models download-lip wav2lip-gan).")
        lip_model = Path(ModelManager(paths).require("lip", lm[0]["id"])["path"]) / "model.onnx"
    if mode == "background" and not info.audio_tracks:
        raise MediaError("This video has no audio track to separate. Use another mix mode.")
    out_dir = Path(out_dir or (project_path.parent if project_path else video.parent))
    out_dir.mkdir(parents=True, exist_ok=True)
    import hashlib
    key = str((project_path or video).resolve())
    work = paths.temp / "dub" / hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    stem = video.stem
    dub_wav = unique_path(out_dir / (stem + ".ar-dub.wav"))
    background = None
    if mode == "background":                         # fail fast (missing model) and compute once, before the voices
        audio_idx0 = int((proj.get("options") or {}).get("audio_track", 0) or 0)
        background = _ensure_background(paths, ff, video, min(audio_idx0, len(info.audio_tracks) - 1), work, device, progress, cancel)
    result = render_track(cues, full_cast, engine, info.duration, dub_wav, work, progress=progress, cancel=cancel, regenerate=regenerate)
    outputs = {"dub_wav": str(result.wav)}
    if stems:                                    # one WAV per speaker; same cache, so this costs almost nothing extra
        stem_files = []
        for spk in speakers:
            label = re.sub(r"[^A-Za-z0-9_-]", "_", spk) or "single"
            f = unique_path(out_dir / ("%s.ar-speaker-%s.wav" % (stem, label)))
            render_track([c for c in cues if c.speaker == spk], full_cast, engine, info.duration, f, work, cancel=cancel)
            stem_files.append(str(f))
        outputs["stems"] = stem_files
    audio_for_video = result.wav
    audio_index = int((proj.get("options") or {}).get("audio_track", 0) or 0)
    mixed = unique_path(out_dir / (stem + ".ar-mix-%s.wav" % mode))
    build_mixed_audio(ff, video, min(audio_index, max(len(info.audio_tracks) - 1, 0)) if info.audio_tracks else 0,
                      result.wav, mixed, mode if info.audio_tracks else "replace", original_db, background_wav=background)
    outputs["mixed_wav"] = str(mixed)
    if background:
        outputs["background_wav"] = str(background)
    audio_for_video = mixed
    if export_video and info.has_video:
        lip_video = None
        if lip_model is not None:
            from ..lipsync.wav2lip import Wav2LipModel, lipsync_video
            lip_video = work / "lipsync.mkv"
            work.mkdir(parents=True, exist_ok=True)
            lipsync_video(ff, video, result.wav, lip_video, Wav2LipModel(lip_model, device),
                          progress=(lambda d, t, m: progress(int(100 * d / max(t, 1)), 100, "Lip-sync")) if progress else None, cancel=cancel)
        if progress:
            progress(1, 1, "Writing the video")
        try:
            movie_dir = Path(video_dir or out_dir)
            movie_dir.mkdir(parents=True, exist_ok=True)
            outputs["video"] = str(export_with_dub(ff, video, audio_for_video, movie_dir, keep_original=keep_original, replace_video=lip_video))
        finally:
            if lip_video is not None:
                Path(lip_video).unlink(missing_ok=True)
    counts: Dict[str, int] = {}
    for p in result.placements:
        if p.warning:
            counts[p.warning] = counts.get(p.warning, 0) + 1
    return {"outputs": outputs, "duration": result.duration, "cues": len(result.placements), "warning_counts": counts,
            "warnings": [{"cue": p.index, "kind": p.warning, "at": round(p.start, 2), "audio_s": round(p.duration, 2)}
                         for p in result.placements if p.warning not in ("", "overrun")][:50],
            "cast": {s: {"voice": v.voice_id, "speed": v.speed} for s, v in full_cast.items()},
            "shared_voice_speakers": speakers_sharing_a_voice(full_cast),
            "cached_cues": sum(1 for p in result.placements if p.cached)}


def split_speaker_in_project(paths, proj: dict, speaker: str, progress=None) -> dict:
    """Propose a split of `speaker` into two. Returns {'new_id', 'rows' (cue indexes to move), 'separable', 'cosine', 'sizes'}.
    Does not change `proj`; the caller applies it (so the user can decline)."""
    from ..diarize.split import split_speaker_in_video
    mm = ModelManager(paths)
    spk = mm.list("spk")
    if not spk:
        raise OVTError("No speaker model is installed (needed to compare voices). Download it in the Models page first.")
    m = mm.require("spk", spk[0]["id"])
    video = Path(proj.get("source_path", ""))
    if not video.is_file():
        raise MediaError("The original video was not found: %s" % video)
    rows = [i for i, c in enumerate(proj["cues"]) if str(c.get("speaker", "") or "") == speaker]
    segs = [(float(proj["cues"][i]["start"]), float(proj["cues"][i]["end"])) for i in rows]
    track = int((proj.get("options") or {}).get("audio_track", 0) or 0)
    res = split_speaker_in_video(FFmpeg(paths.engines), video, track, segs, Path(m["path"]) / "embedding.onnx", progress)
    used = {str(c.get("speaker", "") or "") for c in proj["cues"]}
    nums = [int(u) for u in used if u.isdigit()]
    new_id = str(max(nums) + 1) if nums and speaker.isdigit() else speaker + "-2"
    moved = [rows[i] for i, lab in enumerate(res.labels) if lab == 1]
    return {"new_id": new_id, "rows": moved, "separable": res.separable, "cosine": res.centroid_cosine, "margin": res.margin, "sizes": res.sizes}


def build_reference_voice(paths, proj: dict, speaker: str, name: str, target_s: float = 12.0, voices_dir=None) -> str:
    """Cut a clean reference clip of one speaker from the ORIGINAL audio (their longest sentences, up to `target_s` seconds)
    and save it as <program>/voices/<name>.wav for voice cloning. Clone only voices you have the right to use."""
    import subprocess
    import tempfile
    from ..media import _NO_WINDOW
    video = Path(proj.get("source_path", ""))
    if not video.is_file():
        raise MediaError("The original video was not found: %s" % video)
    safe = re.sub(r"[^\w\-]", "_", name, flags=re.UNICODE).strip("_")[:40]
    if not safe:
        raise OVTError("Give the reference voice a name.")
    cues = sorted([c for c in proj["cues"] if str(c.get("speaker", "") or "") == speaker], key=lambda c: c["start"] - c["end"])   # longest first
    if not cues:
        raise OVTError("No sentences for this speaker.")
    ff = FFmpeg(paths.engines)
    track = int((proj.get("options") or {}).get("audio_track", 0) or 0)
    tmp = Path(tempfile.mkdtemp(prefix="ovt_ref_"))
    try:
        parts, total = [], 0.0
        for i, c in enumerate(cues):
            dur = min(float(c["end"]) - float(c["start"]), target_s - total)
            if dur < 0.8:
                continue
            w = tmp / ("p%d.wav" % i)
            ff.extract_wav(video, track, float(c["start"]), dur, w)
            parts.append(w); total += dur
            if total >= target_s - 0.5:
                break
        if total < 3.0:
            raise OVTError("This speaker has only %.1f s of usable speech; a reference voice needs at least 3 s (10 s is better)." % total)
        lst = tmp / "list.txt"
        lst.write_text("".join("file '%s'\n" % p.as_posix() for p in parts), encoding="utf-8")
        out_dir = Path(voices_dir or (paths.home / "voices"))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / (safe + ".wav")
        r = subprocess.run([ff.ffmpeg, "-nostdin", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-ac", "1", "-ar", "24000",
                            "-y", str(out)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
        if r.returncode != 0:
            raise MediaError("Could not build the reference voice: " + r.stderr.decode("utf-8", "replace")[-200:])
        return str(out)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
