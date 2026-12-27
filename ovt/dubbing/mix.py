"""Mix the Arabic dub with the original audio and export a NEW video. The original file is never modified.

Modes for the original soundtrack:
  replace : only the Arabic dub (original track not used)
  under   : original kept at a fixed lower level under the dub
  duck    : original lowered ONLY while the dub speaks (side-chain compression)
  background : the original with its DIALOGUE REMOVED by a separation model (music + effects only) under the dub
Honest limit: lowering the original does not remove the original dialogue; only "background" does, and it needs a
separation model to be installed."""
import subprocess
from pathlib import Path

from ..errors import MediaError, OVTError
from ..fsutil import ensure_free_space, unique_path
from ..media import FFmpeg, _NO_WINDOW

MODES = ("replace", "under", "duck", "background")
# original + dub are summed without normalisation: catch the peaks so loud passages do not clip (crackle)
_LIMIT = "alimiter=limit=0.97:level=false"


def build_mixed_audio(ff: FFmpeg, source, audio_index: int, dub_wav, out_wav, mode: str = "duck",
                      original_db: float = -18.0, background_wav=None) -> Path:
    if mode not in MODES:
        raise OVTError("unknown mix mode: %s" % mode)
    source, dub_wav, out_wav = Path(source), Path(dub_wav), Path(out_wav)
    if not dub_wav.is_file():
        raise MediaError("Dub audio not found: %s" % dub_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_wav.with_name(out_wav.name + ".part.wav")
    fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    if mode == "background":                       # dialogue really removed: dub over the music+effects stem
        if not background_wav or not Path(background_wav).is_file():
            raise MediaError("The separated background audio is missing.")
        graph = ("[0:a]%s,volume=%gdB[o];[1:a]%s[d];[o][d]amix=inputs=2:duration=longest:normalize=0,%s[m]" % (fmt, original_db, fmt, _LIMIT))
        cmd = [ff.ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(background_wav), "-i", str(dub_wav),
               "-filter_complex", graph, "-map", "[m]", "-c:a", "pcm_s16le", "-y", str(tmp)]
    elif mode == "replace":
        cmd = [ff.ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(dub_wav),
               "-af", fmt, "-c:a", "pcm_s16le", "-y", str(tmp)]
    else:
        orig = "[0:a:%d]%s,volume=%gdB[o]" % (audio_index, fmt, original_db)
        dub = "[1:a]%s" % fmt
        if mode == "under":
            graph = "%s;%s[d];[o][d]amix=inputs=2:duration=longest:normalize=0,%s[m]" % (orig, dub, _LIMIT)
        else:
            graph = ("[0:a:%d]%s[o0];[1:a]%s,asplit=2[d1][d2];[o0][d1]sidechaincompress=threshold=0.02:ratio=12:"
                     "attack=20:release=350[duck];[duck]volume=%gdB[o];[o][d2]amix=inputs=2:duration=longest:normalize=0,%s[m]"
                     % (audio_index, fmt, fmt, original_db / 2.0, _LIMIT))
        cmd = [ff.ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(source), "-i", str(dub_wav),
               "-filter_complex", graph, "-map", "[m]", "-c:a", "pcm_s16le", "-y", str(tmp)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise MediaError("Mixing failed: " + r.stderr.decode("utf-8", "replace")[-300:])
    tmp.replace(out_wav)
    return out_wav


def export_with_dub(ff: FFmpeg, video, audio, out_dir=None, keep_original: bool = True, lang: str = "ara",
                    title: str = "Arabic dub", overwrite: bool = False, replace_video=None) -> Path:
    """New video = original video (stream copy, no re-encode) + the dub as a new AAC track.
    keep_original=True : every original track stays, the dub is added as the default audio track.
    keep_original=False: only the dub remains as audio (video and subtitles are kept)."""
    video, audio = Path(video), Path(audio)
    if not audio.is_file():
        raise MediaError("Dub audio not found: %s" % audio)
    info = ff.probe(video)
    if not info.has_video:
        raise MediaError("The file has no video stream; export the dub as an audio file instead.")
    ext = video.suffix.lower()
    if ext in (".avi", ".webm"):
        ext = ".mkv"
    out = Path(out_dir or video.parent) / (video.stem + ".dub" + ext)
    if out.resolve() == video.resolve():
        raise OVTError("Refusing to overwrite the original video")
    if not overwrite:
        out = unique_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_space(out.parent, int(video.stat().st_size * 1.05) + int(audio.stat().st_size) + 50 * 2**20, "the dubbed video")
    n_old = len(info.audio_tracks)
    new_pos = n_old if keep_original else 0
    tmp = out.with_name(out.name + ".part" + ext)
    extra_in = []
    if replace_video:                          # a processed copy of the picture (e.g. lip-synced); audio/subtitles still come from `video`
        if not Path(replace_video).is_file():
            raise MediaError("The processed video was not found: %s" % replace_video)
        extra_in = ["-i", str(replace_video)]
        maps = (["-map", "2:v:0", "-map", "0:a?", "-map", "0:s?", "-map", "1:a"] if keep_original
                else ["-map", "2:v:0", "-map", "0:s?", "-map", "1:a"])
    else:
        maps = ["-map", "0", "-map", "1:a"] if keep_original else ["-map", "0:v", "-map", "0:s?", "-map", "1:a"]
    cmd = ([ff.ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(video), "-i", str(audio)] + extra_in + maps +
           ["-c", "copy", "-c:a:%d" % new_pos, "aac", "-b:a:%d" % new_pos, "192k",
            "-metadata:s:a:%d" % new_pos, "language=" + lang, "-metadata:s:a:%d" % new_pos, "title=" + title,
            "-disposition:a", "0", "-disposition:a:%d" % new_pos, "default", "-y", str(tmp)])
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, **_NO_WINDOW)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise MediaError("Export failed: " + r.stderr.decode("utf-8", "replace")[-300:])
    try:
        new = ff.probe(tmp)
        want = n_old + 1 if keep_original else 1
        if len(new.audio_tracks) != want or not new.has_video or abs(new.duration - info.duration) > max(1.0, info.duration * 0.02):
            raise MediaError("Exported file failed verification (audio tracks / video / duration)")
        if new.audio_tracks[new_pos].language != lang:
            raise MediaError("Exported file failed verification (dub track language)")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    return out
