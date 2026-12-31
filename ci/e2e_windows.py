"""End-to-end check of the BUILT program on Windows with REAL models (needs internet; used by GitHub Actions).

English speech (Windows' own voice) -> video in an Arabic-named folder -> ovt-cli.exe translate -> ovt-cli.exe dub
-> the new video is probed. Everything produced is left in e2e_out/ so a person can read and LISTEN to it:
passing proves the chain works, not that the Arabic is good."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SENTENCES = "Hello, my name is Sarah. I have been waiting here for two hours. Please tell me where the train station is."


def run(*args, **kw):
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True, **kw)


def main():
    exe = ROOT / "dist" / "OfflineVideoTranslator" / "ovt-cli.exe"
    out = ROOT / "e2e_out" / "تجربة عربية"
    home = ROOT / "e2e_home"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OVT_HOME=str(home))

    speech = ROOT / "e2e_out" / "speech.wav"
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoiceByHints('NotSet','NotSet',0,[System.Globalization.CultureInfo]'en-US'); "
          "$s.SetOutputToWaveFile('%s'); $s.Speak('%s'); $s.Dispose()" % (speech, SENTENCES))
    run("powershell", "-NoProfile", "-Command", ps)
    video = out / "فيلم تجريبي.mp4"
    run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=640x360:r=25", "-i", speech, "-c:v", "mpeg4",
        "-c:a", "aac", "-shortest", "-y", video)

    run(exe, "--allow-network", "models", "download", "whisper-tiny", env=env)
    run(exe, "--allow-network", "models", "download-tts", "nabra-ar", env=env)
    from ovt.config import Paths
    from ovt.downloader import download_argos
    from ovt.models import ModelManager
    paths = Paths(home).ensure()
    from ovt.components import download_ffmpeg, ffmpeg_ready
    download_ffmpeg(paths)                      # the same code as the program's setup window
    assert ffmpeg_ready(paths), "the downloaded FFmpeg does not start"
    print("translation packages:", [m["id"] for m in download_argos(paths, ModelManager(paths), "en", "ar")])

    # from here on the program runs in its default offline mode
    run(exe, "translate", video, "--src-lang", "en", "--asr-model", "whisper-tiny", "--mt-model", "argos-en-ar",
        "--out-dir", out, "--source-srt", env=env)
    srt = next(out.glob("*.ar.srt")).read_text(encoding="utf-8-sig")
    heard = next(out.glob("*.source.srt")).read_text(encoding="utf-8-sig")
    print(heard, srt, sep="\n")
    assert "station" in heard.lower(), "speech recognition missed the sentence"
    assert len(re.findall(r"[\u0621-\u064a]", srt)) > 30, "the subtitles are not Arabic"

    project = next(out.glob("*.ovtproject.json"))
    run(exe, "dub", project, "--mode", "duck", env=env)
    dubbed = next(out.glob("*.dub.mp4"))
    probe = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(dubbed)],
                           check=True, capture_output=True).stdout
    audio = [s for s in json.loads(probe)["streams"] if s["codec_type"] == "audio"]
    assert [a.get("tags", {}).get("language") for a in audio][-1] == "ara" and len(audio) == 2, audio
    shutil.copy2(speech, out / "original-speech.wav")

    # Burned-in Arabic subtitles with the downloaded FFmpeg (libass + a Windows font)
    from ovt import burn, subtitles
    from ovt.media import FFmpeg
    burned = burn.burn(FFmpeg(paths.engines), video, subtitles.load_subtitles(next(out.glob("*.ar.srt"))), burn.Style(), out)
    run("ffmpeg", "-v", "error", "-ss", "1.5", "-i", burned, "-frames:v", "1", "-y", out / "burned-frame.png")

    # The speaker-detection path (reported from a real PC as stopping at 19% forever)
    from ovt.config import Settings
    from ovt.downloader import download_speaker_package
    download_speaker_package(paths, ModelManager(paths), "titanet-small")
    settings = Settings.load(paths)
    settings.detect_speakers, settings.spk_model_id = True, "spk-titanet-small"
    settings.save(paths)
    out2 = ROOT / "e2e_out" / "speakers"
    out2.mkdir(exist_ok=True)
    try:
        run(exe, "translate", video, "--src-lang", "en", "--asr-model", "whisper-tiny", "--mt-model", "argos-en-ar",
            "--out-dir", out2, env=env, timeout=900)
    finally:                                     # keep the evidence whether it passed, failed or hung
        for name in ("debug.log", "hang-stacks.txt"):
            if (paths.logs / name).is_file():
                shutil.copy2(paths.logs / name, out2 / name)
    assert list(out2.glob("*.ar.srt")), "speaker mode produced no subtitles"
    print("END TO END: OK ->", dubbed)


if __name__ == "__main__":
    main()
