"""TEMPORARY command-line front end used to verify the engine. The product UI is the GUI (next step)."""
import argparse
import json
import sys
import threading
from pathlib import Path

from . import __version__, netguard
from .config import Paths, Settings
from .errors import OVTError
from .media import FFmpeg
from .models import ASR_CATALOG, ModelManager
from .pipeline import JobOptions, Pipeline
from .preview_logic import parse_clock
from .translate.llm_backend import engine_tag


def _p(args) -> Paths:
    return Paths(args.home).ensure() if args.home else Paths().ensure()


def build_pipeline(paths, settings, opts: JobOptions, progress=None, cancel=None) -> Pipeline:
    from . import gpu
    device, _why = gpu.resolve_device(settings.device, paths)       # 'cuda' only when GPU + driver + pack are all in place
    mm = ModelManager(paths)
    ff = FFmpeg(paths.engines)

    def asr_factory():
        from .asr.faster_whisper_backend import FasterWhisperBackend
        m = mm.require("asr", opts.asr_model_id)
        return FasterWhisperBackend(m["path"], device, settings.compute_type, beam_size=settings.beam_size,
                                     sensitivity=settings.speech_sensitivity, multilingual=settings.mixed_languages,
                                     word_timestamps=settings.smart_split or settings.detect_speakers,
                                     vad_min_silence_ms=500 if settings.smart_split else 2000)

    def mt_factory():
        if settings.mt_engine == "llm":
            from .translate.llm_backend import LLMTranslator
            return LLMTranslator(settings.llm_base_url, settings.llm_model, settings.llm_api_key, settings.llm_cloud_ok,
                                 style=settings.translation_style, custom=settings.translation_custom)
        from .translate.ct2_backend import CT2Translator
        pk = []
        for m in mm.list("mt"):
            if opts.mt_model_id and m["id"] != opts.mt_model_id:
                continue
            mm.require("mt", m["id"])
            if m.get("mt_type") == "nllb":
                pk.append(("nllb", Path(m["path"])))
            else:
                pk += [("argos", Path(m["path"]) / f) for f in m["files"] if f.endswith(".argosmodel")]
        if not pk:
            from .errors import ModelMissingError
            raise ModelMissingError("No translation model is installed. Import one (Models page / `models import --kind mt`).")
        return CT2Translator(pk, paths.models / "mt-extracted", device, settings.compute_type)

    def diarizer_factory():
        from .diarize.sherpa_backend import SherpaDiarizer
        m = mm.require("spk", opts.spk_model_id)
        d = Path(m["path"])
        return SherpaDiarizer(d / "segmentation.onnx", d / "embedding.onnx", opts.num_speakers, opts.speaker_threshold)

    return Pipeline(paths, ff, asr_factory, mt_factory, mm, progress, cancel, diarizer_factory=diarizer_factory)


def _log_error(paths, exc) -> Path:
    import datetime
    import traceback
    f = paths.logs / "errors.log"
    try:
        with open(f, "a", encoding="utf-8") as fh:
            fh.write("=== %s ===\n%s\n" % (datetime.datetime.now().isoformat(timespec="seconds"),
                     "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))))
    except OSError:
        pass
    return f


def force_utf8_console():
    """Windows consoles/pipes often use cp1252/cp437: printing Arabic paths or JSON would crash."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass            # frozen windowed exe has no console streams


def main(argv=None) -> int:
    force_utf8_console()
    ap = argparse.ArgumentParser(prog="ovt", description="Offline Video Translator (engine test CLI)")
    ap.add_argument("--home", help="app home (default: program folder or $OVT_HOME)")
    ap.add_argument("--allow-network", action="store_true", help="only for the download command")
    sp = ap.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("probe"); s.add_argument("file")
    s = sp.add_parser("translate")
    s.add_argument("file"); s.add_argument("--out-dir", default="")
    s.add_argument("--asr-model", default=""); s.add_argument("--mt-model", default="")
    s.add_argument("--src-lang", default=""); s.add_argument("--tgt-lang", default="ar")
    s.add_argument("--audio-track", type=int, default=0)
    s.add_argument("--use-embedded-subs", type=int, default=None, metavar="N")
    s.add_argument("--subs-file", default="")
    s.add_argument("--glossary", default=""); s.add_argument("--txt", action="store_true")
    s.add_argument("--source-srt", action="store_true"); s.add_argument("--chunk-seconds", type=int, default=300)
    s.add_argument("--from", dest="t_from", default="", help="start time, e.g. 9:15 or 1:02:03")
    s.add_argument("--to", dest="t_to", default="", help="end time, e.g. 12:15")
    s.add_argument("--overwrite", action="store_true"); s.add_argument("--keep-temp", action="store_true")
    m = sp.add_parser("models"); ms = m.add_subparsers(dest="mcmd", required=True)
    ms.add_parser("list")
    i = ms.add_parser("import")
    i.add_argument("--kind", choices=["asr", "mt", "spk", "tts", "sep", "lip"], required=True); i.add_argument("--id", required=True)
    i.add_argument("--path", required=True); i.add_argument("--license", default=""); i.add_argument("--source", default="")
    v = ms.add_parser("verify"); v.add_argument("--kind", required=True); v.add_argument("--id", required=True)
    d = ms.add_parser("delete"); d.add_argument("--kind", required=True); d.add_argument("--id", required=True)
    dl = ms.add_parser("download"); dl.add_argument("key", choices=list(ASR_CATALOG))
    from .downloader import LIP_CATALOG, SEP_CATALOG, TTS_CATALOG
    dl_lip = ms.add_parser("download-lip", help="download the lip-sync model (needs --allow-network)"); dl_lip.add_argument("key", choices=list(LIP_CATALOG))
    ds = ms.add_parser("download-sep", help="download the dialogue/music separation model (needs --allow-network)"); ds.add_argument("key", choices=list(SEP_CATALOG))
    dt = ms.add_parser("download-tts", help="download an Arabic voice (needs --allow-network)"); dt.add_argument("key", choices=list(TTS_CATALOG))
    s = sp.add_parser("selftest-mt"); s.add_argument("--src-lang", required=True); s.add_argument("--tgt-lang", default="ar")
    s = sp.add_parser("diarize", help="show who speaks when in a 16 kHz WAV / any media file")
    s.add_argument("file"); s.add_argument("--spk-model", required=True); s.add_argument("--speakers", type=int, default=0)
    s.add_argument("--threshold", type=float, default=0.8)
    sp.add_parser("tts-voices", help="list the installed Arabic voices")
    rp = sp.add_parser("report", help="FULL diagnostic report (zip) of everything: machine, libraries, ffmpeg, models, network, logs")
    rp.add_argument("--net", action="store_true", help="also test the internet / every download address (needs your OK: this flag)")
    rp.add_argument("--quick", action="store_true", help="skip loading every model and the real mini job")
    rp.add_argument("--out", default="", help="folder for the zip (default: <program folder>/diagnostics)")
    s = sp.add_parser("dub", help="Arabic dubbing from a finished project (*.ovtproject.json)")
    s.add_argument("project"); s.add_argument("--video", default=""); s.add_argument("--out-dir", default="")
    s.add_argument("--cast", default="", help="speaker=voice pairs, e.g. 0=nabra-ar:base,1=nabra-ar:deep (default: automatic)")
    s.add_argument("--mode", choices=["replace", "under", "duck", "background"], default="duck",
                   help="original soundtrack: replace=none, under=lowered, duck=lowered while the dub speaks, background=dialogue REMOVED (needs a separation model)")
    s.add_argument("--original-db", type=float, default=None, help="default: 0 for background mode, -18 otherwise")
    s.add_argument("--only-original-track", action="store_true", help="the new video keeps only the Arabic audio")
    s.add_argument("--audio-only", action="store_true", help="write the WAV files but not a new video")
    s.add_argument("--stems", action="store_true", help="also write one WAV per speaker")
    s.add_argument("--lipsync", action="store_true", help="EXPERIMENTAL: redraw the speaking face's mouth to follow the dub (needs the lip-sync model)")
    sp.add_parser("diag")
    sp.add_parser("reset-settings")
    sp.add_parser("clean-jobs")
    a = ap.parse_args(argv)

    paths = _p(a)
    settings = Settings.load(paths)
    from . import debuglog, gpu
    debuglog.setup(paths); debuglog.install_hooks()
    gpu.activate(paths)                              # make a previously downloaded GPU pack loadable (no-op otherwise)
    allow_net = a.allow_network and a.cmd == "models" and getattr(a, "mcmd", "") in ("download", "download-tts", "download-sep", "download-lip")
    if settings.offline_mode and not allow_net:
        netguard.enable_offline(paths.logs / "network.log")
    try:
        if a.cmd == "probe":
            print(json.dumps(FFmpeg(paths.engines).probe(a.file).to_dict(), ensure_ascii=False, indent=2))
        elif a.cmd == "models":
            mm = ModelManager(paths)
            if a.mcmd == "list":
                for x in mm.list():
                    print("%-4s %-20s %-10s %8.1f MB  %s  [%s]" % (x["kind"], x["id"], x["version"] or "-",
                          x["size_bytes"] / 2**20, ",".join(x["languages"]), x["license"]))
            elif a.mcmd == "download-lip":
                from .downloader import download_lip_model
                m = download_lip_model(paths, mm, a.key)
                print("installed lip-sync model %s (%.1f MB)" % (m["id"], m["size_bytes"] / 2**20))
            elif a.mcmd == "download-sep":
                from .downloader import download_sep_model
                m = download_sep_model(paths, mm, a.key)
                print("installed separation model %s (%.1f MB)" % (m["id"], m["size_bytes"] / 2**20))
            elif a.mcmd == "download-tts":
                from .downloader import download_tts_voice
                m = download_tts_voice(paths, mm, a.key)
                print("installed voice %s (%.1f MB)" % (m["id"], m["size_bytes"] / 2**20))
            elif a.mcmd == "import":
                x = mm.import_model(a.kind, a.path, a.id, license=a.license, source=a.source)
                print("imported", x["id"], "(%d files, %.1f MB)" % (len(x["files"]), x["size_bytes"] / 2**20))
            elif a.mcmd == "verify":
                pr = mm.verify(a.kind, a.id)
                print("OK" if not pr else "PROBLEMS: " + "; ".join(pr)); return 0 if not pr else 2
            elif a.mcmd == "delete":
                mm.delete(a.kind, a.id); print("deleted")
            elif a.mcmd == "download":
                print("downloading", a.key); mm.download_asr(a.key); print("done")
        elif a.cmd == "selftest-mt":
            from .selftest import run_mt_selftest
            opts0 = JobOptions("")
            opts0.mt_model_id = ""
            tr = build_pipeline(paths, settings, opts0).translator_factory()
            print(json.dumps(run_mt_selftest(tr, a.src_lang, a.tgt_lang), ensure_ascii=False, indent=2))
        elif a.cmd == "diarize":
            import tempfile
            from .diarize.sherpa_backend import SherpaDiarizer
            m = ModelManager(paths).require("spk", a.spk_model)
            d = Path(m["path"])
            ff = FFmpeg(paths.engines)
            wav = Path(tempfile.mkdtemp(prefix="ovt_")) / "a.wav"
            ff.extract_wav(a.file, 0, 0, max(ff.probe(a.file).duration, 1.0), wav)
            turns = SherpaDiarizer(d / "segmentation.onnx", d / "embedding.onnx", a.speakers, a.threshold).diarize(wav)
            print(json.dumps({"speakers": len({t.speaker for t in turns}), "turns": [t.to_dict() for t in turns]}, indent=1))
        elif a.cmd == "report":
            from . import report as _rep
            z = _rep.build_report(paths, settings, allow_net=a.net, deep=not a.quick, out_dir=a.out or None,
                                  progress=lambda n: print("  checking:", n, flush=True))
            import zipfile as _zf
            txt = _zf.ZipFile(z).read("REPORT.txt").decode("utf-8", "replace")
            i = txt.index("WHAT TO LOOK AT FIRST")
            print(txt[i:i + 2500].split("\n\n[", 1)[0])
            print("\nREPORT FILE:", z)
        elif a.cmd == "tts-voices":
            from .dubbing.engines.sherpa_tts import SherpaTTSEngine
            vs = SherpaTTSEngine(ModelManager(paths)).voices()
            for v in vs:
                print("%-24s %-28s commercial:%-10s %s" % (v.id, v.name, v.commercial_use, v.notes))
            if not vs:
                print("no voices installed (ovt --allow-network models download-tts nabra-ar)")
        elif a.cmd == "dub":
            from .dubbing.job import parse_cast, run_dub
            last = [""]

            def prog(done, total, msg):
                if msg != last[0] and (done == total or done % 5 == 0 or done == 0):
                    last[0] = msg; print("  [%d/%d] %s" % (done, total, msg), flush=True)
            res = run_dub(paths, a.project, cast=parse_cast(a.cast), mode=a.mode, original_db=a.original_db, out_dir=a.out_dir or None,
                          keep_original=not a.only_original_track, video=a.video or None, export_video=not a.audio_only, progress=prog, stems=a.stems, device=settings.device, lipsync=a.lipsync)
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif a.cmd == "diag":
            from .diagnostics import format_report, run_diagnostics
            rep = format_report(run_diagnostics(paths))
            print(rep)
            return 0 if "0 failed" in rep.splitlines()[-1] else 4
        elif a.cmd == "reset-settings":
            Settings.reset(paths); print("settings reset (models and output untouched)")
        elif a.cmd == "clean-jobs":
            import shutil
            shutil.rmtree(paths.temp / "jobs", ignore_errors=True); print("job data removed")
        elif a.cmd == "translate":
            mode = "embedded" if a.use_embedded_subs is not None else ("file" if a.subs_file else "asr")
            opts = JobOptions(
                input_path=a.file, out_dir=a.out_dir, audio_track=a.audio_track, source_lang=a.src_lang,
                target_lang=a.tgt_lang, asr_model_id=a.asr_model or settings.asr_model_id,
                mt_model_id=a.mt_model or settings.mt_model_id, source_mode=mode,
                subtitle_track=a.use_embedded_subs or 0, subtitle_file=a.subs_file, chunk_seconds=a.chunk_seconds,
                glossary_path=a.glossary or settings.glossary_path, context_merge=settings.context_merge,
                write_txt=a.txt or settings.write_txt, write_source_srt=a.source_srt or settings.write_source_srt,
                keep_temp=a.keep_temp, overwrite=a.overwrite, max_chars=settings.max_chars_per_line,
                max_lines=settings.max_lines, min_cue_seconds=settings.min_cue_seconds, bom=settings.utf8_bom,
                rtl_marks=settings.rtl_marks, translator_tag=engine_tag(settings),
                speech_sensitivity=settings.speech_sensitivity, mixed_languages=settings.mixed_languages,
                range_start=parse_clock(a.t_from), range_end=parse_clock(a.t_to),
                smart_split=settings.smart_split, split_pause=settings.split_pause,
                detect_speakers=settings.detect_speakers, num_speakers=settings.num_speakers,
                speaker_threshold=settings.speaker_threshold, speaker_labels=settings.speaker_labels,
                spk_model_id=settings.spk_model_id)
            cancel = threading.Event()
            last = [""]

            from . import debuglog
            watch = debuglog.HangWatch()
            watch.beat()

            def prog(p):
                watch.beat()
                line = "[%-9s] %5.1f%%  %s" % (p.stage, p.fraction * 100, p.message)
                if line != last[0]:
                    print(line, file=sys.stderr); last[0] = line
            pl = build_pipeline(paths, settings, opts, prog, cancel)
            try:
                r = pl.run(opts)
            except KeyboardInterrupt:
                cancel.set(); print("interrupted; progress kept, re-run to resume", file=sys.stderr); return 130
            finally:
                watch.stop()
            print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
        return 0
    except OVTError as e:
        _log_error(paths, e)
        print("ERROR [%s]: %s" % (e.code, e), file=sys.stderr)
        return 1
    except Exception as e:                      # last-resort net: never show a raw traceback to the user
        log = _log_error(paths, e)
        print("ERROR [internal]: %s: %s\n(details saved to %s)" % (type(e).__name__, str(e)[:300], log), file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
