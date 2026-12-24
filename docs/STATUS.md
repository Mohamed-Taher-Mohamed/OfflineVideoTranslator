# Status report (engine + CLI + GUI + packaging) — updated

## 1. Verified for real (automated tests, real ffmpeg / CTranslate2 / SentencePiece / Qt / PyInstaller)
| Area | Evidence |
|---|---|
| Probe, multi audio tracks, subtitle tracks, Arabic paths with spaces, 16 kHz mono extraction | test_media |
| 3-hour file: window at 2h30 extracted in 0.5 s, Python peak RAM 35 MB | `pytest -m slow -s` |
| Corrupt/empty/no-audio/missing/wrong-track -> clear typed errors | test_media, test_cli |
| SRT write/validate (UTF-8, order, overlap), VTT/ASS/SRT read, cp1256 fallback, no text dropped on long lines | test_subtitles |
| Our Arabic SRT muxed by ffmpeg and read back with identical text/timing | test_selftest_and_mux |
| Offline guard: external connect + DNS blocked and logged; loopback allowed | test_offline, GUI "Privacy" test button |
| Model manager: import/verify/delete, ids, path traversal, failed re-import keeps old, checksums | test_models |
| Original video never modified; results never overwritten without --overwrite | test_pipeline |
| **Light translation engine (CTranslate2 + SentencePiece, no torch)**: Argos-package and NLLB-folder loading, pivot via English, language-token handling, zip-slip protection, output-length cap — executed for real with a TINY RANDOM-WEIGHT model (gibberish output by design) | test_ct2_backend |
| Same engine running **inside the frozen PyInstaller build** (model import + selftest-mt) | manual run, see section 5 |
| GUI (headless): build in AR/EN + light/dark, queue, add Arabic-named file, bad/duplicate file, run in background thread, pause/resume (finished chunks reused), cancel, remove, retry, editor edit/shift/reset/save+validate, models import/verify/default/delete, settings persist/reset, language switch, privacy test, error log export | test_gui |
| Export new video with the Arabic track added (stream copy, MKV/MP4, verified by probe, never overwrites, GUI button) | test_export, test_gui |
| **Model downloader** (resumable, size/checksum verified, cancellable) tested against a REAL local HTTP server incl. an interrupted transfer; one-time online window restores offline mode even after errors and is written to network.log | test_downloader, test_gui |
| Argos index fetched for real through the guarded window (100 packages); route logic checked on real data: every language reaches Arabic via `xx>en + en>ar` (only en/ar have direct pairs to Arabic) | manual run |
| **Silence-aware chunk borders** (ffmpeg silencedetect; border moved into the longest pause within ±20 s; plan stored so resume reuses identical borders; different plan = no mixing) | test_chunk_plan |
| Glossary editor dialog (keep-as-is vs forced translation) feeding the engine | test_gui |
| MT repetition-loop collapse + warning (normal repeated words untouched) | test_translate_service |
| **Frozen build run end to end (Linux)**: GUI starts and closes itself (rc 0); `ovt-cli translate --subs-file` -> real CTranslate2 translation -> valid SRT/TXT/source SRT/project JSON | manual run |
| System diagnostics (`ovt diag`, `--diag`, Logs page button) | test_diagnostics + frozen build run |
| PyInstaller build of GUI exe + console CLI exe built and run on Linux; faster-whisper VAD asset, ctranslate2, sentencepiece, onnxruntime bundled | manual build |
| Real faster-whisper loader given a damaged model -> clear error + errors.log | test_cli |

## 2. Verified only with SIMULATED ASR/MT (logic, not quality)
Chunking, progress, cancel+resume, fingerprints (ASR change redoes ASR; glossary change redoes only translation), no-speech handling, unsupported-pair refusal, glossary, disk-full refusal, GUI job flow. (conftest.Fake*).

## 3. NOT verified — do not assume it works
- **Real Whisper recognition and real translation quality (any language).** Hugging Face / model hosts are unreachable from the sandbox.
- Real NLLB / Argos model files (only tiny random stand-ins were run). Argos packages using a BPE tokenizer instead of SentencePiece are rejected with a message (not supported yet).
- NLLB source-token convention (`[src_lang] tokens </s>` with `[tgt_lang]` target prefix) follows the CTranslate2 documentation; if a specific conversion differs, output will be poor — selftest-mt will show it.
- **Windows**: the .exe was never built or run on Windows. The GitHub workflow (`.github/workflows/build-windows.yml`) was written but not executed. Windows paths/console behaviour untested.
- The real download hosts (Hugging Face for Whisper, argos-net.com for Argos packages) were unreachable from the sandbox: the downloader logic is tested, the real URLs are not. `download_asr` uses `huggingface_hub.snapshot_download` and the repo names `Systran/faster-whisper-*` (from memory).
- Real speed/RAM of ASR, GPU, Android, iOS, playback in VLC/MPC.
- OS-level proof that no byte leaves the PC (guard covers the Python process; ffmpeg limited by `-protocol_whitelist file,pipe`).
- Visual design was reviewed only through offscreen screenshots (Linux fonts), not on a real Windows display.

## 4. Known issues / limits
1. Pause == cancel with saved state; resume granularity = one audio chunk (default 300 s) / one translation batch.
2. Chunk borders now snap to pauses when a pause exists within ±20 s; continuous speech with no pause is still cut at the nominal border.
3. Language detected from the first chunk with speech; mixed-language videos not handled.
4. Context merge re-splits Arabic text over cues by source length (approximate boundaries).
5. Pivot translation (xx->en->ar) lower quality (flagged). NLLB gives direct pairs (preferred when installed).
6. Image subtitles (PGS/DVD) refused (no OCR).
7. Hashes are taken at import: they detect damage, not provenance. Catalog sizes are approximate.
8. Job state with recognised TEXT stays in `temp/jobs/` after success (for cheap re-translation); audio temp files are deleted. Privacy page can wipe it.
9. SRT is UTF-8 without BOM by default (setting available).
10. NOT implemented: burned-in (hard) subtitles, Android app, iOS, glossary editor UI (glossary is a JSON file chosen in Settings), manual speaker editor (merge/split/reassign), dubbing GUI pages, dubbing visual timeline/waveform editor. Arabic dubbing itself WORKS (Nabra/Piper voices via sherpa-onnx 1.x, see docs/DUBBING_AR.md). Speaker detection IS implemented (ovt/diarize, ovt/speakers, GUI settings, in-app model download).
11. The PyInstaller output is large (≈626 MB on Linux) mainly because of ctranslate2/onnxruntime/Qt; size on Windows will differ.

## 5. Frozen-build evidence (Linux, this sandbox)
`ovt-cli models import` (tiny NLLB-style folder) -> OK; `ovt-cli selftest-mt --src-lang en` -> ran CTranslate2 + SentencePiece from the frozen app and honestly reported `has_target_script:false` (random model);
`OfflineVideoTranslator --diag` -> 9 of 10 checks pass, only "models installed" fails (no real models) — the expected honest result.

## 5b. First real Windows CI run (GitHub Actions) — what it found
- ~55 tests passed on Windows; every test that generates a test video errored: the LGPL ffmpeg build has **no libx264**
  (ffmpeg exit 3165764104 = AVERROR_ENCODER_NOT_FOUND). Test-only problem (the product never re-encodes video). Fixed: tests use `mpeg4`.
- Hardened afterwards (found by reviewing Windows differences, regression-tested on Linux): UTF-8 console output (cp1252 crashed on Arabic paths),
  mid-transfer connection resets in the downloader, Unix-only `resource` import in the slow test.
- Still unknown on Windows until the next run: the rest of the suite behind the fixture (GUI tests, Arabic paths in ffmpeg on NTFS, PyInstaller build).

## 6. What YOU do at the end (one session, in this order)
A. Get the Windows build without installing anything: create a GitHub repo, upload this project, Actions -> "Build Windows Portable" -> Run workflow, download the artifact zip. If a step fails, send me the red log text.
B. Unzip; double-click `OfflineVideoTranslator.exe`; Logs page -> **System check**; send me the text (only "models installed" should fail).
C. Models page -> **Download**: (1) a speech model (start with `whisper-small`, ~480 MB), (2) "Translation to Arabic from…" -> English (downloads `en>ar`). Confirm the one-time internet window. If a download fails, send me the message. (Fallback: download the files in a browser and use Import.)
D. `ovt-cli.exe selftest-mt --src-lang en` -> send me the JSON.
E. Translate a 1-2 minute English clip; open the SRT in your player; tell me what is wrong in the Arabic. Then try one clip in another language (French/Spanish/...: it will pivot through English; download that language's package first).
F. Disconnect the internet and repeat E; confirm `logs\network.log` has no new BLOCKED lines and Privacy -> "Test internet blocking" says blocked.
G. Optional: "Export video with subtitles" on a finished job; check the new file in your player.


## 7. Update 2026-12-20 (Linux sandbox; Windows still untested)
- Full suite: **198 passed, 4 skipped** (179 before + 19 new in tests/test_dubbing.py).
- Speaker detection run for real through the app's own `SherpaDiarizer` (sherpa-onnx 2.0.1, pyannote-segmentation-3-0 + 3D-Speaker ERes2Net embedding): 56.9 s clip with 4 speakers -> 4 speakers found (17 s on CPU). Not yet tried with the default TitaNet model or with the in-app downloader.
- Dubbing core added (`ovt/dubbing/`): casting, timing fit without trimming text, per-cue cache, mixing (replace/under/duck, ducking measured), video export with a new Arabic audio track. Tested with a TEST-TONE engine: proves LOGIC only. 
- sherpa-onnx 2.x DLL: the supplied build had a truncated `sherpa-onnx-c-api.dll` (262,144 of 4,294,656 bytes); replaced with the official 2.0.1 file (SHA-256 verified against the wheel RECORD).

## 8. Update 2026-12-20 (second part): real Arabic voice
- Voices: Nabra-82M (Modern Standard Arabic) + Piper Saudi/Jordan voices, downloaded from inside the program (explicit approval). Measured by TTS->Whisper round trip (rough proxy): Nabra 0.63-0.69 best; details/limits in docs/DUBBING_AR.md.
- requirements.txt now pins sherpa-onnx `>=1.12,<2` (2.x removed the espeak phonemizer; voices cannot speak). Speaker detection re-verified on 1.13.8 (4 speakers found in the 4-speaker clip).
- New: `ovt dub`, `ovt tts-voices`, `ovt models download-tts`, real Dubbing page, tts model kind (folder packs), safe tar extraction, ascii_tree() for Arabic paths.
- Tests: 217 passed, 4 skipped (final count after part 3). A real end-to-end run (Arabic-named folder, 2 speakers, Nabra voice, original track ducked, new MP4 with an added default `ara` AAC track) finished in 24.5 s for 5 sentences.
- STILL UNTESTED: Windows, the packaged exe (new hidden imports added to packaging/ovt.spec), listening quality (only the Whisper proxy), GPU.

## 9. Update 2026-12-21 (third part)
- Dubbing page now has a sentence editor: edit text, shift timing, listen to ONE sentence, regenerate ONE sentence (others come from the per-sentence cache; verified: exactly one new generation), manual speaker reassign/merge, save edits to the project, play the mixed result.
- Rendering rewritten as a streaming WAV writer: 3-hour/2000-sentence timeline measured at +39 MB RAM (the earlier memmap version peaked at 712 MB, which contradicted the "not in RAM" requirement). Disk space is checked first; cancel/failure removes the partial file.
- Real run repeated with the new renderer (Nabra, 2 speakers, Arabic folder): sentence starts landed 0.06-0.18 s after their slot start.
- Tests: 217 passed, 4 skipped, 0 failed.
- STILL UNTESTED: Windows, the packaged exe, listening quality, GPU. Not built: waveform timeline view, side-by-side original/dub compare, per-character stem export, emotion control, lip-sync, automatic speaker split.

## 10. Update 2026-12-21 (fourth part)
- Added: timeline view with waveforms (original vs dub, coloured speaker blocks, zoom, click-to-select), per-sentence voice/speed override, listen to the ORIGINAL sentence, original-level (dB) control, per-speaker stem WAVs (`--stems`; stems sum to the full dub with difference 0.0 on the real Nabra run).
- Bug found by the tests and fixed: comparing a numpy array with the string "keep" raised ValueError, which in the real GUI would have been swallowed and the timeline would never have appeared. A sentinel object is used now.
- Real run repeated: 5 cached sentences -> whole job 1.2 s; timeline rendered with real data and inspected visually (image).
- Tests: 224 passed, 4 skipped, 0 failed.
- Not done (reasons in docs/DUBBING_AR.md item 8): emotion control, lip-sync, dialogue/music separation, GPU, drag-to-move blocks, automatic speaker split. STILL UNTESTED: Windows, the packaged exe, listening quality.

## 11. Update 2026-12-21 (fifth part): the remaining items
- Built: dialogue/music separation (MDX-Net), speaker split, performance styles, draggable timeline blocks, GPU support (detection, CUDA pack downloader with checksum + cuDNN version matching, safe CPU fallback, DirectML in the CI build), Chatterbox engine + reference-voice cloning, Wav2Lip lip-sync pipeline.
- Verified with REAL models/data: separation (UVR MDX-Net on real speech), speaker split (real 4-speaker recording), GPU pack download from PyPI (1.2 GB, SHA256, PE dependency check), Wav2Lip mel vs original recipe, lip-sync pipeline on a real face photo through real onnxruntime.
- NOT verified (cannot be, here): Chatterbox with the real weights (Hugging Face is blocked), Wav2Lip real weights, any CUDA execution (no GPU), listening quality of everything, Windows, the packaged exe.
- Bugs found by the tests and fixed this round: separation segment-seam misalignment; face finder picking a larger false positive (now stricter + continuity); cuDNN version mismatch between ctranslate2's bundled dispatcher (9.10.2.21) and the newest pack (9.29) -> pack now matches the installed ctranslate2; LGPL ffmpeg lacking libx264 -> encoder fallback chain.
- Tests: 288 passed, 4 skipped, 0 failed (with the opt-in real-model tests enabled).
