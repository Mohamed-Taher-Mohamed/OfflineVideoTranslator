# دليل تجهيز النماذج

| الوظيفة | النموذج | يُنزَّل من | الحجم | ملاحظة |
|---|---|---|---|---|
| كلام ← نص | Whisper (Systran/faster-whisper) | Hugging Face | 0.08 – 3 GB | small للبداية؛ medium أدق وأبطأ |
| ترجمة | Argos (حزم لغات) / NLLB | روابط في `MODEL_LINKS.txt` | يختلف | NLLB غير تجاري |
| المتحدثون | pyannote segmentation + TitaNet/CAM++ | GitHub (sherpa-onnx) | عشرات MB | من صفحة النماذج |
| صوت عربي | Nabra / Piper | GitHub (sherpa-onnx releases) | 67 – 83 MB | من صفحة الدوبلاج |
| صوت + استنساخ | Chatterbox | Hugging Face | GBs | تجريبي |
| فصل الحوار | UVR MDX-Net Inst_HQ_3 | GitHub (TRvlvr) | 64 MB | ترخيص الأوزان غير معلن |
| مزامنة الشفاه | Wav2Lip ONNX | Hugging Face | ~150 MB | شخصي فقط؛ تجريبي |
| حزمة GPU | NVIDIA cuBLAS + cuDNN | PyPI | 1.2 GB | تُطابَق مع نسخة ctranslate2 تلقائيًا |

## الاستيراد اليدوي (دون إنترنت في البرنامج)
1. حمّل الملفات بالمتصفح من جهاز متصل.
2. أصوات/حزم المجلدات: انسخ المجلد كاملًا (يحوي `tokens.txt` و`.onnx` و`espeak-ng-data` للأصوات، أو `onnx/` و`tokenizer.json` لـ Chatterbox) ثم استورده كنوع «tts» من الـ CLI:
   `python -m ovt models import --kind tts --id nabra-ar --path "D:\\models\\nabra-82m-arabic-int8"`
   (لنوع فصل الحوار `--kind sep`، ولمزامنة الشفاه `--kind lip`، وللمتحدثين `--kind spk`).
3. يفحص البرنامج سلامة الملفات ببصمة SHA256 عند الاستيراد، و`models verify` يعيد الفحص. نموذج تالف يُرفض ولا يُستعمل.

## تحذير
الرخص تُعرض قبل التنزيل وتُسجَّل في بيان كل نموذج. **لا تعتبر توفر نموذج للتحميل إذنًا بالتوزيع التجاري.**
