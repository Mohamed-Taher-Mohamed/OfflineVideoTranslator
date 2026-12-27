# رفع المشروع على GitHub واختباره على Windows

1. أنشئ حسابًا على github.com وثبّت برنامج **GitHub Desktop** وسجّل الدخول منه.
2. فك ضغط ملف المشروع في مجلد جديد.
3. في GitHub Desktop: ‏File ثم Add local repository، واختر مجلد `OfflineVideoTranslator-main`، ثم اضغط رابط **create a repository** الذي يظهر، ثم Create repository.
4. اضغط **Publish repository** واترك خيار Keep this code private مفعّلًا.
5. افتح المستودع على الموقع ثم تبويب **Actions**. يبدأ «Build Windows Portable» وحده. انتظر حتى ينتهي.
6. من أسفل صفحة التشغيل نزّل:
   - `OfflineVideoTranslator-Program`: البرنامج بدون FFmpeg وبدون نماذج.
   - `FFmpeg-engines-once`: اختياري: البرنامج يحمّل FFmpeg بنفسه من شاشة التجهيز. هذه الحزمة لمن يريد نسخها يدويًا داخل `engines`.
   - `OfflineVideoTranslator-Update-only`: ملفا exe فقط للتحديثات التالية (تنسخهما فوق القديمين). إذا تغيرت ملفات requirements أو لم يعمل التحديث فنزّل Program من جديد.
   - `End-to-end-results`: فيديو تُرجم ودُبلج على Windows. **اسمعه واقرأ الترجمة**.
   - `Diagnostic-report-from-CI`: تقرير الفحص.

## إذا ظهرت علامة حمراء
هذا متوقع في أول تشغيل. افتح الخطوة الحمراء وانسخ آخر 50 سطرًا منها وأرسلها، أو أرسل ملف التقرير. بعد أي تعديل: انسخ الملفات الجديدة فوق المجلد نفسه، ثم Commit ثم Push، فيعاد الاختبار.

## حدود الحساب المجاني
المستودع الخاص له رصيد شهري محدود من دقائق Windows ومساحة محدودة للملفات الناتجة. احذف النتائج القديمة من صفحة التشغيل إذا ظهر خطأ مساحة.
