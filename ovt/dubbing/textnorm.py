"""Make Arabic text speakable: numbers, percent/currency/math symbols and sound-effect annotations.

Only what is SPOKEN changes; the subtitle text is never touched. Numbers are read as masculine cardinals in Modern Standard
Arabic (no diacritics are added, the voices do not use them). Limits: ordinals (the 3rd), times (10:30) and dates in a
single token are read as plain numbers; Latin-letter words are left to the voice."""
import re

_ONES = ["صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة", "أحد عشر", "اثنا عشر",
         "ثلاثة عشر", "أربعة عشر", "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر"]
_TENS = {2: "عشرون", 3: "ثلاثون", 4: "أربعون", 5: "خمسون", 6: "ستون", 7: "سبعون", 8: "ثمانون", 9: "تسعون"}
_HUND = {1: "مئة", 2: "مئتان", 3: "ثلاثمئة", 4: "أربعمئة", 5: "خمسمئة", 6: "ستمئة", 7: "سبعمئة", 8: "ثمانمئة", 9: "تسعمئة"}
# (singular, dual, plural) for 10^3, 10^6, 10^9, 10^12
_SCALES = [("ألف", "ألفان", "آلاف"), ("مليون", "مليونان", "ملايين"), ("مليار", "ملياران", "مليارات"), ("تريليون", "تريليونان", "تريليونات")]

_EASTERN = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_EASTERN.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})


def _below_1000(n: int) -> str:
    parts = []
    h, r = divmod(n, 100)
    if h:
        parts.append(_HUND[h])
    if r:
        if r < 20:
            parts.append(_ONES[r])
        else:
            t, o = divmod(r, 10)
            parts.append((_ONES[o] + " و" + _TENS[t]) if o else _TENS[t])      # 25 = "خمسة وعشرون"
    return " و".join(parts)


def int_to_arabic(n: int) -> str:
    """0 .. 999,999,999,999,999 as Arabic words."""
    if n < 0:
        return "سالب " + int_to_arabic(-n)
    if n < 20:
        return _ONES[n]
    groups, k = [], 0
    while n:
        n, g = divmod(n, 1000)
        groups.append((g, k)); k += 1
    parts = []
    for g, k in reversed(groups):
        if g == 0:
            continue
        if k == 0:
            parts.append(_below_1000(g))
            continue
        one, dual, plural = _SCALES[k - 1]
        if g == 1:
            parts.append(one)
        elif g == 2:
            parts.append(dual)
        elif 3 <= g <= 10:
            parts.append(_below_1000(g) + " " + plural)
        else:
            parts.append(_below_1000(g) + " " + one)                            # 11..999: the counted noun is singular
    return " و".join(parts)


def _digits_one_by_one(s: str) -> str:
    return " ".join(_ONES[int(c)] for c in s if c.isdigit())


def _number_words(token: str) -> str:
    """One integer given as a digit string."""
    if len(token) > 15 or (len(token) > 1 and token[0] == "0"):
        return _digits_one_by_one(token)                                       # phone numbers, codes, "007"
    return int_to_arabic(int(token))


_NUM = r"\d+(?:[.,٫]\d+)?"
# a line made ONLY of annotations. Each group must close before any other text: "(laughs) let's go (leaves)" is speech.
_ANNOTATION_ONLY = re.compile(r"^\s*(?:(?:\[[^\[\]]*\]|\([^()]*\)|＜[^＜＞]*＞|<[^<>]*>|\{[^{}]*\}|\*[^*]*\*)\s*)+$|^\s*[♪♫🎵🎶].*$", re.S)
_SQUARE = re.compile(r"\[[^\]]*\]|♪+|♫+|🎵|🎶")


def speakable(text: str) -> str:
    """Text as it should be SPOKEN ('' when the cue is only a sound-effect/music annotation)."""
    t = text.translate(_EASTERN).replace("٬", ",").replace("٪", "%").replace("\u200f", "").replace("\u200e", "")
    if _ANNOTATION_ONLY.match(t):
        return ""
    t = _SQUARE.sub(" ", t)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)                              # 1,000,000 -> 1000000 (thousands separators)
    # currency / percent / degrees written after or before a number
    t = re.sub(r"(%s)\s*%%" % _NUM, r"\1 في المئة", t)
    t = re.sub(r"(%s)\s*°\s*C\b" % _NUM, r"\1 درجة مئوية", t)
    t = re.sub(r"(%s)\s*°" % _NUM, r"\1 درجة", t)
    t = re.sub(r"\$\s*(%s)|(%s)\s*\$" % (_NUM, _NUM), lambda m: "%s دولار" % (m.group(1) or m.group(2)), t)
    t = re.sub(r"€\s*(%s)|(%s)\s*€" % (_NUM, _NUM), lambda m: "%s يورو" % (m.group(1) or m.group(2)), t)
    t = re.sub(r"£\s*(%s)|(%s)\s*£" % (_NUM, _NUM), lambda m: "%s جنيه إسترليني" % (m.group(1) or m.group(2)), t)
    t = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)", " إلى ", t)                          # 10-20 -> ten to twenty
    t = re.sub(r"(?<=\d):(?=\d)", " و ", t)                                    # 10:30 -> "ten and thirty" (simplified)
    t = re.sub(r"\s*&\s*", " و ", t)
    t = re.sub(r"(?<=\d)\s*\+\s*(?=\d)|(?<=\S)\s\+\s(?=\S)", " زائد ", t)
    t = re.sub(r"\s*=\s*", " يساوي ", t)

    def dec(m):
        whole, frac = re.split(r"[.,٫]", m.group(0))
        return "%s فاصلة %s" % (_number_words(whole), _number_words(frac) if frac[0] != "0" else _digits_one_by_one(frac))
    t = re.sub(r"\d+[.,٫]\d+", dec, t)
    t = re.sub(r"\d+", lambda m: _number_words(m.group(0)), t)
    return " ".join(t.split())
