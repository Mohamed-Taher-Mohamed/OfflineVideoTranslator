"""Arabic text made speakable: exact expected spellings for numbers, symbols and annotations (read by a human reviewer)."""
import pytest

from ovt.dubbing.textnorm import int_to_arabic, speakable


@pytest.mark.parametrize("n, words", [
    (0, "صفر"), (5, "خمسة"), (11, "أحد عشر"), (12, "اثنا عشر"), (19, "تسعة عشر"), (20, "عشرون"), (21, "واحد وعشرون"),
    (25, "خمسة وعشرون"), (99, "تسعة وتسعون"), (100, "مئة"), (101, "مئة وواحد"), (200, "مئتان"), (300, "ثلاثمئة"),
    (999, "تسعمئة وتسعة وتسعون"), (1000, "ألف"), (1001, "ألف وواحد"), (2000, "ألفان"), (2024, "ألفان وأربعة وعشرون"),
    (3000, "ثلاثة آلاف"), (10000, "عشرة آلاف"), (11000, "أحد عشر ألف"), (100000, "مئة ألف"), (1500000, "مليون وخمسمئة ألف"),
    (2000000, "مليونان"), (3000000, "ثلاثة ملايين"), (2000000000, "ملياران"), (-7, "سالب سبعة")])
def test_cardinals(n, words):
    assert int_to_arabic(n) == words


def test_every_number_below_a_thousand_has_a_unique_spelling_without_gaps():
    seen = {}
    for n in range(0, 1000):
        w = int_to_arabic(n)
        assert w and w == " ".join(w.split()) and w not in seen.values(), n
        seen[n] = w


def test_numbers_symbols_and_digit_scripts_in_sentences():
    assert speakable("في 2024 ارتفع السعر 50% إلى 3.5 دولار") == "في ألفان وأربعة وعشرون ارتفع السعر خمسون في المئة إلى ثلاثة فاصلة خمسة دولار"
    assert speakable("اشترى ٣ كتب") == "اشترى ثلاثة كتب"                                       # Eastern Arabic digits
    assert speakable("اشترى ۴ كتب") == "اشترى أربعة كتب"                                       # Persian digits
    assert speakable("ثمنه 1,250 جنيه") == "ثمنه ألف ومئتان وخمسون جنيه"                         # thousands separator
    assert speakable("٣٫٥") == "ثلاثة فاصلة خمسة" and speakable("3.05") == "ثلاثة فاصلة صفر خمسة"
    assert speakable("25°C") == "خمسة وعشرون درجة مئوية" and speakable("٥٠٪") == "خمسون في المئة"
    assert speakable("5$") == "خمسة دولار" and speakable("$7") == "سبعة دولار" and speakable("9€") == "تسعة يورو"
    assert speakable("من 10-20 شخصا") == "من عشرة إلى عشرون شخصا"
    assert speakable("أ & ب") == "أ و ب" and speakable("2 + 3 = 5") == "اثنان زائد ثلاثة يساوي خمسة"
    assert speakable("رقم 0123456789") == "رقم صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة"      # leading zero: digit by digit
    assert speakable("007") == "صفر صفر سبعة" and speakable("1234567890123456") .count("واحد") == 2        # very long: digit by digit


def test_annotations_are_skipped_but_real_text_is_kept():
    for s in ("[موسيقى]", "(يضحك)", "♪ لالا ♪", "*تنهد*", "  [Applause]  ", "<i>", ""):
        assert speakable(s) == "", s
    assert speakable("نعم [يضحك] حسنا") == "نعم حسنا"
    assert speakable("قال (وهو يبتسم) مرحبا") == "قال (وهو يبتسم) مرحبا"                          # inline parentheses may be real speech
    assert speakable("  مرحبا   بكم\u200f ") == "مرحبا بكم"
    assert speakable("Hello Mr. Smith") == "Hello Mr. Smith"                                        # Latin words untouched


def test_the_subtitle_text_itself_is_never_changed_only_what_is_spoken(tmp_path):
    from ovt.dubbing.render import DubCue, VoiceSetting, render_track
    from test_dubbing import ToneEngine
    eng = ToneEngine()
    cues = [DubCue(1, 0.5, 4.0, "ثمنه 50% في 2024", "A"), DubCue(2, 5.0, 6.0, "[موسيقى]", "A")]
    cue_texts = [c.text for c in cues]
    r = render_track(cues, {"A": VoiceSetting("v1")}, eng, 8.0, tmp_path / "o.wav", tmp_path / "w")
    assert eng.calls[0][0] == "ثمنه خمسون في المئة في ألفان وأربعة وعشرون" and len(eng.calls) == 1        # spoken words reached the engine
    assert [c.text for c in cues] == cue_texts                                                           # the cue (subtitle) text is untouched
    assert [p.warning for p in sorted(r.placements, key=lambda p: p.index)][1] == "empty_text"          # the annotation cue is skipped, not spoken
    n = len(eng.calls)
    render_track(cues, {"A": VoiceSetting("v1")}, eng, 8.0, tmp_path / "o2.wav", tmp_path / "w")
    assert len(eng.calls) == n                                                                           # cached by the spoken text
