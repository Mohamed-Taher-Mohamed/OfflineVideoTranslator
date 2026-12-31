"""Editing operations on the subtitle list (no GUI): split words into their own cues, merge, find/replace."""
import copy
import re
from typing import List, Optional

from . import subtitles as sub

MIN_PIECE = 0.04


def clone(cues: List[sub.Cue]) -> List[sub.Cue]:
    out = []
    for c in cues:
        d = copy.copy(c)
        d.raw = dict(getattr(c, "raw", {}))
        out.append(d)
    return out


def _piece(c, start, end, text, first):
    d = copy.copy(c)
    d.raw = {k: v for k, v in getattr(c, "raw", {}).items() if first or k != "dub_shift"}
    d.start, d.end, d.text = start, end, text
    d.orig_start, d.orig_end = start, end            # "reset timing" must not stretch a piece back over the others
    d.source_text = c.source_text if first else ""
    return d


def split_groups(c: sub.Cue, groups: List[List[str]]) -> List[sub.Cue]:
    """One cue per group of words. The times are an ESTIMATE shared out by text length (the translation has no
    word timings of its own); the user adjusts them against the video."""
    groups = [g for g in groups if g]
    if len(groups) < 2:
        return [c]
    sizes = [max(1, len(" ".join(g))) for g in groups]
    total, span = float(sum(sizes)), c.end - c.start
    out, t = [], c.start
    for i, g in enumerate(groups):
        end = c.end if i == len(groups) - 1 else max(t + MIN_PIECE, t + span * sizes[i] / total)
        out.append(_piece(c, t, max(end, t + MIN_PIECE), " ".join(g), i == 0))
        t = end
    return out


def separate_words(c: sub.Cue, first: int, last: int) -> List[sub.Cue]:
    """Words first..last (inclusive) become their own cue; what is before and after stays in separate cues."""
    w = c.text.split()
    return split_groups(c, [w[:first], w[first:last + 1], w[last + 1:]])


def every_n_words(c: sub.Cue, n: int) -> List[sub.Cue]:
    w = c.text.split()
    return split_groups(c, [w[i:i + n] for i in range(0, len(w), max(1, n))])


def merge(cues: List[sub.Cue]) -> sub.Cue:
    m = _piece(cues[0], cues[0].start, max(c.end for c in cues), " ".join(c.text.strip() for c in cues if c.text.strip()), True)
    m.source_text = " ".join(c.source_text.strip() for c in cues if c.source_text.strip())
    return m


def find_next(cues, needle: str, after: int) -> Optional[int]:
    n = len(cues)
    for k in range(1, n + 1):
        i = (after + k) % n
        if needle.lower() in cues[i].text.lower():
            return i
    return None


def replace_all(cues, needle: str, repl: str) -> int:
    count = 0
    if needle:
        pattern = re.compile(re.escape(needle), re.IGNORECASE)
        for c in cues:
            c.text, k = pattern.subn(lambda m: repl, c.text)
            count += k
    return count
