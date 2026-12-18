"""Voice control phrases (handled locally, never sent to the model)."""
from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_PUNCT = re.compile(r"[.,!?؟،؛:«»\"'()\[\]{}…\-–—_/\\]+")


def normalize(text: str) -> str:
    """Lowercase-ish, unify Persian letters, drop ZWNJ/diacritics/punctuation."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u200c", " ").replace("\u200f", "").replace("\u200e", "")
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "ه").replace("أ", "ا").replace("إ", "ا")
    text = _DIACRITICS.sub("", text)
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,        # deletion
                current[j - 1] + 1,     # insertion
                previous[j - 1] + (ca != cb),  # substitution
            ))
        previous = current
    return previous[-1]


RESET_PHRASES = (
    "از نو",
    "ازنو",
    "جلسه جدید",
    "جلسهی جدید",
    "جلسه نو",
    "جلسهی نو",
    "جلسه تازه",
    "شروع از نو",
)

# phrases this short must match exactly; longer ones tolerate one edit
_EXACT_ONLY = 6


def _near(actual: str, target: str) -> bool:
    if actual == target:
        return True
    return len(target) >= _EXACT_ONLY and abs(len(actual) - len(target)) <= 2 \
        and _edit_distance(actual, target) <= 1


def find_reset(text: str, phrases: tuple[str, ...] = RESET_PHRASES) -> str | None:
    """The reset phrase this utterance is, or None.

    A phrase counts when it is the whole utterance or sits at one of its edges
    («دیروز از نو», «از نو شروع کن»). Words before *and* after it mean it is
    part of a sentence («امروز از نو شروع کردم») and must not throw the answers
    away.
    """
    norm = normalize(text)
    if not norm:
        return None
    words = norm.split()
    for phrase in phrases:
        target = normalize(phrase)
        if not target:
            continue
        if _near(norm, target):
            return phrase
        tw = target.split()
        if len(words) > len(tw):
            if _near(" ".join(words[:len(tw)]), target) or \
                    _near(" ".join(words[-len(tw):]), target):
                return phrase
    return None


def is_reset(text: str, phrases: tuple[str, ...] = RESET_PHRASES) -> bool:
    """True only when the whole utterance is a reset keyword (or a near match).

    "امروز از نو شروع کنیم" is a sentence, not a command, so extra words mean
    False: the normalized utterance must be the phrase plus at most one typo.
    """
    return find_reset(text, phrases) is not None
