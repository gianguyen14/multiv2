"""Vietnamese text normalisation shared by lexical OCR/ASR scorers."""

from __future__ import annotations

import functools
import re
import unicodedata


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value or "")).strip().casefold()


_TONE_MARKS = "̣̀́̃̉"
# Old ("hoà", "thuỷ") and new ("hòa", "thủy") tone placement in open
# oa/oe/uy syllables are the same word; NFC keeps them distinct. Move the tone
# onto the final vowel so both spellings share one form.
_OLD_NEW_TONE = re.compile(rf"(o)([{_TONE_MARKS}])([ae])$|(u)([{_TONE_MARKS}])(y)$")


def unify_tone_placement(token: str) -> str:
    decomposed = unicodedata.normalize("NFD", token)
    moved = _OLD_NEW_TONE.sub(
        lambda m: (m.group(1) or m.group(4)) + (m.group(3) or m.group(6)) + (m.group(2) or m.group(5)),
        decomposed,
    )
    return unicodedata.normalize("NFC", moved)


@functools.lru_cache(maxsize=65536)
def fold_diacritics(token: str) -> str:
    """Strip Vietnamese diacritics (``đ`` -> ``d``) for accent-insensitive matching."""
    decomposed = unicodedata.normalize("NFD", token.replace("đ", "d"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def syllables(value: str) -> list[str]:
    """Normalised word tokens (Vietnamese syllables) with unified tone placement."""
    return [
        unify_tone_placement(token)
        for token in re.findall(r"[\w]+", normalize_text(value), flags=re.UNICODE)
    ]
