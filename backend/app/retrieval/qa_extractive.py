"""Span-level extractive answers for Video Q&A (``QA_EXTRACTIVE_MODE=span``).

The legacy answer is the first 100 characters of the row's OCR text (ASR only
when OCR is empty). The span mode looks at every evidence text attached to the
row, splits it into sentences/segments and returns the segment that covers the
most question words (accent-insensitive, so OCR without diacritics counts).
For quantity questions, digits break ties between equally relevant segments.
"""

from __future__ import annotations

import re

from backend.app.retrieval.qa_query_decomposition import QAQueryDecomposer
from backend.app.retrieval.vi_text import fold_diacritics, syllables

# A period between two digits belongs to the number ("24.000").
_SEGMENT_SPLIT = re.compile(r"(?:(?<!\d)\.|\.(?!\d)|[!?;\n|])+")
_QUANTITY = re.compile(r"\b(bao nhiêu|bao nhieu|mấy|may|số mấy|how many|how much|what number)\b")
_DECOMPOSER = QAQueryDecomposer()


def _folded(text: str) -> list[str]:
    return [fold_diacritics(token) for token in syllables(text)]


def best_evidence_span(question: str, evidences: list[str], max_chars: int = 100) -> str:
    """Best-matching evidence segment for ``question`` ('' when there is none)."""
    focus = _DECOMPOSER.decompose(question)["retrieval_query"] or question
    query = set(_folded(focus))
    wants_number = bool(_QUANTITY.search(question.casefold()))
    best_key, best_segment = None, ""
    for order, evidence in enumerate(evidences):
        for segment in _SEGMENT_SPLIT.split(evidence or ""):
            segment = segment.strip()
            if not segment:
                continue
            tokens = _folded(segment)
            coverage = len(query & set(tokens)) / len(query) if query else 0.0
            number = 1 if wants_number and any(ch.isdigit() for ch in segment) else 0
            key = (coverage, number, -order, -len(segment))
            if best_key is None or key > best_key:
                best_key, best_segment = key, segment
    if len(best_segment) <= max_chars:
        return best_segment
    folded_segment = fold_diacritics(best_segment.casefold())
    starts = [folded_segment.find(token) for token in query if token and token in folded_segment]
    start = max(0, min(starts) - 20) if starts else 0
    return best_segment[start:start + max_chars].strip()
