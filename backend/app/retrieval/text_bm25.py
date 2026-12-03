"""BM25 over OCR/ASR text records with Vietnamese-aware terms.

Terms per text are its syllables, adjacent-syllable bigrams (cheap stand-in for
compound words and phrase order) and joins of up to four adjacent syllables
that each contain a digit (``79h 6072`` -> ``79h6072``), so licence plates and
codes match however OCR split them.

No stopword list: inverse document frequency down-weights broadcast overlays
and very common syllables, and keeps meaningful ones such as ``không``.

Diacritics: an accented query term also matches its unaccented spelling (text
that lost its diacritics), an unaccented query term matches any accented
spelling, and two differently accented terms never match.

``search`` returns scores in [0, 1] on an absolute scale: each query term can
contribute at most the IDF of a corpus-unique term, so a text containing every
query term once (at average length) as rare terms scores about 1, a partial
match stays proportionally lower, and a query made only of ubiquitous terms
(channel overlays) scores near 0 instead of being stretched to 1.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import pairwise

from backend.app.retrieval.vi_text import fold_diacritics

MAX_JOIN = 4  # plates and codes OCR split into up to this many fragments


def _has_digit(token: str) -> bool:
    return any(ch.isdigit() for ch in token)


def text_terms(tokens: list[str]) -> list[str]:
    terms = list(tokens)
    for left, right in pairwise(tokens):
        terms.append(f"{left} {right}")
    for start in range(len(tokens)):
        for end in range(start + 1, min(start + MAX_JOIN, len(tokens))):
            if not (_has_digit(tokens[end - 1]) and _has_digit(tokens[end])):
                break
            terms.append("".join(tokens[start:end + 1]))
    return terms


def _fold_term(term: str) -> str:
    return " ".join(fold_diacritics(part) for part in term.split(" "))


class TextEvidenceIndex:
    """Inverted BM25 index over tokenised text records."""

    def __init__(self, documents: Iterable[list[str]], *, k1: float = 1.2, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_lengths: list[int] = []
        by_fold: dict[str, set[str]] = defaultdict(set)
        for doc_id, tokens in enumerate(documents):
            self.doc_lengths.append(len(tokens))
            for term, freq in Counter(text_terms(tokens)).items():
                self.postings[term].append((doc_id, freq))
                by_fold[_fold_term(term)].add(term)
        self.by_fold = {key: frozenset(values) for key, values in by_fold.items()}
        self.size = len(self.doc_lengths)
        self.avg_length = (sum(self.doc_lengths) / self.size) if self.size else 0.0
        # IDF of a term that occurs in exactly one document: the unit of the
        # absolute score scale.
        self.unit_idf = math.log(1.0 + (self.size - 0.5) / 1.5) if self.size else 0.0

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.size - df + 0.5) / (df + 0.5))

    def _variants(self, term: str) -> set[str]:
        """Index terms a query term may match (see module docstring)."""
        folded = _fold_term(term)
        if folded == term:
            return set(self.by_fold.get(term, ())) | ({term} if term in self.postings else set())
        variants = {term} if term in self.postings else set()
        if folded in self.postings:
            variants.add(folded)
        return variants

    def search(self, tokens: list[str]) -> dict[int, float]:
        """Normalised BM25 score per matching document id."""
        if not self.size or not tokens:
            return {}
        scores: dict[int, float] = defaultdict(float)
        ceiling = 0.0
        for term in dict.fromkeys(text_terms(tokens)):
            variants = self._variants(term)
            weight = max((self.idf(v) for v in variants), default=self.idf(term))
            ceiling += max(weight, self.unit_idf)
            best: dict[int, float] = {}
            for variant in variants:
                idf = self.idf(variant)
                for doc_id, freq in self.postings[variant]:
                    length = self.doc_lengths[doc_id]
                    relative = length / self.avg_length if self.avg_length else 1.0
                    norm = self.k1 * (1.0 - self.b + self.b * relative)
                    value = idf * freq * (self.k1 + 1.0) / (freq + norm)
                    if value > best.get(doc_id, 0.0):
                        best[doc_id] = value
            for doc_id, value in best.items():
                scores[doc_id] += value
        if ceiling <= 0.0:
            return {}
        return {doc_id: min(1.0, value / ceiling) for doc_id, value in scores.items() if value > 0.0}
