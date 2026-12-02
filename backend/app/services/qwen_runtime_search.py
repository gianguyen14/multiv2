"""Qwen3-VL packed-DB search provider for the operator API.

This provider serves ``/api/search`` from the verified AIC Qwen runtime DB:
a published FAISS generation (47,430 x 1024-d, normalized inner product) with
frame payloads plus released OCR/ASR spool evidence. It mirrors the verified
Hermes query runtime semantics:

- encode the query with Qwen3-VL-Embedding-2B (instruction + MRL truncation +
  float32 L2 normalization);
- FAISS inner-product recall of ``max(top_k * 2, 200)``;
- visual-score min-max normalization over the recalled set;
- lexical OCR/ASR hits mapped to their nearest indexed frame per video;
- deterministic fusion ``0.70 * visual + 0.18 * ocr + 0.12 * asr``;
- sort by ``(-score, video_id, frame_id)`` and rank the top-k.

The DB is opened read-only and is never copied, moved, rewritten or ingested.
``SEARCH_BACKEND=qwen3_vl`` is the canonical production/default selector;
SigLIP2 remains available only as explicit legacy mode.
"""

from __future__ import annotations

import bisect
import functools
import os
import re
import threading
import time
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from backend.app.embeddings.qwen3_vl import (
    DEFAULT_INSTRUCTION,
    Qwen3VlLocalEmbedder,
    resolve_model_dir,
    weights_available,
)
from backend.app.video.frame_index import load_current_frame_index
from backend.app.services.video_source import video_url_for
from backend.app.services.qa_answer_synthesizer import QAAnswerResult, QAAnswerSynthesizer

VISUAL_FUSION_WEIGHT = 0.70
OCR_FUSION_WEIGHT = 0.18
ASR_FUSION_WEIGHT = 0.12

_STOPWORDS = frozenset({
    "có", "là", "và", "của", "trong", "ở", "một", "những", "cho", "để", "với",
    "không", "đến", "các", "thì", "mà", "như", "the", "a", "an", "of", "in", "on", "to",
})

# Per-event candidate pool for TRAKE. A video can only be aligned if every
# event has a hit in it, so a shallow pool silently drops the right video.
TRAKE_EVENT_POOL = 100


def _align_video(event_rows: list[list[dict[str, Any]]]) -> tuple[float, list[dict[str, Any]]] | None:
    """Max-total-score sequence with strictly increasing frames (DP).

    ``event_rows[e]`` holds one video's candidate rows for event ``e``. Ties
    keep the earliest frames so the result is deterministic.
    """
    frame = "source_frame_index_zero_based"
    # best[i] = (total score, row chain) ending at candidate i of the current event
    previous: list[tuple[int, float, list[dict[str, Any]]]] = [(-1, 0.0, [])]
    for rows in event_rows:
        current: list[tuple[int, float, list[dict[str, Any]]]] = []
        for row in sorted(rows, key=lambda r: (int(r[frame]), -float(r["score"]))):
            position = int(row[frame])
            best = None
            for prev_pos, prev_total, prev_chain in previous:
                if prev_pos < position and (best is None or prev_total > best[0]):
                    best = (prev_total, prev_chain)
            if best is not None:
                current.append((position, best[0] + float(row["score"]), best[1] + [row]))
        if not current:
            return None
        previous = current
    total, chain = max(
        ((total, chain) for _, total, chain in previous),
        key=lambda item: (item[0], [-int(r[frame]) for r in item[1]]),
    )
    return total, chain


def align_trake_events(
    per_event: list[list[dict[str, Any]]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Pick the video whose best ordered event chain has the highest total score.

    Every event must be matched inside the same video at strictly increasing
    frames. Ties between videos fall back to ``video_id`` for determinism.
    """
    if not per_event:
        return None
    videos = set.intersection(*({row["video_id"] for row in rows} for rows in per_event))
    best: tuple[float, str, list[dict[str, Any]]] | None = None
    for video in sorted(videos):
        aligned = _align_video(
            [[row for row in rows if row["video_id"] == video] for rows in per_event]
        )
        if aligned is not None and (best is None or aligned[0] > best[0]):
            best = (aligned[0], video, aligned[1])
    if best is None:
        return None
    return best[1], best[2]


QWEN_BACKEND_NAMES = {"qwen3_vl", "qwen3_vl_embedding_2b", "qwen3-vl-embedding-2b"}


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value or "")).strip().casefold()


_TONE_MARKS = "\u0300\u0301\u0303\u0309\u0323"
# Old ("hoà", "thuỷ") and new ("hòa", "thủy") tone placement in open
# oa/oe/uy syllables are the same word; NFC keeps them distinct. Move the tone
# onto the final vowel so both spellings share one form.
_OLD_NEW_TONE = re.compile(rf"(o)([{_TONE_MARKS}])([ae])$|(u)([{_TONE_MARKS}])(y)$")


def _unify_tone_placement(token: str) -> str:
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


def content_tokens(value: str) -> list[str]:
    tokens = (
        _unify_tone_placement(token)
        for token in re.findall(r"[\w]+", normalize_text(value), flags=re.UNICODE)
    )
    return [token for token in tokens if token not in _STOPWORDS]


def prepare_lexical_record(tokens: list[str]) -> dict[str, Any]:
    """Token features used by ``_prepared_lexical_score``, built once per text."""
    by_fold: dict[str, set[str]] = defaultdict(set)
    for token in tokens:
        by_fold[fold_diacritics(token)].add(token)
    return {
        "tokens": tuple(tokens),
        "token_set": frozenset(tokens),
        # Distinct text tokens grouped by their diacritic-folded form, for
        # accent-insensitive matching (e.g. OCR that lost its diacritics).
        "by_fold": {key: frozenset(values) for key, values in by_fold.items()},
    }


def _matched_count(query_set: set[str], record: dict[str, Any]) -> int:
    """One-to-one count of query tokens matched in the text.

    Exact matches first. Then an accented query token may use the text's
    unaccented spelling, and an unaccented query token may use one accented
    text token. Each text token is consumed once, so "bán bạn bàn" cannot all
    match a single "ban". Two differently accented tokens never match.
    The two cross-accent cases draw on disjoint text tokens, so this greedy
    pass yields the maximum matching.
    """
    token_set = record["token_set"]
    used: set[str] = set()
    matched = 0
    pending = []
    for token in sorted(query_set):
        if token in token_set:
            used.add(token)
            matched += 1
        else:
            pending.append(token)
    for token in pending:
        folded = fold_diacritics(token)
        for candidate in sorted(record["by_fold"].get(folded, ())):
            if candidate in used:
                continue
            if token == folded or candidate == folded:
                used.add(candidate)
                matched += 1
                break
    return matched


def _pair_matches(query_token: str, text_token: str) -> bool:
    if query_token == text_token:
        return True
    folded_query = fold_diacritics(query_token)
    folded_text = fold_diacritics(text_token)
    if folded_query != folded_text:
        return False
    return folded_query == query_token or folded_text == text_token


def _contains_phrase(query_tokens: list[str], text_tokens: tuple[str, ...]) -> bool:
    """Whole-token consecutive match, so "ba con" does not match "ba conan"."""
    width = len(query_tokens)
    for offset in range(len(text_tokens) - width + 1):
        if all(
            _pair_matches(query_tokens[i], text_tokens[offset + i]) for i in range(width)
        ):
            return True
    return False


def lexical_score(query: str, text: str) -> float:
    """Dice-coefficient / phrase lexical overlap used by the verified runtime."""
    query_tokens = content_tokens(query)
    return _prepared_lexical_score(
        query_tokens, set(query_tokens), prepare_lexical_record(content_tokens(text))
    )


def _prepared_lexical_score(
    query_tokens: list[str],
    query_set: set[str],
    record: dict[str, Any],
) -> float:
    """Lexical score using record features prepared once at load time."""
    token_set = record["token_set"]
    if not query_set or not token_set:
        return 0.0
    matched = _matched_count(query_set, record)
    if not matched:
        return 0.0
    dice = 2.0 * matched / (len(query_set) + len(token_set))
    phrase = (
        1.0
        if len(query_tokens) >= 2 and _contains_phrase(query_tokens, record["tokens"])
        else 0.0
    )
    return min(1.0, max(dice, phrase))


def build_timeline(payloads: Mapping[str, dict[str, Any]]):
    rows: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for uid, payload in payloads.items():
        timestamp = payload.get("timestamp_seconds")
        if timestamp is not None:
            rows[payload["video_id"]].append((float(timestamp), uid))
    for values in rows.values():
        values.sort()
    return rows


def nearest_uid(timeline, video_id: str, timestamp: float) -> Optional[str]:
    values = timeline.get(video_id)
    if not values:
        return None
    position = bisect.bisect_left(values, (float(timestamp), ""))
    options = []
    if position < len(values):
        options.append(values[position])
    if position:
        options.append(values[position - 1])
    return min(options, key=lambda item: abs(item[0] - float(timestamp)))[1]


def _best_text_evidence(
    hits: list[tuple[str, tuple[float, str]]],
    payloads: Mapping[str, dict[str, Any]],
) -> dict[str, tuple[float, str, str]]:
    """Best per-video (score, raw_text, hit_frame_uid) from uid-keyed text hits."""
    best: dict[str, tuple[float, str, str]] = {}
    for uid, (score, text) in hits:
        payload = payloads.get(uid)
        if payload is None:
            continue
        video_id = str(payload.get("video_id", ""))
        if video_id not in best or score > best[video_id][0]:
            best[video_id] = (float(score), text, uid)
    return best


def _attach_video_evidence(
    row: dict[str, Any],
    video_ocr: dict[str, tuple[float, str, str]],
    video_asr: dict[str, tuple[float, str, str]],
    payloads: Mapping[str, dict[str, Any]],
) -> None:
    """Attach additive per-video evidence fields to a result row."""
    video_id = str(row.get("video_id", ""))
    for prefix, best in (("ocr", video_ocr), ("asr", video_asr)):
        entry = best.get(video_id)
        if entry is None:
            row[f"video_{prefix}_score"] = 0.0
            row[f"{prefix}_hit_frame_uid"] = None
            row[f"{prefix}_hit_timestamp_seconds"] = None
            row[f"video_{prefix}_evidence"] = ""
            continue
        score, text, uid = entry
        row[f"video_{prefix}_score"] = float(score)
        row[f"{prefix}_hit_frame_uid"] = uid
        payload = payloads.get(uid, {})
        row[f"{prefix}_hit_timestamp_seconds"] = payload.get("timestamp_seconds")
        row[f"video_{prefix}_evidence"] = text


class QwenRuntimeSearch:
    """Serves text queries against the Qwen3-VL packed DB using runtime semantics."""

    def __init__(
        self,
        processed_root=None,
        *,
        model_dir=None,
        encoder_factory=None,
        instruction: str = DEFAULT_INSTRUCTION,
        enable_ocr: bool = True,
        enable_asr: bool = True,
    ):
        value = processed_root or os.getenv("VIDEO_PROCESSED_ROOT")
        self.processed_root = Path(value) if value else None
        self.model_dir = Path(resolve_model_dir(model_dir))
        self.instruction = instruction
        self.answer_synthesizer = QAAnswerSynthesizer.from_env()
        self.enable_ocr = enable_ocr and os.getenv("SEARCH_ENABLE_OCR", "true").lower() == "true"
        self.enable_asr = enable_asr and os.getenv("SEARCH_ENABLE_ASR", "true").lower() == "true"
        self.encoder_factory = encoder_factory or (
            lambda: Qwen3VlLocalEmbedder(model_dir=self.model_dir, instruction=self.instruction)
        )
        self._lock = threading.Lock()
        self._bundle = None
        self._encoder = None
        self._ocr_records = []
        self._asr_records = []
        self._timeline = {}
        self._dimension = None
        self._generation_id = None
        self._validated_generation_id = None
        self.last_query_plan = None
        self.last_query_metrics = {}

    @property
    def configured(self) -> bool:
        return self.processed_root is not None

    def _index_root(self) -> Path:
        return self.processed_root / "index"

    def _ocr_root(self) -> Path:
        return self.processed_root / "ocr"

    def _asr_root(self) -> Path:
        return self.processed_root / "asr"

    def _load_evidence_rows(self, root: Path, kind: str) -> list[dict[str, Any]]:
        rows = []
        if not root.is_dir():
            return rows
        for path in sorted(root.glob("*.json")):
            try:
                records = path.read_text(encoding="utf-8")
            except OSError:
                continue
            import json

            try:
                parsed = json.loads(records)
            except ValueError:
                continue
            if not isinstance(parsed, list):
                continue
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                if kind == "ocr":
                    text = row.get("normalized_text") or row.get("raw_text", "")
                    timestamp = float(row.get("timestamp_seconds") or 0.0)
                    raw = row.get("raw_text", "")
                else:
                    text = (
                        row.get("normalized_transcript")
                        or row.get("normalized_text")
                        or row.get("raw_transcript", "")
                    )
                    start = float(row.get("start_seconds") or 0.0)
                    end = float(row.get("end_seconds") or 0.0)
                    timestamp = (start + end) / 2.0
                    raw = row.get("raw_transcript") or row.get("raw_text", "")
                normalized = normalize_text(text)
                rows.append({
                    "video_id": str(row.get("video_id", "")),
                    "timestamp_seconds": timestamp,
                    "text": normalized,
                    "raw_text": raw,
                    **prepare_lexical_record(content_tokens(normalized)),
                })
        return rows

    def _initialize(self) -> None:
        if self._bundle is not None:
            return
        if not self.configured:
            raise RuntimeError("VIDEO_PROCESSED_ROOT is not configured")
        with self._lock:
            if self._bundle is not None:
                return
            bundle = load_current_frame_index(self._index_root())
            encoder_identity = bundle.metadata.get("encoder_identity") or {}
            backend_name = str(encoder_identity.get("backend", "")).lower()
            if backend_name not in QWEN_BACKEND_NAMES:
                raise RuntimeError(
                    "refusing to serve a non-Qwen index with the qwen3_vl encoder: "
                    f"index encoder backend is {backend_name!r}"
                )
            payloads = bundle.resolver.payloads
            self._bundle = bundle
            self._timeline = build_timeline(payloads)
            self._dimension = int(bundle.metadata["embedding_dim"])
            self._generation_id = bundle.metadata["generation_id"]
            self._encoder = self.encoder_factory()
            if self.enable_ocr:
                self._ocr_records = self._load_evidence_rows(self._ocr_root(), "ocr")
            if self.enable_asr:
                self._asr_records = self._load_evidence_rows(self._asr_root(), "asr")

    def status(self) -> dict[str, Any]:
        from backend.app.services.video_source import video_url_for

        initialized = self._bundle is not None
        return {
            "backend": "qwen3_vl",
            "configured": self.configured,
            "initialized": initialized,
            "processed_root": str(self.processed_root) if self.processed_root else None,
            "model_dir": str(self.model_dir),
            "generation_id": self._generation_id if initialized else None,
            "dimension": self._dimension if initialized else None,
            "ocr_records": len(self._ocr_records) if initialized else 0,
            "asr_records": len(self._asr_records) if initialized else 0,
            "weights_present": weights_available(self.model_dir),
            "capabilities": {
                "kis": True,
                "qa": True,
                "trake": True,
                "image": False,
                "thumbnails": False,
                "raw_video_preview": bool(video_url_for("status")),
            },
        }

    def readiness(self) -> dict[str, Any]:
        if not self.configured:
            return {"ready": False, "reason": "VIDEO_PROCESSED_ROOT is not configured"}
        try:
            from backend.app.video.frame_index import current_generation_id

            generation_id = current_generation_id(self._index_root())
            if not generation_id:
                return {"ready": False, "reason": "CURRENT index generation is missing"}
            # Model availability is intentionally checked on every readiness poll.
            # Generation validation may be cached, but a vanished model mount must
            # immediately make the service not-ready.
            if not weights_available(self.model_dir):
                return {"ready": False, "reason": "Qwen3-VL model weights are not available"}
            if generation_id == self._validated_generation_id:
                return {"ready": True, "generation_id": generation_id}
            bundle = load_current_frame_index(self._index_root())
            encoder_identity = bundle.metadata.get("encoder_identity") or {}
            if str(encoder_identity.get("backend", "")).lower() not in QWEN_BACKEND_NAMES:
                return {"ready": False, "reason": "active generation is not a Qwen3-VL index"}
            if int(bundle.metadata["embedding_dim"]) <= 0:
                return {"ready": False, "reason": "invalid embedding dimension"}
            self._validated_generation_id = generation_id
            return {"ready": True, "generation_id": generation_id}
        except Exception as exc:
            return {"ready": False, "reason": f"invalid search artifacts: {type(exc).__name__}"}

    def _top_text_hits(self, query: str, records: list[dict[str, Any]], limit: int = 500):
        query_tokens = content_tokens(query)
        query_set = set(query_tokens)
        best: dict[str, tuple[float, str]] = {}
        for row in records:
            score = _prepared_lexical_score(query_tokens, query_set, row)
            if score <= 0.0:
                continue
            uid = nearest_uid(self._timeline, row["video_id"], row["timestamp_seconds"])
            if uid is not None and (uid not in best or score > best[uid][0]):
                best[uid] = (score, row["raw_text"])
        return sorted(best.items(), key=lambda item: (-item[1][0], item[0]))[:limit]

    @staticmethod
    def _minmax(values: list[float]) -> list[float]:
        if not values:
            return []
        lo, hi = min(values), max(values)
        if hi == lo:
            return [1.0 if hi > 0 else 0.0 for _ in values]
        return [(value - lo) / (hi - lo) for value in values]

    def search_single(self, query: str, top_k: int = 100) -> list[dict[str, Any]]:
        """Runs one text query with the exact verified runtime semantics."""
        self._initialize()
        bundle = self._bundle
        assert bundle is not None and self._encoder is not None
        dimension = self._dimension
        assert dimension is not None

        vector = self._encoder.encode_query(query, dimension)
        recall_k = min(max(top_k * 2, 200), int(bundle.index.index.ntotal))
        hits = bundle.index.search(vector, recall_k)

        payloads = bundle.resolver.payloads
        visual = []
        for hit in hits:
            uid = str(hit["frame_id"])
            payload = payloads.get(uid)
            if payload is not None:
                visual.append((uid, float(hit["score"])))

        ocr = self._top_text_hits(query, self._ocr_records) if self.enable_ocr else []
        asr = self._top_text_hits(query, self._asr_records) if self.enable_asr else []

        all_uids = {uid for uid, _ in visual} | {uid for uid, _ in ocr} | {uid for uid, _ in asr}
        visual_map = dict(visual)
        ocr_map = {uid: value for uid, value in ocr}
        asr_map = {uid: value for uid, value in asr}
        vnorm = dict(
            zip(
                (uid for uid, _ in visual),
                self._minmax([score for _, score in visual]),
            )
        )

        # Per-video best text evidence (additive; ranking is unchanged). This
        # exposes OCR/ASR matches that belong to a video but occur on a frame
        # other than the one being displayed, so the operator never sees a
        # bare 0.0 while the video actually contains matching evidence.
        video_ocr = _best_text_evidence(ocr, payloads)
        video_asr = _best_text_evidence(asr, payloads)

        rows = []
        for uid in all_uids:
            payload = payloads[uid]
            ocr_score, ocr_text = ocr_map.get(uid, (0.0, ""))
            asr_score, asr_text = asr_map.get(uid, (0.0, ""))
            fused = (
                VISUAL_FUSION_WEIGHT * vnorm.get(uid, 0.0)
                + OCR_FUSION_WEIGHT * ocr_score
                + ASR_FUSION_WEIGHT * asr_score
            )
            source_index = int(payload["source_frame_index_zero_based"])
            row = {
                "video_id": payload["video_id"],
                "frame_id": int(payload.get("submission_frame_id", source_index)),
                "source_frame_index_zero_based": source_index,
                "frame_uid": uid,
                "timestamp_seconds": payload.get("timestamp_seconds"),
                "score": float(fused),
                "visual_score": float(visual_map.get(uid, 0.0)),
                "ocr_score": float(ocr_score),
                "asr_score": float(asr_score),
                "ocr_evidence": ocr_text,
                "asr_evidence": asr_text,
                "video_url": video_url_for(payload["video_id"]),
            }
            _attach_video_evidence(row, video_ocr, video_asr, payloads)
            rows.append(row)
        rows.sort(key=lambda row: (-row["score"], row["video_id"], row["frame_id"]))
        rows = rows[: int(top_k)]
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        return rows

    @staticmethod
    def _qa_answer(row: dict[str, Any]) -> str:
        """Answer a Q&A row from its top OCR/ASR evidence (100-char cap)."""
        evidence = (row.get("ocr_evidence") or row.get("asr_evidence") or "").strip()
        if not evidence:
            row["answer_backend"] = "extractive"
            row["answer_model"] = "none"
            row["answer_status"] = "no_evidence"
            return ""
        row["answer_backend"] = "extractive"
        row["answer_model"] = "none"
        row["answer_status"] = "disabled"
        return evidence[:100]

    def search_trake(self, events: list[str], top_k: int = 100) -> list[dict[str, Any]]:
        """Ordered TRAKE: query each event, then enforce one video + increasing frames."""
        self._initialize()
        events = [event for event in events if isinstance(event, str) and event.strip()]
        if not events:
            raise ValueError("TRAKE requires a non-empty ordered events list")

        per_event = [
            self.search_single(event, top_k=max(TRAKE_EVENT_POOL, top_k))
            for event in events
        ]

        aligned = align_trake_events(per_event)
        if aligned is None:
            raise ValueError(
                "TRAKE: no single video covers every event in increasing frame order"
            )
        best_video, best_sequence = aligned

        # Submission frame IDs, same as KIS rows (honours FrameIdPolicy).
        frame_ids = [int(item["frame_id"]) for item in best_sequence]
        first = best_sequence[0]
        row = {
            "video_id": best_video,
            "frame_id": frame_ids[0],
            "frame_ids": frame_ids,
            "source_frame_index_zero_based": int(first["source_frame_index_zero_based"]),
            "frame_uid": first["frame_uid"],
            "timestamp_seconds": best_sequence[0].get("timestamp_seconds"),
            "score": float(sum(item["score"] for item in best_sequence) / len(best_sequence)),
            "visual_score": float(sum(item["visual_score"] for item in best_sequence) / len(best_sequence)),
            "ocr_score": float(sum(item["ocr_score"] for item in best_sequence) / len(best_sequence)),
            "asr_score": float(sum(item["asr_score"] for item in best_sequence) / len(best_sequence)),
            "events": [{"frame_id": frame_id} for frame_id in frame_ids],
            "video_url": video_url_for(best_video),
        }
        # Additive per-video text evidence: pick strongest OCR/ASR hit across
        # every event row chosen for this video.
        for prefix in ("ocr", "asr"):
            hit_rows = [r for r in best_sequence if float(r.get(f"video_{prefix}_score") or 0.0) > 0.0]
            if hit_rows:
                top = max(hit_rows, key=lambda r: float(r[f"video_{prefix}_score"]))
                row[f"video_{prefix}_score"] = float(top[f"video_{prefix}_score"])
                row[f"{prefix}_hit_frame_uid"] = top.get(f"{prefix}_hit_frame_uid")
                row[f"{prefix}_hit_timestamp_seconds"] = top.get(f"{prefix}_hit_timestamp_seconds")
                row[f"video_{prefix}_evidence"] = top.get(f"video_{prefix}_evidence", "")
            else:
                row[f"video_{prefix}_score"] = 0.0
                row[f"{prefix}_hit_frame_uid"] = None
                row[f"{prefix}_hit_timestamp_seconds"] = None
                row[f"video_{prefix}_evidence"] = ""
        return [row]

    def handle(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """Serves ``POST /api/search`` request payloads with explicit capability errors."""
        query_type = request.get("query_type", "kis")
        top_k = int(request.get("top_k", 100))
        started = time.perf_counter()

        if query_type == "trake":
            events = request.get("events")
            if not isinstance(events, list) or not events:
                raise ValueError("TRAKE requires a non-empty ordered events list")
            results = self.search_trake(events, top_k=top_k)
        elif query_type in ("kis", "qa"):
            query = request.get("query", "")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query is required")
            results = self.search_single(query, top_k=top_k)
            if query_type == "qa":
                remote_limit = self.answer_synthesizer.remote_top_n
                for rank, row in enumerate(results, 1):
                    fallback = self._qa_answer(row)
                    evidence = []
                    for key, label in (("ocr_evidence", "ocr"), ("asr_evidence", "asr"),
                                        ("video_ocr_evidence", "video_ocr"), ("video_asr_evidence", "video_asr")):
                        text = str(row.get(key) or "").strip()
                        if text:
                            evidence.append({"id": label, "text": text})
                    if rank <= remote_limit:
                        synthesis = self.answer_synthesizer.synthesize(query, evidence, fallback=fallback)
                    else:
                        # Hard budget: rows beyond QA_ANSWER_REMOTE_TOP_N stay
                        # deterministically extractive; no remote request is made.
                        synthesis = QAAnswerResult(fallback, "extractive", "none", "disabled")
                    row["answer"] = synthesis.answer
                    row["answer_backend"] = synthesis.backend
                    row["answer_model"] = synthesis.model
                    row["answer_status"] = synthesis.status
        elif query_type == "image":
            raise RuntimeError(
                "image search is not supported by the qwen3_vl backend; "
                "the packed DB is a text-query frame index"
            )
        else:
            raise ValueError(f"unsupported query_type: {query_type}")

        self.last_query_metrics = {
            "backend": "qwen3_vl",
            "generation_id": self._generation_id,
            "total_query_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
        return results

    def search_image(self, image_or_path, top_k=100, deduplicate=True):
        """Image queries are outside the verified text runtime contract."""
        raise RuntimeError(
            "image search is not supported by the qwen3_vl backend; "
            "the packed DB is a text-query frame index"
        )
