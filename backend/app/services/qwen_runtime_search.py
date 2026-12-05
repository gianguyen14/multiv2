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
import os
import threading
import time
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
from backend.app.retrieval.dense_refine import (
    dense_refine_config_from_env,
    refine_rows,
    refine_trake_frames,
)
from backend.app.retrieval.fusion_ranking import (
    DEFAULT_WEIGHTS,
    boost_neighbors,
    diversify_rows,
    fuse_scores,
    normalize_visual,
    ranking_config_from_env,
)
from backend.app.retrieval.qa_extractive import best_evidence_span
from backend.app.retrieval.qa_query_decomposition import QAQueryDecomposer
from backend.app.retrieval.text_bm25 import TextEvidenceIndex
from backend.app.retrieval.trake_paths import (
    TrakePathConfig,
    fill_missing_frames,
    rank_trake_alignments,
)
from backend.app.retrieval.vi_text import (  # noqa: F401  (re-exported)
    fold_diacritics,
    normalize_text,
    syllables,
    unify_tone_placement,
)
from backend.app.services.qa_answer_synthesizer import (
    QAAnswerResult,
    QAAnswerSynthesizer,
)
from backend.app.services.qa_vlm import (
    LocalVisionChat,
    answer_rows,
    frame_context,
    qa_vlm_config_from_env,
)
from backend.app.services.video_source import video_url_for
from backend.app.video.frame_index import load_current_frame_index

VISUAL_FUSION_WEIGHT, OCR_FUSION_WEIGHT, ASR_FUSION_WEIGHT = DEFAULT_WEIGHTS

_STOPWORDS = frozenset({
    "có", "là", "và", "của", "trong", "ở", "một", "những", "cho", "để", "với",
    "không", "đến", "các", "thì", "mà", "như", "the", "a", "an", "of", "in", "on", "to",
})

# Per-event candidate pool for TRAKE. A video can only be aligned if every
# event has a hit in it, so a shallow pool silently drops the right video.
TRAKE_EVENT_POOL = 100


def align_trake_events(
    per_event: list[list[dict[str, Any]]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Best full alignment (every event matched), or ``None``.

    Kept for callers of the original single-result API; ``rank_trake_alignments``
    returns every ranked alignment.
    """
    ranked = rank_trake_alignments(
        per_event, TrakePathConfig(paths_per_video=1, allow_misses=False), limit=1
    )
    if not ranked:
        return None
    return ranked[0].video_id, ranked[0].matched


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value in (None, "") else float(value)


def trake_config_from_env() -> TrakePathConfig:
    """TRAKE path settings; ranking-changing knobs default to off."""
    return TrakePathConfig(
        paths_per_video=int(_env_float("TRAKE_PATHS_PER_VIDEO", 3)),
        allow_misses=os.getenv("TRAKE_ALLOW_MISSES", "true").lower() == "true",
        miss_penalty=_env_float("TRAKE_MISS_PENALTY", 0.35),
        gap_penalty_per_s=_env_float("TRAKE_GAP_PENALTY_PER_S", 0.0),
        max_gap_s=_env_float("TRAKE_MAX_GAP_S", 0.0),
        normalize_events=os.getenv("TRAKE_EVENT_NORMALIZE", "false").lower() == "true",
    )


QWEN_BACKEND_NAMES = {"qwen3_vl", "qwen3_vl_embedding_2b", "qwen3-vl-embedding-2b"}


def content_tokens(value: str) -> list[str]:
    return [token for token in syllables(value) if token not in _STOPWORDS]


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


ASR_SPAN_PAD_S = 2.0


def build_frame_lookup(payloads: Mapping[str, dict[str, Any]]) -> dict[tuple[str, int], str]:
    """(video_id, source frame index) -> indexed frame uid."""
    lookup = {}
    for uid, payload in payloads.items():
        index = payload.get("source_frame_index_zero_based")
        if index is not None:
            lookup[(str(payload["video_id"]), int(index))] = uid
    return lookup


def span_uids(timeline, video_id: str, start: float, end: float) -> list[str]:
    """Indexed frame uids of ``video_id`` with start <= timestamp <= end."""
    values = timeline.get(video_id)
    if not values:
        return []
    low = bisect.bisect_left(values, (float(start), ""))
    high = bisect.bisect_right(values, (float(end), "\uffff"))
    return [uid for _, uid in values[low:high]]


def text_record_uids(record: dict[str, Any], timeline, frame_lookup) -> list[str]:
    """Frames a text record supports (``SEARCH_TEXT_SCORING=v2``).

    OCR: its own frame when that frame is indexed. ASR: every indexed frame
    within the segment padded by ``ASR_SPAN_PAD_S``. Otherwise the indexed
    frame nearest to the record's timestamp.
    """
    video_id = record["video_id"]
    if record.get("source_index") is not None:
        uid = frame_lookup.get((video_id, int(record["source_index"])))
        if uid is not None:
            return [uid]
    if record.get("start") is not None and record.get("end") is not None:
        uids = span_uids(timeline, video_id, record["start"] - ASR_SPAN_PAD_S, record["end"] + ASR_SPAN_PAD_S)
        if uids:
            return uids
    uid = nearest_uid(timeline, video_id, record["timestamp_seconds"])
    return [] if uid is None else [uid]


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


def _trake_positions(path, positions) -> tuple[list[int], int, float | None]:
    """(submission frame IDs, first event's source index, first event's timestamp).

    ``positions`` holds (source index, timestamp) per event, ``None`` for a miss.
    Misses are interpolated on zero-based source indices and the FrameIdPolicy
    offset is applied afterwards, so a clamped frame is still a valid ID.
    """
    matched = path.matched[0]
    offset = int(matched["frame_id"]) - int(matched["source_frame_index_zero_based"])
    sources = fill_missing_frames([None if item is None else int(item[0]) for item in positions])
    if positions[0] is not None:
        timestamp = positions[0][1]
    else:  # interpolated first event: scale a matched frame's time to the new index
        index, timestamp = next(item for item in positions if item is not None)
        if timestamp is not None and int(index) > 0:
            timestamp = float(timestamp) * sources[0] / int(index)
    return [source + offset for source in sources], sources[0], timestamp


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
        self.trake_config = trake_config_from_env()
        self.ranking_config = ranking_config_from_env()
        self.dense_config = dense_refine_config_from_env()
        self.qa_decompose = os.getenv("SEARCH_QA_DECOMPOSE", "false").lower() == "true"
        self.qa_extractive_mode = os.getenv("QA_EXTRACTIVE_MODE", "legacy").strip().lower()
        if self.qa_extractive_mode not in ("legacy", "span"):
            raise ValueError(f"QA_EXTRACTIVE_MODE must be legacy or span, not {self.qa_extractive_mode!r}")
        self.text_scoring = os.getenv("SEARCH_TEXT_SCORING", "legacy").strip().lower()
        if self.text_scoring not in ("legacy", "v2"):
            raise ValueError(f"SEARCH_TEXT_SCORING must be legacy or v2, not {self.text_scoring!r}")
        self._text_indexes: dict[str, TextEvidenceIndex] = {}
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
        self.qa_vlm_config = qa_vlm_config_from_env()
        self.vlm_ask = (LocalVisionChat(self.qa_vlm_config.model_dir)
                        if self.qa_vlm_config.enabled else None)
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
                    source_index = row.get("source_frame_index_zero_based")
                    extra = {"source_index": None if source_index is None else int(source_index)}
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
                    extra = {"start": start, "end": end}
                normalized = normalize_text(text)
                rows.append({
                    "video_id": str(row.get("video_id", "")),
                    "timestamp_seconds": timestamp,
                    "text": normalized,
                    "raw_text": raw,
                    **prepare_lexical_record(content_tokens(normalized)),
                    **extra,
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
            if self.text_scoring == "v2":
                frame_lookup = build_frame_lookup(payloads)
                for kind, records in (("ocr", self._ocr_records), ("asr", self._asr_records)):
                    for record in records:
                        record["uids"] = text_record_uids(record, self._timeline, frame_lookup)
                    self._text_indexes[kind] = TextEvidenceIndex(
                        syllables(record["text"]) for record in records
                    )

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

    def _top_text_hits(self, query: str, records: list[dict[str, Any]], limit: int = 500, kind: str = ""):
        if self.text_scoring == "v2" and kind in self._text_indexes:
            return self._top_text_hits_v2(query, records, kind, limit)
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

    def _top_text_hits_v2(self, query: str, records: list[dict[str, Any]], kind: str, limit: int):
        best: dict[str, tuple[float, str]] = {}
        for doc_id, score in self._text_indexes[kind].search(syllables(query)).items():
            record = records[doc_id]
            for uid in record["uids"]:
                if uid not in best or score > best[uid][0]:
                    best[uid] = (score, record["raw_text"])
        return sorted(best.items(), key=lambda item: (-item[1][0], item[0]))[:limit]

    @staticmethod
    def _minmax(values: list[float]) -> list[float]:
        return normalize_visual(values)

    def _dense_available(self) -> bool:
        return self.dense_config.enabled and hasattr(self._encoder, "encode_images")

    def _decode_window(self, video_id: str, start_s: float, end_s: float):
        from backend.app.services.video_source import resolve_video_path
        from backend.app.video.frame_neighborhood import sample_time_window

        return sample_time_window(resolve_video_path(video_id), start_s, end_s, self.dense_config.sample_fps)

    def _encode_images(self, images):
        return self._encoder.encode_images(images, self._dimension)

    def _dense_refine(self, query: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self._dense_available() or not rows:
            return rows
        vector = self._encoder.encode_query(query, self._dimension)
        return refine_rows(rows, vector, self._decode_window, self._encode_images, self.dense_config)

    def search_single(
        self, query: str, top_k: int = 100, *, diversify: bool = True,
        variants: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Runs one text query; defaults reproduce the verified runtime semantics.

        ``diversify`` applies the optional temporal NMS / per-video quotas;
        TRAKE turns it off because alignment needs nearby frames.
        ``variants`` are extra phrasings of the same need; each channel keeps a
        frame's best score over the query and its variants.
        """
        self._initialize()
        bundle = self._bundle
        assert bundle is not None and self._encoder is not None
        dimension = self._dimension
        assert dimension is not None

        phrasings = list(dict.fromkeys([query, *(v for v in (variants or []) if v and v.strip())]))
        recall_k = min(max(top_k * 2, 200), int(bundle.index.index.ntotal))
        payloads = bundle.resolver.payloads
        best_visual: dict[str, float] = {}
        for phrasing in phrasings:
            vector = self._encoder.encode_query(phrasing, dimension)
            for hit in bundle.index.search(vector, recall_k):
                uid = str(hit["frame_id"])
                if uid in payloads and float(hit["score"]) > best_visual.get(uid, float("-inf")):
                    best_visual[uid] = float(hit["score"])
        visual = sorted(best_visual.items(), key=lambda item: (-item[1], item[0]))

        ocr = self._text_hits_over(phrasings, self._ocr_records, "ocr") if self.enable_ocr else []
        asr = self._text_hits_over(phrasings, self._asr_records, "asr") if self.enable_asr else []

        visual_map = dict(visual)
        ocr_map = {uid: value for uid, value in ocr}
        asr_map = {uid: value for uid, value in asr}
        fused_scores = fuse_scores(
            visual,
            [(uid, value[0]) for uid, value in ocr],
            [(uid, value[0]) for uid, value in asr],
            self.ranking_config,
        )
        fused_scores = boost_neighbors(
            fused_scores,
            self._timeline,
            {uid: str(payloads[uid]["video_id"]) for uid in fused_scores},
            self.ranking_config,
        )

        # Per-video best text evidence (additive; ranking is unchanged). This
        # exposes OCR/ASR matches that belong to a video but occur on a frame
        # other than the one being displayed, so the operator never sees a
        # bare 0.0 while the video actually contains matching evidence.
        video_ocr = _best_text_evidence(ocr, payloads)
        video_asr = _best_text_evidence(asr, payloads)

        rows = []
        for uid, fused in fused_scores.items():
            payload = payloads[uid]
            ocr_score, ocr_text = ocr_map.get(uid, (0.0, ""))
            asr_score, asr_text = asr_map.get(uid, (0.0, ""))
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
        if diversify:
            rows = diversify_rows(rows, self.ranking_config, int(top_k))
        else:
            rows = rows[: int(top_k)]
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        return rows

    def _text_hits_over(self, phrasings: list[str], records, kind: str):
        if len(phrasings) == 1:
            return self._top_text_hits(phrasings[0], records, kind=kind)
        best: dict[str, tuple[float, str]] = {}
        for phrasing in phrasings:
            for uid, value in self._top_text_hits(phrasing, records, kind=kind):
                if uid not in best or value[0] > best[uid][0]:
                    best[uid] = value
        return sorted(best.items(), key=lambda item: (-item[1][0], item[0]))[:500]

    def _qa_variants(self, query: str) -> list[str]:
        if not self.qa_decompose:
            return []
        focus = QAQueryDecomposer().decompose(query)["retrieval_query"]
        return [focus] if focus and focus != query else []

    def _qa_row_answer(self, row: dict[str, Any], query: str) -> str:
        if self.qa_extractive_mode == "legacy":
            return self._qa_answer(row)
        evidences = [str(row.get(key) or "") for key in
                     ("ocr_evidence", "asr_evidence", "video_ocr_evidence", "video_asr_evidence")]
        answer = best_evidence_span(query, evidences)
        row["answer_backend"] = "extractive"
        row["answer_model"] = "none"
        row["answer_status"] = "disabled" if answer else "no_evidence"
        return answer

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

    def _decode_frames(self, video_id: str, timestamps: list[float]):
        from backend.app.services.video_source import resolve_video_path
        from backend.app.video.video_decoder import decode_frames_at

        return decode_frames_at(resolve_video_path(video_id), timestamps)

    def _qa_vlm(self, query: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        videos = {row["video_id"] for row in rows[: self.qa_vlm_config.candidates]}
        ocr = [r for r in self._ocr_records if r["video_id"] in videos] if self.enable_ocr else []
        asr = [r for r in self._asr_records if r["video_id"] in videos] if self.enable_asr else []

        def context_of(row):
            if row.get("timestamp_seconds") is None:
                return ""
            return frame_context(row["video_id"], float(row["timestamp_seconds"]), ocr, asr)

        return answer_rows(rows, query, self.vlm_ask, self._decode_frames, context_of, self.qa_vlm_config)

    def search_trake(self, events: list[str], top_k: int = 100) -> list[dict[str, Any]]:
        """Ranked TRAKE alignments: one video each, increasing frames per event.

        Full alignments rank first; when ``TRAKE_ALLOW_MISSES`` is on, partial
        alignments follow (their unmatched events get interpolated frames and
        are listed in ``missing_events``) so partial-credit ranks are filled.
        """
        self._initialize()
        events = [event for event in events if isinstance(event, str) and event.strip()]
        if not events:
            raise ValueError("TRAKE requires a non-empty ordered events list")

        per_event = [
            self.search_single(event, top_k=max(TRAKE_EVENT_POOL, top_k), diversify=False)
            for event in events
        ]
        paths = rank_trake_alignments(per_event, self.trake_config, limit=int(top_k))
        if not paths:
            raise ValueError(
                "TRAKE: no single video covers every event in increasing frame order"
            )
        rows = [self._trake_row(path, rank) for rank, path in enumerate(paths, 1)]
        if self._dense_available():
            vectors = [self._encoder.encode_query(event, self._dimension) for event in events]
            for row, path in zip(rows[: self.dense_config.max_rows], paths):
                self._dense_refine_trake(row, path, vectors)
        return rows

    def _dense_refine_trake(self, row: dict[str, Any], path, vectors) -> None:
        frames = [
            (int(item["frame_id"]), int(item["source_frame_index_zero_based"]), item.get("timestamp_seconds"))
            if item is not None else (0, 0, None)
            for item in path.rows
        ]
        refined = refine_trake_frames(
            path.video_id, vectors, frames, self._decode_window, self._encode_images, self.dense_config,
            baseline_scores=[0.0 if item is None else float(item.get("visual_score") or 0.0) for item in path.rows],
        )
        frame_ids, source_index, timestamp = _trake_positions(
            path, [None if item is None else refined[index][1:] for index, item in enumerate(path.rows)]
        )
        for key in ("frame_id", "source_frame_index_zero_based", "timestamp_seconds"):
            row[f"indexed_{key}"] = row.get(key)
        row["indexed_frame_ids"] = row["frame_ids"]
        row["source_frame_index_zero_based"] = source_index
        row["timestamp_seconds"] = timestamp
        row["frame_ids"] = frame_ids
        row["frame_id"] = frame_ids[0]
        row["events"] = [{"frame_id": frame_id} for frame_id in frame_ids]
        row["dense_refined"] = row["indexed_frame_ids"] != frame_ids

    @staticmethod
    def _trake_row(path, rank: int) -> dict[str, Any]:
        matched = path.matched
        frame_ids, source_index, timestamp = _trake_positions(path, [
            None if item is None else (int(item["source_frame_index_zero_based"]), item.get("timestamp_seconds"))
            for item in path.rows
        ])
        first = matched[0]
        row = {
            "video_id": path.video_id,
            "frame_id": frame_ids[0],
            "frame_ids": frame_ids,
            "source_frame_index_zero_based": source_index,
            "frame_uid": first["frame_uid"],
            "timestamp_seconds": timestamp,
            "score": float(path.score),
            "visual_score": float(sum(item["visual_score"] for item in matched) / len(matched)),
            "ocr_score": float(sum(item["ocr_score"] for item in matched) / len(matched)),
            "asr_score": float(sum(item["asr_score"] for item in matched) / len(matched)),
            "events": [{"frame_id": frame_id} for frame_id in frame_ids],
            "missing_events": [index for index, item in enumerate(path.rows) if item is None],
            "rank": rank,
            "video_url": video_url_for(path.video_id),
        }
        # Additive per-video text evidence: pick strongest OCR/ASR hit across
        # every event row chosen for this video.
        for prefix in ("ocr", "asr"):
            hit_rows = [r for r in matched if float(r.get(f"video_{prefix}_score") or 0.0) > 0.0]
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
        return row

    def handle(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """Serves ``POST /api/search`` request payloads with explicit capability errors."""
        query_type = request.get("query_type", "kis")
        top_k = int(request.get("top_k", 100))
        started = time.perf_counter()
        vlm_metrics = None

        if query_type == "trake":
            events = request.get("events")
            if not isinstance(events, list) or not events:
                raise ValueError("TRAKE requires a non-empty ordered events list")
            results = self.search_trake(events, top_k=top_k)
        elif query_type in ("kis", "qa"):
            query = request.get("query", "")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query is required")
            variants = self._qa_variants(query) if query_type == "qa" else []
            results = self._dense_refine(query, self.search_single(query, top_k=top_k, variants=variants))
            if query_type == "qa":
                remote_limit = self.answer_synthesizer.remote_top_n
                for rank, row in enumerate(results, 1):
                    fallback = self._qa_row_answer(row, query)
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
                if self.qa_vlm_config.enabled:
                    vlm_metrics = self._qa_vlm(query, results)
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
        if vlm_metrics is not None:
            self.last_query_metrics["qa_vlm"] = vlm_metrics
        return results

    def search_image(self, image_or_path, top_k=100, deduplicate=True):
        """Image queries are outside the verified text runtime contract."""
        raise RuntimeError(
            "image search is not supported by the qwen3_vl backend; "
            "the packed DB is a text-query frame index"
        )
