"""Local dense frame refinement around retrieved keyframes (opt-in).

The packed DB indexes about one frame every several seconds, while a TRAKE or
KIS answer window can be under ten frames. With ``SEARCH_DENSE_REFINE=true``
the runtime decodes the source video around a result (``window_s`` each side,
``sample_fps``), embeds those frames with the same visual encoder and moves the
result to the best-matching frame when it beats the indexed keyframe.
Ranking is unchanged; only the reported frame moves. Needs a configured raw
video source (``VIDEO_SOURCE_DIR`` / ``VIDEO_SOURCE_URL_TEMPLATE``) and is
CPU/GPU heavy, so it is off by default.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DenseRefineConfig:
    enabled: bool = False
    window_s: float = 4.0
    sample_fps: float = 6.0
    max_rows: int = 10


def dense_refine_config_from_env() -> DenseRefineConfig:
    return DenseRefineConfig(
        enabled=os.getenv("SEARCH_DENSE_REFINE", "false").lower() == "true",
        window_s=float(os.getenv("SEARCH_DENSE_WINDOW_S") or 4.0),
        sample_fps=float(os.getenv("SEARCH_DENSE_FPS") or 6.0),
        max_rows=int(os.getenv("SEARCH_DENSE_MAX_ROWS") or 10),
    )


# decode(video_id, start_s, end_s) -> frames with .source_frame_index_zero_based,
# .timestamp_seconds and .image
Decode = Callable[[str, float, float], Sequence[Any]]
EncodeImages = Callable[[list[Any]], np.ndarray]


@dataclass(frozen=True)
class RefinedFrame:
    source_index: int
    timestamp_seconds: float
    score: float


def best_frame_in_window(
    query_vector: np.ndarray,
    video_id: str,
    start_s: float,
    end_s: float,
    decode: Decode,
    encode_images: EncodeImages,
) -> RefinedFrame | None:
    """Highest-cosine decoded frame in [start_s, end_s], or ``None``."""
    frames = [f for f in decode(video_id, max(0.0, start_s), end_s) if f.timestamp_seconds is not None]
    if not frames:
        return None
    vectors = np.asarray(encode_images([frame.image for frame in frames]), dtype=np.float32)
    scores = vectors @ np.asarray(query_vector, dtype=np.float32)
    best = int(np.argmax(scores))
    frame = frames[best]
    return RefinedFrame(int(frame.source_frame_index_zero_based), float(frame.timestamp_seconds), float(scores[best]))


def _move_row(row: dict[str, Any], refined: RefinedFrame) -> None:
    offset = int(row["frame_id"]) - int(row["source_frame_index_zero_based"])  # FrameIdPolicy offset
    row["indexed_frame_id"] = row["frame_id"]
    row["indexed_timestamp_seconds"] = row.get("timestamp_seconds")
    row["frame_id"] = refined.source_index + offset
    row["source_frame_index_zero_based"] = refined.source_index
    row["timestamp_seconds"] = refined.timestamp_seconds
    row["dense_visual_score"] = refined.score
    row["dense_refined"] = True


def refine_rows(
    rows: list[dict[str, Any]],
    query_vector: np.ndarray,
    decode: Decode,
    encode_images: EncodeImages,
    config: DenseRefineConfig,
) -> list[dict[str, Any]]:
    """Move the top ``max_rows`` KIS/Q&A rows to their best nearby frame."""
    for row in rows[: config.max_rows]:
        timestamp = row.get("timestamp_seconds")
        if timestamp is None:
            continue
        try:
            refined = best_frame_in_window(
                query_vector, row["video_id"], float(timestamp) - config.window_s,
                float(timestamp) + config.window_s, decode, encode_images)
        except (OSError, RuntimeError, ValueError):
            row["dense_refined"] = False
            continue
        if refined is not None and refined.score > float(row.get("visual_score", 0.0)):
            _move_row(row, refined)
        else:
            row["dense_refined"] = False
    return rows


def refine_trake_frames(
    video_id: str,
    event_vectors: list[np.ndarray],
    frames: list[tuple[int, int, float | None]],
    decode: Decode,
    encode_images: EncodeImages,
    config: DenseRefineConfig,
    baseline_scores: list[float] | None = None,
) -> list[tuple[int, int, float | None]]:
    """Refine one TRAKE alignment's (frame_id, source_index, timestamp) per event.

    Each event searches its own window, clamped strictly between the
    neighbouring events' (already refined) timestamps so order is preserved.
    Events without a timestamp keep their frame, and so does an event whose best
    sampled frame does not beat its indexed score (``baseline_scores``).
    """
    refined = list(frames)
    for index, (frame_id, source_index, timestamp) in enumerate(frames):
        if timestamp is None:
            continue
        low = float(timestamp) - config.window_s
        high = float(timestamp) + config.window_s
        previous = next((refined[j][2] for j in range(index - 1, -1, -1) if refined[j][2] is not None), None)
        following = next((frames[j][2] for j in range(index + 1, len(frames)) if frames[j][2] is not None), None)
        if previous is not None:
            low = max(low, previous + 1e-6)
        if following is not None:
            high = min(high, following - 1e-6)
        try:
            best = best_frame_in_window(event_vectors[index], video_id, low, high, decode, encode_images)
        except (OSError, RuntimeError, ValueError):
            continue
        if best is None or (baseline_scores is not None and best.score <= baseline_scores[index]):
            continue
        offset = frame_id - source_index
        refined[index] = (best.source_index + offset, best.source_index, best.timestamp_seconds)
    return refined
