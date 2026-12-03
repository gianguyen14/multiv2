"""Ranked TRAKE alignments over per-event retrieval rows.

Each event has a ranked list of candidate rows (``video_id``,
``source_frame_index_zero_based``, ``score`` and optionally
``timestamp_seconds``). An alignment picks, inside one video, one row per event
at strictly increasing frames; an event may be left unmatched (a *miss*) when
``allow_misses`` is set. The official TRAKE metric gives partial credit per
correctly localised event, so ranked partial alignments are still useful.

Ranking is lexicographic: fewer misses first, then the higher mean score.
With the default configuration (no gap penalty, no max gap, no per-event
normalisation) the first result equals the best full alignment.

The search is an exact list-Viterbi: for every "last matched row" it keeps the
``paths_per_video`` best partial paths. Appending the same step to two paths
adds the same misses and score to both, so their order is preserved and the
kept top-K per state is exact.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

FRAME = "source_frame_index_zero_based"


@dataclass(frozen=True)
class TrakePathConfig:
    paths_per_video: int = 3
    allow_misses: bool = True
    miss_penalty: float = 0.35
    gap_penalty_per_s: float = 0.0
    max_gap_s: float = 0.0  # 0 disables the limit
    normalize_events: bool = False


@dataclass(frozen=True)
class TrakePath:
    video_id: str
    rows: tuple[dict[str, Any] | None, ...]
    score: float  # mean over events; misses and gap penalties included
    misses: int = field(default=0)

    @property
    def matched(self) -> list[dict[str, Any]]:
        return [row for row in self.rows if row is not None]


def _timestamp(row: dict[str, Any]) -> float | None:
    value = row.get("timestamp_seconds")
    return None if value is None else float(value)


def _gap_seconds(previous: dict[str, Any], current: dict[str, Any]) -> float | None:
    a, b = _timestamp(previous), _timestamp(current)
    if a is None or b is None:
        return None
    return max(0.0, b - a)


def _normalised(per_event: list[list[dict[str, Any]]], enabled: bool) -> list[list[tuple[float, dict]]]:
    out = []
    for rows in per_event:
        if enabled:
            top = max((float(row["score"]) for row in rows), default=0.0)
            scale = 1.0 / top if top > 0 else 1.0
        else:
            scale = 1.0
        out.append([(float(row["score"]) * scale, row) for row in rows])
    return out


def _rank_key(misses: int, total: float, rows: tuple) -> tuple:
    frames = tuple(-1 if row is None else int(row[FRAME]) for row in rows)
    return (misses, -total, frames)


def _video_paths(
    event_rows: list[list[tuple[float, dict[str, Any]]]],
    config: TrakePathConfig,
) -> list[tuple[int, float, tuple]]:
    """Top-K (misses, total, rows) for one video, best first."""
    keep = max(1, int(config.paths_per_video))
    # state key: id() of the last matched row, or None before any match
    states: dict[Any, list[tuple[int, float, tuple]]] = {None: [(0, 0.0, ())]}
    last_row: dict[Any, dict[str, Any] | None] = {None: None}
    for candidates in event_rows:
        next_states: dict[Any, list[tuple[int, float, tuple]]] = {}

        def push(key, row_ref, item, next_states=next_states):
            last_row[key] = row_ref
            bucket = next_states.setdefault(key, [])
            bucket.append(item)
            if len(bucket) >= 2 * keep:  # bound memory; only ``keep`` can survive
                bucket[:] = heapq.nsmallest(keep, bucket, key=lambda value: _rank_key(*value))

        for key, paths in states.items():
            previous = last_row[key]
            if config.allow_misses:
                for misses, total, rows in paths:
                    push(key, previous, (misses + 1, total - config.miss_penalty, rows + (None,)))
            for score, row in candidates:
                if previous is not None and int(row[FRAME]) <= int(previous[FRAME]):
                    continue
                penalty = 0.0
                if previous is not None:
                    gap = _gap_seconds(previous, row)
                    if gap is not None:
                        if config.max_gap_s > 0 and gap > config.max_gap_s:
                            continue
                        penalty = config.gap_penalty_per_s * gap
                for misses, total, rows in paths:
                    push(id(row), row, (misses, total + score - penalty, rows + (row,)))
        states = {
            key: heapq.nsmallest(keep, bucket, key=lambda item: _rank_key(*item))
            for key, bucket in next_states.items()
        }
        if not states:
            return []
    finals = [item for bucket in states.values() for item in bucket if item[0] < len(event_rows)]
    unique = {}
    for item in sorted(finals, key=lambda item: _rank_key(*item)):
        signature = tuple(None if row is None else id(row) for row in item[2])
        unique.setdefault(signature, item)
    return list(unique.values())[:keep]


def rank_trake_alignments(
    per_event: list[list[dict[str, Any]]],
    config: TrakePathConfig | None = None,
    *,
    limit: int | None = None,
) -> list[TrakePath]:
    """Ranked alignments across videos (up to ``paths_per_video`` per video)."""
    config = config or TrakePathConfig()
    if not per_event:
        return []
    scored = _normalised(per_event, config.normalize_events)
    if config.allow_misses:
        videos = set().union(*({row["video_id"] for _, row in rows} for rows in scored))
    else:
        videos = set.intersection(*({row["video_id"] for _, row in rows} for rows in scored))
    events = len(per_event)
    results = []
    for video in sorted(videos):
        event_rows = [
            sorted(((s, r) for s, r in rows if r["video_id"] == video),
                   key=lambda item: (int(item[1][FRAME]), -item[0]))
            for rows in scored
        ]
        for misses, total, rows in _video_paths(event_rows, config):
            results.append(TrakePath(video, rows, total / events, misses))
    results.sort(key=lambda path: (path.misses, -path.score, path.video_id,
        tuple(-1 if row is None else int(row[FRAME]) for row in path.rows)))
    return results if limit is None else results[:limit]


def fill_missing_frames(frames: list[int | None]) -> list[int]:
    """Fill unmatched events by linear interpolation between matched frames.

    Leading/trailing misses step one frame outward from the nearest match and
    are clamped at 0, so every event gets a non-negative frame ID.
    """
    known = [(i, f) for i, f in enumerate(frames) if f is not None]
    if not known:
        raise ValueError("at least one event must be matched")
    filled: list[int] = []
    for index, frame in enumerate(frames):
        if frame is not None:
            filled.append(int(frame))
            continue
        before = [(i, f) for i, f in known if i < index]
        after = [(i, f) for i, f in known if i > index]
        if before and after:
            (i0, f0), (i1, f1) = before[-1], after[0]
            filled.append(round(f0 + (f1 - f0) * (index - i0) / (i1 - i0)))
        elif before:
            i0, f0 = before[-1]
            filled.append(int(f0) + (index - i0))
        else:
            i1, f1 = after[0]
            filled.append(max(0, int(f1) - (i1 - index)))
    return filled
