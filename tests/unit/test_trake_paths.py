import pytest

from backend.app.retrieval.trake_paths import (
    TrakePathConfig,
    fill_missing_frames,
    rank_trake_alignments,
)


def _row(video, frame, score, ts=None):
    return {"video_id": video, "source_frame_index_zero_based": frame, "score": score,
            "timestamp_seconds": float(frame) if ts is None else ts}


def _frames(path):
    return [None if r is None else r["source_frame_index_zero_based"] for r in path.rows]


def test_full_alignments_rank_before_partial_ones():
    per_event = [
        [_row("A", 1, 0.2), _row("B", 1, 0.99)],
        [_row("A", 5, 0.2)],  # B has no hit for event 2
    ]
    ranked = rank_trake_alignments(per_event)
    assert ranked[0].video_id == "A" and ranked[0].misses == 0
    assert any(p.video_id == "B" and p.misses == 1 for p in ranked)


def test_partial_alignments_disabled_without_misses():
    per_event = [[_row("B", 1, 0.9)], [_row("A", 5, 0.2)]]
    assert rank_trake_alignments(per_event, TrakePathConfig(allow_misses=False)) == []


def test_k_best_paths_per_video_are_distinct_and_ordered():
    per_event = [
        [_row("V", 1, 0.9), _row("V", 2, 0.8)],
        [_row("V", 10, 0.9), _row("V", 11, 0.7)],
    ]
    ranked = rank_trake_alignments(per_event, TrakePathConfig(paths_per_video=3, allow_misses=False))
    assert [_frames(p) for p in ranked] == [[1, 10], [2, 10], [1, 11]]
    assert ranked[0].score == pytest.approx(0.9)


def test_top_result_is_exact_best_full_alignment():
    # Greedy-by-score would take frame 50 for event 1 and fail.
    per_event = [[_row("V", 50, 0.9), _row("V", 10, 0.6)], [_row("V", 20, 0.8)]]
    best = rank_trake_alignments(per_event)[0]
    assert best.misses == 0 and _frames(best) == [10, 20]


def test_gap_penalty_prefers_closer_events():
    per_event = [[_row("V", 0, 0.5)], [_row("V", 10, 0.5), _row("V", 300, 0.52)]]
    plain = rank_trake_alignments(per_event, TrakePathConfig(allow_misses=False))
    assert _frames(plain[0]) == [0, 300]
    penalised = rank_trake_alignments(
        per_event, TrakePathConfig(allow_misses=False, gap_penalty_per_s=0.001))
    assert _frames(penalised[0]) == [0, 10]


def test_max_gap_rejects_far_events():
    per_event = [[_row("V", 0, 0.5)], [_row("V", 300, 0.5)]]
    assert rank_trake_alignments(per_event, TrakePathConfig(allow_misses=False, max_gap_s=150)) == []


def test_event_normalisation_balances_event_scales():
    per_event = [
        [_row("A", 1, 0.9), _row("B", 1, 0.5)],
        [_row("A", 5, 0.01), _row("B", 5, 0.02)],
    ]
    raw = rank_trake_alignments(per_event, TrakePathConfig(allow_misses=False))
    assert raw[0].video_id == "A"
    normalised = rank_trake_alignments(
        per_event, TrakePathConfig(allow_misses=False, normalize_events=True))
    assert normalised[0].video_id == "B"


def test_limit_and_deterministic_ties():
    per_event = [[_row("B", 1, 0.5), _row("A", 1, 0.5)], [_row("B", 2, 0.5), _row("A", 2, 0.5)]]
    ranked = rank_trake_alignments(per_event, limit=1)
    assert len(ranked) == 1 and ranked[0].video_id == "A"


def test_fill_missing_frames():
    assert fill_missing_frames([10, None, 30]) == [10, 20, 30]
    assert fill_missing_frames([None, None, 5]) == [3, 4, 5]
    assert fill_missing_frames([None, 1]) == [0, 1]
    assert fill_missing_frames([7, None]) == [7, 8]
    with pytest.raises(ValueError):
        fill_missing_frames([None, None])
