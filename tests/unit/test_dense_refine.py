from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from backend.app.retrieval.dense_refine import (
    DenseRefineConfig,
    dense_refine_config_from_env,
    refine_rows,
    refine_trake_frames,
)
from backend.app.video.frame_neighborhood import sample_time_window

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "test_5s.mp4"


@dataclass
class Frame:
    source_frame_index_zero_based: int
    timestamp_seconds: float
    image: int  # the fake encoder maps this "image" to a vector


def _encode(images):
    # image k -> unit vector along axis k % 4
    out = np.zeros((len(images), 4), dtype=np.float32)
    for row, image in enumerate(images):
        out[row, image % 4] = 1.0
    return out


def _decode_factory(frames):
    def decode(video_id, start, end):
        return [f for f in frames if start <= f.timestamp_seconds <= end]
    return decode


def _query(axis):
    vector = np.zeros(4, dtype=np.float32)
    vector[axis] = 1.0
    return vector


def test_sample_time_window_on_fixture_video():
    frames = sample_time_window(FIXTURE, 1.0, 2.0, 2.0)
    assert 2 <= len(frames) <= 3
    indices = [f.source_frame_index_zero_based for f in frames]
    assert indices == sorted(indices)
    assert all(1.0 <= f.timestamp_seconds <= 2.0 for f in frames)
    assert sample_time_window(FIXTURE, 3.0, 2.0, 2.0) == []
    with pytest.raises(ValueError):
        sample_time_window(FIXTURE, 0.0, 1.0, 0.0)


def test_refine_rows_moves_to_better_frame_and_keeps_policy_offset():
    frames = [Frame(100, 4.0, 0), Frame(110, 4.4, 2), Frame(120, 4.8, 1)]
    row = {"video_id": "V", "frame_id": 101, "source_frame_index_zero_based": 100,
           "timestamp_seconds": 4.0, "visual_score": 0.3}
    refine_rows([row], _query(2), _decode_factory(frames), _encode, DenseRefineConfig(enabled=True))
    assert row["dense_refined"] is True
    assert row["source_frame_index_zero_based"] == 110 and row["frame_id"] == 111
    assert row["indexed_frame_id"] == 101 and row["timestamp_seconds"] == 4.4


def test_refine_rows_keeps_frame_when_not_better_or_on_error():
    frames = [Frame(100, 4.0, 3)]
    row = {"video_id": "V", "frame_id": 100, "source_frame_index_zero_based": 100,
           "timestamp_seconds": 4.0, "visual_score": 0.9}
    refine_rows([row], _query(2), _decode_factory(frames), _encode, DenseRefineConfig(enabled=True))
    assert row["dense_refined"] is False and row["frame_id"] == 100

    def broken(video_id, start, end):
        raise FileNotFoundError("raw video source is not configured")

    other = dict(row)
    refine_rows([other], _query(2), broken, _encode, DenseRefineConfig(enabled=True))
    assert other["dense_refined"] is False and other["frame_id"] == 100


def test_refine_rows_limits_work_to_max_rows():
    calls = []

    def decode(video_id, start, end):
        calls.append(video_id)
        return []

    rows = [{"video_id": str(i), "frame_id": 0, "source_frame_index_zero_based": 0,
             "timestamp_seconds": 1.0, "visual_score": 0.0} for i in range(5)]
    refine_rows(rows, _query(0), decode, _encode, DenseRefineConfig(enabled=True, max_rows=2))
    assert calls == ["0", "1"]


def test_refine_trake_frames_preserves_event_order():
    frames = [Frame(i * 10, float(i), i % 4) for i in range(10)]
    # Event 1 prefers axis 3 (frames 3, 7), event 2 prefers axis 2 (frames 2, 6).
    original = [(30, 30, 3.0), (60, 60, 6.0)]
    refined = refine_trake_frames("V", [_query(3), _query(2)], original,
        _decode_factory(frames), _encode, DenseRefineConfig(enabled=True, window_s=4.0))
    assert refined[0][1] < refined[1][1]
    assert refined[0][1] == 30 and refined[1][1] == 60
    # Unmatched (no timestamp) events are left alone.
    kept = refine_trake_frames("V", [_query(0), _query(0)], [(5, 5, None), (60, 60, 6.0)],
        _decode_factory(frames), _encode, DenseRefineConfig(enabled=True))
    assert kept[0] == (5, 5, None)


def test_dense_refine_config_from_env(monkeypatch):
    assert dense_refine_config_from_env().enabled is False
    monkeypatch.setenv("SEARCH_DENSE_REFINE", "true")
    monkeypatch.setenv("SEARCH_DENSE_WINDOW_S", "2.5")
    config = dense_refine_config_from_env()
    assert config.enabled is True and config.window_s == 2.5


def test_trake_event_keeps_its_frame_when_no_sample_beats_the_index():
    from types import SimpleNamespace

    import numpy as np

    from backend.app.retrieval.dense_refine import (
        DenseRefineConfig,
        refine_trake_frames,
    )

    frames = [(100, 100, 4.0)]
    decode = lambda video, low, high: [SimpleNamespace(source_frame_index_zero_based=90, timestamp_seconds=3.6, image=None)]
    encode = lambda images: np.array([[0.1, 0.0]], dtype=np.float32)
    config = DenseRefineConfig(enabled=True)
    query = [np.array([1.0, 0.0], dtype=np.float32)]
    assert refine_trake_frames("v", query, frames, decode, encode, config, baseline_scores=[0.9]) == frames
    assert refine_trake_frames("v", query, frames, decode, encode, config, baseline_scores=[0.05])[0][1] == 90
