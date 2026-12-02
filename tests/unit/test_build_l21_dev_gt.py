import json
from pathlib import Path

import pytest

from backend.app.competition_data import validate_dataset
from tools.build_l21_dev_gt import SPEC, build, window

ROOT = Path(__file__).resolve().parents[2]


def test_window_spans_keyframes_up_to_the_next_one():
    frames = {1: 0, 2: 90, 3: 239, 4: 300}
    assert window(frames, 2, 3) == [90, 299]
    assert window(frames, 4, 4) == [300, 390]  # last keyframe: +90 frames
    with pytest.raises(ValueError):
        window(frames, 3, 2)
    with pytest.raises(ValueError):
        window(frames, 5, 5)


def test_spec_builds_ordered_trake_and_unique_ids():
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    videos = {item["video_id"] for kind in ("kis", "qa", "trake") for item in spec[kind]}
    # Synthetic map: keyframe n at frame 100 * n, enough keyframes for every range.
    maps = {video: {n: 100 * n for n in range(1, 400)} for video in videos}
    dataset = build(spec, maps)
    ids = [row["query_id"] for rows in dataset.values() for row in rows]
    assert len(ids) == len(set(ids))
    assert all(len(row["windows"]) == len(row["events"]) for row in dataset["trake"])
    assert dataset["kis"][0]["start_frame"] == 1700 and dataset["kis"][0]["end_frame"] == 1899


def test_spec_rejects_out_of_order_trake():
    spec = {"kis": [], "qa": [], "trake": [{"video_id": "V", "events": [
        {"n": [5, 6], "text": "b"}, {"n": [1, 2], "text": "a"}]}]}
    with pytest.raises(ValueError, match="strictly ordered"):
        build(spec, {"V": {n: 10 * n for n in range(1, 10)}})


def test_committed_l21_dev_set_is_valid():
    report = validate_dataset(ROOT / "data/competition/l21_dev")
    assert report["valid"] is True
    assert report["counts"] == {"kis": 36, "qa": 18, "trake": 6}
