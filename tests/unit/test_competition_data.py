import json

import pytest

from backend.app.competition_data import load_jsonl


def test_loads_internal_ground_truth_contracts(tmp_path):
    values = {
        "kis": {"query_id": "k", "query": "event", "video_id": "v", "start_frame": 1, "end_frame": 2},
        "qa": {"query_id": "q", "query": "question", "video_id": "v", "start_frame": 1, "end_frame": 2, "answers": ["blue"]},
        "trake": {"query_id": "t", "events": ["one"], "video_id": "v", "windows": [{"start_frame": 1, "end_frame": 2}]},
    }
    for kind, value in values.items():
        path = tmp_path / f"{kind}.jsonl"
        path.write_text(json.dumps(value) + "\n")
        assert load_jsonl(path, kind)[0].query_id == value["query_id"]


def test_rejects_invalid_intervals_and_event_alignment(tmp_path):
    path = tmp_path / "kis.jsonl"
    path.write_text('{"query_id":"k","query":"x","video_id":"v","start_frame":2,"end_frame":1}\n')
    with pytest.raises(ValueError, match="interval"):
        load_jsonl(path, "kis")


def test_extra_intervals_are_optional_validated_and_scored(tmp_path):
    from backend.app.competition_data import accepted_intervals
    from backend.app.retrieval.competition_scoring import kis_r_score

    path = tmp_path / "kis.jsonl"
    path.write_text(json.dumps({"query_id": "k", "query": "x", "video_id": "v", "start_frame": 1,
        "end_frame": 2, "extra_intervals": [[10, 20]]}) + "\n")
    record = load_jsonl(path, "kis")[0]
    assert accepted_intervals(record) == [(1, 2), (10, 20)]
    truth = {"video_id": "v", "start_frame": 1, "end_frame": 2, "extra_intervals": record.extra_intervals}
    assert kis_r_score({"video_id": "v", "frame_id": 15}, truth) == 1.0
    assert kis_r_score({"video_id": "v", "frame_id": 5}, truth) == 0.0
    assert kis_r_score({"video_id": "w", "frame_id": 15}, truth) == 0.0
    path.write_text(json.dumps({"query_id": "k", "query": "x", "video_id": "v", "start_frame": 1,
        "end_frame": 2, "extra_intervals": [[9, 3]]}) + "\n")
    with pytest.raises(ValueError, match="extra_intervals"):
        load_jsonl(path, "kis")
