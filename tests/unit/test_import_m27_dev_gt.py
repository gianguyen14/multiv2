import json

import pytest

from backend.app.competition_data import validate_dataset
from backend.app.competition_evaluation import evaluate_competition
from tools.import_m27_dev_gt import _source_rows, convert, write


def test_converts_hand_labelled_gt_into_valid_evaluator_schema(tmp_path):
    converted = convert(_source_rows())
    manifest = write(converted, tmp_path)
    assert manifest["counts"] == {"kis": 19, "qa": 11, "qa_negative": 10, "trake": 6}
    assert manifest["videos"] == ["L22_V001", "L22_V002", "L22_V003"]
    assert validate_dataset(tmp_path)["valid"] is True
    multi = [row for row in converted["kis"] if row["extra_intervals"]]
    assert multi and all(len(row["extra_intervals"][0]) == 2 for row in multi)
    assert all(len(row["windows"]) == len(row["events"]) for row in converted["trake"])
    ids = [row["query_id"] for kind in ("kis", "qa", "trake") for row in converted[kind]]
    assert len(ids) == len(set(ids))


def test_oracle_submissions_score_perfectly(tmp_path):
    write(convert(_source_rows()), tmp_path)
    runners = {
        "kis": lambda r: [{"video_id": r.video_id, "frame_id": (r.extra_intervals or [[r.start_frame]])[0][0]}],
        "qa": lambda r: [{"video_id": r.video_id, "frame_id": r.end_frame, "answer": r.answers[-1]}],
        "trake": lambda r: [{"video_id": r.video_id, "frame_ids": [w["end_frame"] for w in r.windows]}],
    }
    assert evaluate_competition(tmp_path, runners)["final_score"] == 1.0


def test_output_is_deterministic(tmp_path):
    first = write(convert(_source_rows()), tmp_path / "a")
    second = write(convert(_source_rows()), tmp_path / "b")
    assert first["sha256"] == second["sha256"]
    assert json.loads((tmp_path / "a" / "manifest.json").read_text())["sha256"] == first["sha256"]


@pytest.mark.parametrize("extra", [[10, 20], None, [[1]], [["a", "b"]], [[5, 1]], 3])
def test_malformed_extra_intervals_are_reported_not_raised_as_type_errors(tmp_path, extra):
    import json

    from backend.app.competition_data import load_jsonl

    path = tmp_path / "kis.jsonl"
    path.write_text(json.dumps({"query_id": "q", "query": "x", "video_id": "v", "start_frame": 1,
                                "end_frame": 2, "extra_intervals": extra}) + "\n")
    with pytest.raises(ValueError):
        load_jsonl(path, "kis")
