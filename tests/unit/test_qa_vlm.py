import pytest
from PIL import Image

from backend.app.services.qa_vlm import (
    QaVlmConfig,
    answer_rows,
    frame_context,
    qa_vlm_config_from_env,
)

CONFIG = QaVlmConfig(enabled=True, model_dir="/models/vlm", candidates=3)


def _rows(count=4, video="V1"):
    return [{"video_id": video, "source_frame_index_zero_based": i * 10, "timestamp_seconds": float(i),
             "answer": "old", "answer_backend": "extractive"} for i in range(count)]


def _decode(video_id, timestamps):
    return {time: Image.new("RGB", (64, 36)) for time in timestamps}


def _ask(image, prompt):
    if prompt.startswith("Ảnh này ghép"):
        return '{"tiles": [2]}'
    return "Dubrovnik"


def test_config_is_off_by_default_and_validated(monkeypatch):
    for name in ("QA_VLM_ENABLED", "QA_VLM_MODEL_DIR", "QA_VLM_CANDIDATES"):
        monkeypatch.delenv(name, raising=False)
    assert qa_vlm_config_from_env() == QaVlmConfig()
    monkeypatch.setenv("QA_VLM_ENABLED", "true")
    with pytest.raises(ValueError, match="QA_VLM_MODEL_DIR"):
        qa_vlm_config_from_env()
    monkeypatch.setenv("QA_VLM_MODEL_DIR", "/models/vlm")
    monkeypatch.setenv("QA_VLM_CANDIDATES", "0")
    with pytest.raises(ValueError, match="QA_VLM_CANDIDATES"):
        qa_vlm_config_from_env()


def test_only_the_row_that_yields_an_answer_changes():
    rows = _rows()
    metrics = answer_rows(rows, "Thành phố nào?", _ask, _decode, lambda row: "", CONFIG)
    assert [row["answer"] for row in rows] == ["old", "Dubrovnik", "old", "old"]
    assert (rows[1]["answer_backend"], rows[1]["answer_model"], rows[1]["answer_status"]) == ("vlm", "vlm", "ok")
    assert metrics["status"] == "ok" and metrics["frames"] == 3 and metrics["answered"] == 1


def test_rows_from_unreadable_videos_are_skipped():
    rows = [*_rows(1, "MISSING"), *_rows(2)]

    def decode(video_id, timestamps):
        if video_id == "MISSING":
            raise FileNotFoundError(video_id)
        return _decode(video_id, timestamps)

    metrics = answer_rows(rows, "q", _ask, decode, lambda row: "", CONFIG)
    assert metrics["frames"] == 2
    assert [row["answer"] for row in rows] == ["old", "old", "Dubrovnik"]


def test_failures_keep_existing_answers():
    def no_video(video_id, timestamps):
        raise FileNotFoundError(video_id)

    def broken(image, prompt):
        raise RuntimeError("out of memory")

    rows = _rows()
    assert answer_rows(rows, "q", _ask, no_video, lambda row: "", CONFIG)["status"] == "no_frames"
    assert answer_rows(rows, "q", broken, _decode, lambda row: "", CONFIG)["error"] == "RuntimeError"
    assert {row["answer"] for row in rows} == {"old"}


def test_frame_context_keeps_nearby_text_of_the_same_video():
    ocr = [{"video_id": "V1", "timestamp_seconds": 12.0, "raw_text": "gần"},
           {"video_id": "V1", "timestamp_seconds": 30.0, "raw_text": "xa"},
           {"video_id": "V2", "timestamp_seconds": 10.0, "raw_text": "khác"}]
    asr = [{"video_id": "V1", "start": 0.0, "end": 6.0, "raw_text": "lời"}]
    assert frame_context("V1", 10.0, ocr, asr) == "Lời nói: lời\nChữ trên hình: gần"
    assert frame_context("V3", 10.0, ocr, asr) == ""


def test_rows_without_timestamp_or_decoded_frame_are_skipped():
    rows = _rows(3)
    rows[0]["timestamp_seconds"] = None

    def decode(video_id, timestamps):
        assert timestamps == [1.0, 2.0]
        return _decode(video_id, [2.0])  # 1.0 is past the end

    assert answer_rows(rows, "q", lambda im, p: "x", decode, lambda row: "", CONFIG)["frames"] == 1
    assert [row["answer"] for row in rows] == ["old", "old", "x"]
