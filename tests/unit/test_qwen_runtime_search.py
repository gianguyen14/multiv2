"""Focused hermetic tests for the Qwen3-VL packed-DB runtime adapter.

These tests build a tiny synthetic FAISS generation + OCR/ASR spool with the
same on-disk schema as the verified AIC runtime DB and inject a stub encoder.
They never load the real 2B model, never touch corpus data, and never ingest.
"""

import hashlib
import json
import os
from pathlib import Path

import faiss
import numpy as np
import pytest
from PIL import Image

from backend.app.services.qwen_runtime_search import (
    QwenRuntimeSearch,
    align_trake_events,
    lexical_score,
)

VIDEO = "VID"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_uid(index: int) -> str:
    return f"{VIDEO}:{index:09d}"


def _write_generation(root: Path, *, dim: int, n: int, backend: str = "qwen3_vl_embedding_2b"):
    """Write a schema-v1 generation identical in shape to the packed DB."""
    index = faiss.IndexFlatIP(dim)
    rows = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        rows[i, i % dim] = 1.0
    index.add(rows)
    generation = root / "generations" / "gen-test-000000000000000000000000"
    generation.mkdir(parents=True)
    mapping = {str(i): _canonical_uid(i) for i in range(n)}
    payloads = {}
    for i in range(n):
        uid = _canonical_uid(i)
        payloads[uid] = {
            "candidate_id": uid,
            "frame_uid": uid,
            "video_id": VIDEO,
            "source_frame_index_zero_based": i,
            "timestamp_seconds": float(i * 10),
        }
    faiss.write_index(index, str(generation / "frames.faiss"))
    (generation / "mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
    (generation / "payloads.json").write_text(
        json.dumps({"schema_version": 1, "payloads": payloads}), encoding="utf-8"
    )
    metadata = {
        "schema_version": 1,
        "generation_id": generation.name,
        "index_type": "flat",
        "embedding_dim": dim,
        "vector_count": n,
        "video_ids": [VIDEO],
        "encoder_identity": {
            "provider": "sentence-transformers",
            "backend": backend,
            "model": "Qwen/Qwen3-VL-Embedding-2B",
            "embedding_dim": dim,
            "normalization": "l2",
            "instruction": "Retrieve the video frame that best matches the described visual scene.",
        },
    }
    metadata["artifact_sha256"] = {
        name: _sha256(generation / name)
        for name in ("frames.faiss", "mapping.json", "payloads.json")
    }
    (generation / "generation.json").write_text(json.dumps(metadata), encoding="utf-8")
    (root / "CURRENT").write_text(
        json.dumps({"schema_version": 1, "generation_id": generation.name}), encoding="utf-8"
    )
    return index.ntotal, metadata


def _write_spool(root: Path, kind: str, rows) -> None:
    target = root / kind
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{VIDEO}.json").write_text(json.dumps(rows), encoding="utf-8")


class StubEncoder:
    """Maps queries to one-hot unit vectors: query 't<i>' -> e_{i % dim}."""

    def __init__(self, dim: int):
        self.dim = dim

    def encode_query(self, query: str, dimension: int) -> np.ndarray:
        import re

        match = re.search(r"t(\d+)", query)
        hot = int(match.group(1)) % dimension if match else 0
        vector = np.zeros((dimension,), dtype=np.float32)
        vector[hot] = 1.0
        return vector


@pytest.fixture()
def runtime(tmp_path):
    root = tmp_path / "runtime"
    (root / "index").mkdir(parents=True)
    n, metadata = _write_generation(root / "index", dim=4, n=6)
    ocr = [
        {
            "video_id": VIDEO,
            "timestamp_seconds": 10.0,
            "raw_text": "bien so 50H 12345",
            "normalized_text": "biển số 50h 12345",
        }
    ]
    asr_rows = [
        {
            "video_id": VIDEO,
            "start_seconds": 25.0,
            "end_seconds": 35.0,
            "raw_transcript": "anh ta dang noi chuyen",
            "normalized_transcript": "anh ta đang nói chuyện",
        }
    ]
    _write_spool(root, "ocr", ocr)
    _write_spool(root, "asr", asr_rows)
    return root, n, metadata


def _search(runtime, model_dir, query, top_k=5, **kwargs):
    root, _, _ = runtime
    provider = QwenRuntimeSearch(
        processed_root=root,
        model_dir=model_dir,
        encoder_factory=lambda: StubEncoder(4),
    )
    for key, value in kwargs.items():
        setattr(provider, key, value)
    return provider


def _touch_model(model_dir: Path) -> Path:
    scripts = model_dir / "scripts"
    scripts.mkdir(parents=True)
    (model_dir / "model.safetensors").write_bytes(b"x")
    (model_dir / "config.json").write_text("{}")
    (scripts / "qwen3_vl_embedding.py").write_text("# stub")
    return model_dir


def test_configured_and_readiness(runtime, tmp_path):
    root, n, metadata = runtime
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    assert provider.configured is True
    ready = provider.readiness()
    assert ready["ready"] is True
    assert ready["generation_id"] == metadata["generation_id"]
    assert n == 6


def test_readiness_cache_rechecks_model_presence(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    assert provider.readiness()["ready"] is True
    (model_dir / "model.safetensors").unlink()
    second = provider.readiness()
    assert second["ready"] is False
    assert "weights are not available" in second["reason"]


def test_readiness_reports_missing_model_and_missing_root(tmp_path):
    root = tmp_path / "runtime"
    (root / "index").mkdir(parents=True)
    _write_generation(root / "index", dim=4, n=2)
    empty_model = tmp_path / "no-model"
    provider = QwenRuntimeSearch(processed_root=root, model_dir=empty_model)
    assert provider.readiness()["ready"] is False
    assert "not available" in provider.readiness()["reason"]
    unconfigured = QwenRuntimeSearch(processed_root=None)
    assert unconfigured.configured is False
    assert unconfigured.readiness()["ready"] is False


def test_refuses_siglip_index(runtime, tmp_path):
    root = tmp_path / "runtime-siglip"
    (root / "index").mkdir(parents=True)
    _write_generation(root / "index", dim=4, n=2, backend="siglip2")
    provider = QwenRuntimeSearch(
        processed_root=root,
        encoder_factory=lambda: StubEncoder(4),
    )
    assert provider.readiness()["ready"] is False
    with pytest.raises(RuntimeError, match="non-Qwen index"):
        provider.handle({"query_type": "kis", "query": "t1", "top_k": 5})


def test_kis_search_returns_verified_visual_top(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    results = provider.handle({"query_type": "kis", "query": "t2", "top_k": 3})
    assert results
    top = results[0]
    assert top["frame_uid"] == _canonical_uid(2)
    assert top["frame_id"] == 2
    assert top["video_id"] == VIDEO
    assert set(top) >= {
        "video_id", "frame_id", "source_frame_index_zero_based", "frame_uid",
        "timestamp_seconds", "score", "visual_score", "ocr_score", "asr_score",
        "ocr_evidence", "asr_evidence", "rank",
    }
    assert top["rank"] == 1
    assert top["visual_score"] > 0.0
    assert len(results) == 3


def test_ocr_evidence_expands_candidates(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    results = provider.handle({"query_type": "kis", "query": "bien so 50h 12345", "top_k": 6})
    ocr_hit = next((row for row in results if row["ocr_score"] > 0.0), None)
    assert ocr_hit is not None
    assert ocr_hit["frame_uid"] == _canonical_uid(1)
    assert "50h" in (ocr_hit["ocr_evidence"] or "").lower()
    assert provider._ocr_records[0]["token_set"] == frozenset({"biển", "số", "50h", "12345"})
    assert provider._ocr_records[0]["tokens"] == ("biển", "số", "50h", "12345")


def test_video_level_text_evidence_attached_to_every_row(runtime, tmp_path):
    """Additive video-level OCR/ASR evidence is present even on frames whose
    own ocr/asr score is 0 (evidence mapped to another frame of the video)."""
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    results = provider.handle({"query_type": "kis", "query": "bien so 50h 12345", "top_k": 6})
    hit = next((row for row in results if row["ocr_score"] > 0.0), None)
    assert hit is not None
    assert hit["video_ocr_score"] == hit["ocr_score"]
    assert hit["ocr_hit_frame_uid"] == hit["frame_uid"]
    assert hit["ocr_hit_timestamp_seconds"] == hit["timestamp_seconds"]
    assert hit["video_ocr_evidence"]
    # Every other row of the same video carries the same video-level evidence.
    for row in results:
        if row["video_id"] == hit["video_id"]:
            assert row["video_ocr_score"] == hit["video_ocr_score"]
            assert row["ocr_hit_frame_uid"] == hit["ocr_hit_frame_uid"]
            if row["frame_uid"] != hit["frame_uid"]:
                assert row["ocr_score"] == 0.0


def test_qa_uses_same_pipeline_and_empty_query_rejected(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    results = provider.handle({"query_type": "qa", "query": "t0", "top_k": 2})
    assert results[0]["frame_uid"] == _canonical_uid(0)
    with pytest.raises(ValueError, match="query is required"):
        provider.handle({"query_type": "qa", "query": "   ", "top_k": 2})


def test_trake_success_returns_ordered_frames(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    results = provider.handle(
        {"query_type": "trake", "events": ["t0", "t2"], "top_k": 5}
    )
    assert len(results) >= 1
    assert [row["rank"] for row in results] == list(range(1, len(results) + 1))
    row = results[0]
    assert row["missing_events"] == []
    assert row["video_id"] == VIDEO
    assert row["frame_ids"] == [0, 2]
    assert row["frame_id"] == 0
    assert row["events"] == [{"frame_id": 0}, {"frame_id": 2}]


def test_trake_impossible_sequence_errors_without_misses(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("TRAKE_ALLOW_MISSES", "false")
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    with pytest.raises(ValueError, match="no single video covers every event"):
        provider.handle({"query_type": "trake", "events": ["t0"] * 7, "top_k": 5})


def test_trake_partial_alignment_fills_missing_events(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    # Only 6 indexed frames: 7 strictly increasing events cannot all match.
    results = provider.handle({"query_type": "trake", "events": ["t0"] * 7, "top_k": 5})
    row = results[0]
    assert row["missing_events"]
    assert len(row["frame_ids"]) == 7
    assert all(isinstance(f, int) and f >= 0 for f in row["frame_ids"])


def _row(video, frame, score):
    return {"video_id": video, "source_frame_index_zero_based": frame, "score": score}


def test_trake_alignment_picks_highest_scoring_video_not_first_by_id():
    per_event = [
        [_row("A", 1, 0.2), _row("Z", 1, 0.9)],
        [_row("A", 5, 0.2), _row("Z", 5, 0.9)],
    ]
    video, chain = align_trake_events(per_event)
    assert video == "Z"
    assert [r["source_frame_index_zero_based"] for r in chain] == [1, 5]


def test_trake_alignment_recovers_sequence_greedy_would_miss():
    # Event 1's best hit (frame 50) leaves nothing later for event 2, but
    # frames 10 -> 20 form a valid chain.
    per_event = [
        [_row("V", 50, 0.9), _row("V", 10, 0.6)],
        [_row("V", 20, 0.8)],
    ]
    video, chain = align_trake_events(per_event)
    assert video == "V"
    assert [r["source_frame_index_zero_based"] for r in chain] == [10, 20]


def test_trake_alignment_maximizes_total_score():
    per_event = [
        [_row("V", 1, 0.9), _row("V", 3, 0.5)],
        [_row("V", 2, 0.1), _row("V", 4, 0.9)],
    ]
    _, chain = align_trake_events(per_event)
    assert [r["source_frame_index_zero_based"] for r in chain] == [1, 4]


def test_trake_alignment_requires_strictly_increasing_frames():
    per_event = [[_row("V", 3, 0.9)], [_row("V", 3, 0.9)]]
    assert align_trake_events(per_event) is None


def test_trake_frame_ids_follow_submission_policy(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    provider._initialize()
    for payload in provider._bundle.resolver.payloads.values():
        payload["submission_frame_id"] = payload["source_frame_index_zero_based"] + 1
    row = provider.handle({"query_type": "trake", "events": ["t0", "t2"], "top_k": 5})[0]
    assert row["frame_ids"] == [1, 3]
    assert row["frame_id"] == 1
    assert row["source_frame_index_zero_based"] == 0
    assert row["frame_uid"] == _canonical_uid(0)


def test_lexical_matches_text_that_lost_its_diacritics():
    assert lexical_score("60 giây", "htvo hd 06:30:11 giay") > 0.0
    assert lexical_score("bien so", "biển số xe") == lexical_score("biển số", "biển số xe")


def test_lexical_never_matches_two_different_accents():
    assert lexical_score("bán", "bạn") == 0.0


def test_lexical_unifies_old_and_new_tone_placement():
    assert lexical_score("khánh hòa", "khánh hoà") == 1.0
    assert lexical_score("thủy điện", "thuỷ điện") == 1.0


def test_lexical_phrase_requires_whole_tokens():
    assert lexical_score("ba con", "ba conan") < 1.0
    assert lexical_score("xe 79", "xe 790 khác") < 1.0
    assert lexical_score("ba con", "có ba con mèo") == 1.0


def test_trake_empty_events_rejected(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    with pytest.raises(ValueError, match="non-empty ordered events"):
        provider.handle({"query_type": "trake", "events": [], "top_k": 5})


def test_qa_attaches_evidence_answer(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    results = provider.handle(
        {"query_type": "qa", "query": "bien so 50h 12345", "top_k": 6}
    )
    answered = [row for row in results if row.get("answer")]
    assert answered
    assert answered[0]["answer"] == "bien so 50H 12345"
    assert len(answered[0]["answer"]) <= 100


def test_qa_remote_budget_caps_calls_and_keeps_rest_extractive(runtime, tmp_path):
    import json as _json

    from backend.app.services.qa_answer_synthesizer import QAAnswerSynthesizer

    root, _, _ = runtime
    # One OCR row per indexed frame timestamp so every Top-K row carries
    # evidence and would trigger a remote call without a budget.
    ocr = [
        {
            "video_id": VIDEO,
            "timestamp_seconds": float(i * 10),
            "raw_text": "bien so 50H 12345",
            "normalized_text": "biển số 50h 12345",
        }
        for i in range(6)
    ]
    (root / "ocr" / f"{VIDEO}.json").write_text(_json.dumps(ocr), encoding="utf-8")

    model_dir = _touch_model(tmp_path / "model")
    calls = {"n": 0}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *args): pass

        def read(self, limit):
            return _json.dumps({"choices": [{"message": {"content": "câu trả lời"}}]}).encode()

    def opener(request, timeout):
        calls["n"] += 1
        return Resp()

    synth = QAAnswerSynthesizer(
        backend="remote_llm", base_url="http://nas/v1", api_key="k",
        remote_top_n=5, opener=opener,
    )
    provider = _search(runtime, model_dir, "x")
    provider.answer_synthesizer = synth
    results = provider.handle({"query_type": "qa", "query": "50h 12345", "top_k": 6})

    assert len(results) == 6
    # Hard budget: at most QA_ANSWER_REMOTE_TOP_N remote calls per query.
    assert calls["n"] == 5
    assert synth.remote_calls == 5
    for row in results[:5]:
        assert row["answer_backend"] == "remote_llm"
        assert row["answer_status"] == "ok"
    # Rows beyond the budget stay deterministically extractive.
    assert results[5]["answer_backend"] == "extractive"
    assert results[5]["answer_status"] == "disabled"


def test_qa_remote_does_not_change_retrieval_ordering_or_scores(runtime, tmp_path):
    import json as _json

    from backend.app.services.qa_answer_synthesizer import QAAnswerSynthesizer

    model_dir = _touch_model(tmp_path / "model")
    calls = {"n": 0}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *args): pass

        def read(self, limit):
            return _json.dumps({"choices": [{"message": {"content": "câu trả lời"}}]}).encode()

    def opener(request, timeout):
        calls["n"] += 1
        return Resp()

    def provider_with_remote():
        provider = _search(runtime, model_dir, "x")
        provider.answer_synthesizer = QAAnswerSynthesizer(
            backend="remote_llm", base_url="http://nas/v1", api_key="k",
            remote_top_n=10, opener=opener,
        )
        return provider

    qa_results = provider_with_remote().handle(
        {"query_type": "qa", "query": "bien so 50h 12345", "top_k": 6}
    )
    kis_results = provider_with_remote().handle(
        {"query_type": "kis", "query": "bien so 50h 12345", "top_k": 6}
    )
    assert calls["n"] >= 1  # remote synthesis actually ran for the QA pass
    assert len(qa_results) == len(kis_results)
    for qa_row, kis_row in zip(qa_results, kis_results):
        assert qa_row["frame_uid"] == kis_row["frame_uid"]
        assert qa_row["score"] == kis_row["score"]
        assert qa_row["visual_score"] == kis_row["visual_score"]
        assert qa_row["ocr_score"] == kis_row["ocr_score"]
        assert qa_row["asr_score"] == kis_row["asr_score"]


def test_qa_remote_abstention_keeps_remote_provenance(runtime, tmp_path):
    import json as _json

    from backend.app.services.qa_answer_synthesizer import QAAnswerSynthesizer

    model_dir = _touch_model(tmp_path / "model")

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *args): pass

        def read(self, limit):
            return _json.dumps({"choices": [{"message": {"content": "Không đủ bằng chứng."}}]}).encode()

    def opener(request, timeout):
        return Resp()

    synth = QAAnswerSynthesizer(
        backend="remote_llm", base_url="http://nas/v1", api_key="k",
        remote_top_n=1, opener=opener,
    )
    provider = _search(runtime, model_dir, "x")
    provider.answer_synthesizer = synth
    results = provider.handle({"query_type": "qa", "query": "bien so 50h 12345", "top_k": 2})
    assert results[0]["answer"] == "Không đủ bằng chứng."
    assert results[0]["answer_backend"] == "remote_llm"
    assert results[0]["answer_status"] == "abstained"


def test_image_search_explicit_error(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    with pytest.raises(RuntimeError, match="image search is not supported"):
        provider.search_image(object(), top_k=5)
    with pytest.raises(RuntimeError, match="image search is not supported"):
        provider.handle({"query_type": "image", "query": "x", "top_k": 5})


def test_capabilities_reported(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    caps = provider.status()["capabilities"]
    assert caps == {
        "kis": True, "qa": True, "trake": True, "image": False,
        "thumbnails": False, "raw_video_preview": False,
    }


def test_search_is_readonly(runtime, tmp_path):
    model_dir = _touch_model(tmp_path / "model")
    root, _, _ = runtime
    before = sorted(
        (str(p.relative_to(root)), p.stat().st_mtime_ns)
        for p in root.rglob("*") if p.is_file()
    )
    provider = _search(runtime, model_dir, "x")
    provider.handle({"query_type": "kis", "query": "t3", "top_k": 4})
    after = sorted(
        (str(p.relative_to(root)), p.stat().st_mtime_ns)
        for p in root.rglob("*") if p.is_file()
    )
    assert after == before


def test_create_app_defaults_to_qwen_backend(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    monkeypatch.delenv("SEARCH_BACKEND", raising=False)
    monkeypatch.delenv("SEARCH_ENCODER", raising=False)
    client = TestClient(create_app(media_root=tmp_path))
    health = client.get("/health").json()
    assert health["search"]["backend"] == "qwen3_vl"
    assert health["search"]["capabilities"]["kis"] is True
    assert health["search"]["capabilities"]["image"] is False
    assert client.get("/health/ready").status_code == 503


def test_create_app_selects_provider_by_env(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    monkeypatch.setenv("SEARCH_BACKEND", "qwen3_vl")
    client = TestClient(create_app(media_root=tmp_path))
    health = client.get("/health").json()
    assert health["search"]["backend"] == "qwen3_vl"
    assert health["search_configured"] is True
    assert client.get("/health/ready").status_code == 503


def test_create_app_accepts_legacy_encoder_alias(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    monkeypatch.delenv("SEARCH_BACKEND", raising=False)
    monkeypatch.setenv("SEARCH_ENCODER", "qwen3_vl")
    client = TestClient(create_app(media_root=tmp_path))
    assert client.get("/health").json()["search"]["backend"] == "qwen3_vl"


def test_create_app_legacy_siglip_backend(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    monkeypatch.setenv("SEARCH_BACKEND", "siglip2")
    client = TestClient(create_app(media_root=tmp_path))
    search = client.get("/health").json()["search"]
    assert "backend" not in search
    assert search["configured"] is True


def test_create_app_rejects_unknown_backend(monkeypatch):
    from backend.app.main import create_app

    monkeypatch.setenv("SEARCH_BACKEND", "banana")
    with pytest.raises(RuntimeError, match="Unknown SEARCH_BACKEND"):
        create_app()


def test_api_runtime_errors_are_sanitized(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    class FailingProvider:
        configured = True
        processed_root = tmp_path
        last_query_plan = None
        last_query_metrics = {}

        def handle(self, request):
            raise RuntimeError("secret path /srv/private/model")

        def status(self):
            return {"backend": "test", "capabilities": {"image": False}}

        def readiness(self):
            return {"ready": True, "generation_id": "test"}

        def search_image(self, image, top_k=100, deduplicate=True):
            raise RuntimeError("secret path /srv/private/image")

    monkeypatch.delenv("DEBUG_API_ERRORS", raising=False)
    client = TestClient(create_app(configured_search=FailingProvider()))
    response = client.post("/api/search", json={"query": "x", "query_type": "kis"})
    assert response.status_code == 503
    assert response.json()["detail"] == "search is unavailable"
    assert "/srv/private" not in response.text

    image_response = client.post(
        "/api/search/image",
        content=b"not-even-read",
        headers={"content-type": "image/jpeg"},
    )
    assert image_response.status_code == 503
    assert image_response.json()["detail"] == "image search is not supported by the active search backend"
    assert "/srv/private" not in image_response.text


def test_siglip_backend_refuses_qwen_index(tmp_path):
    """SigLIP2 must never silently query a Qwen-built generation."""
    from backend.app.services.configured_search import ConfiguredSearch

    root = tmp_path / "runtime"
    (root / "index").mkdir(parents=True)
    _write_generation(root / "index", dim=4, n=2, backend="qwen3_vl_embedding_2b")
    provider = ConfiguredSearch(processed_root=root)
    ready = provider.readiness()
    assert ready["ready"] is False
    assert "SEARCH_BACKEND" in ready["reason"]
    with pytest.raises(RuntimeError, match="Qwen3-VL embeddings"):
        provider._initialize()


def test_lexical_cross_accent_matching_is_one_to_one():
    # Three accented query tokens must not all reuse the single "ban".
    assert lexical_score("bán bạn bàn", "ban xe") < 1.0
    assert lexical_score("bán bạn bàn", "ban xe") == lexical_score("ban xe", "bán bạn bàn")
    # An unaccented query token still matches one accented text token.
    assert lexical_score("ban", "bán bạn") == 2.0 * 1 / (1 + 2)


def test_text_record_uids_maps_ocr_frame_and_asr_span():
    from backend.app.services.qwen_runtime_search import (
        build_frame_lookup,
        build_timeline,
        span_uids,
        text_record_uids,
    )

    payloads = {f"V:{i}": {"video_id": "V", "source_frame_index_zero_based": i * 25,
                           "timestamp_seconds": float(i * 10)} for i in range(6)}
    timeline = build_timeline(payloads)
    lookup = build_frame_lookup(payloads)
    assert span_uids(timeline, "V", 9.0, 31.0) == ["V:1", "V:2", "V:3"]
    ocr = {"video_id": "V", "timestamp_seconds": 49.0, "source_index": 50}
    assert text_record_uids(ocr, timeline, lookup) == ["V:2"]
    unindexed = {"video_id": "V", "timestamp_seconds": 49.0, "source_index": 51}
    assert text_record_uids(unindexed, timeline, lookup) == ["V:5"]
    asr = {"video_id": "V", "timestamp_seconds": 15.0, "start": 9.5, "end": 21.0}
    assert text_record_uids(asr, timeline, lookup) == ["V:1", "V:2"]
    gap = {"video_id": "V", "timestamp_seconds": 14.0, "start": 13.0, "end": 15.0}
    assert text_record_uids(gap, timeline, lookup) == ["V:1"]


def test_text_scoring_v2_flag(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_TEXT_SCORING", "v2")
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    results = provider.handle({"query_type": "kis", "query": "biển số 50H-12345", "top_k": 6})
    ocr_hit = next(row for row in results if row["ocr_score"] > 0.0)
    assert ocr_hit["frame_uid"] == _canonical_uid(1)
    asr_rows = provider.handle({"query_type": "kis", "query": "anh ta đang nói chuyện", "top_k": 6})
    asr_uids = {row["frame_uid"] for row in asr_rows if row["asr_score"] > 0.0}
    # ASR segment 25-35 s, padded 2 s -> only the frame at 30 s.
    assert asr_uids == {_canonical_uid(3)}


def test_text_scoring_rejects_unknown_mode(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_TEXT_SCORING", "bm99")
    with pytest.raises(ValueError, match="SEARCH_TEXT_SCORING"):
        _search(runtime, _touch_model(tmp_path / "model"), "x")


def test_ranking_options_apply_to_kis_but_not_trake_pools(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_FUSION", "rrf")
    monkeypatch.setenv("SEARCH_PER_VIDEO_EARLY", "2")
    monkeypatch.setenv("SEARCH_DIVERSIFY_EARLY_CUTOFF", "20")
    model_dir = _touch_model(tmp_path / "model")
    provider = _search(runtime, model_dir, "x")
    rows = provider.handle({"query_type": "kis", "query": "t0", "top_k": 6})
    assert len(rows) == 2  # one video, early quota 2
    assert rows[0]["frame_uid"] == _canonical_uid(0)
    assert len(provider.search_single("t0", top_k=6, diversify=False)) == 6
    trake = provider.handle({"query_type": "trake", "events": ["t0", "t2"], "top_k": 5})
    assert trake[0]["frame_ids"] == [0, 2]


class _ImageStubEncoder(StubEncoder):
    def encode_images(self, images, dimension):
        out = np.zeros((len(images), dimension), dtype=np.float32)
        for row, image in enumerate(images):
            out[row, image % dimension] = 1.0
        return out


def test_dense_refine_moves_kis_and_trake_frames(runtime, tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("SEARCH_DENSE_REFINE", "true")
    root, _, _ = runtime
    provider = QwenRuntimeSearch(
        processed_root=root,
        model_dir=_touch_model(tmp_path / "model"),
        encoder_factory=lambda: _ImageStubEncoder(4),
    )
    # One dense frame per second; only the frame at 12 s matches query "t0"
    # (axis 0). The keyframe at 10 s searches [6 s, 14 s] and must move there.
    dense = [SimpleNamespace(source_frame_index_zero_based=i, timestamp_seconds=float(i), image=(0 if i == 12 else 1))
             for i in range(60)]
    monkeypatch.setattr(provider, "_decode_window",
        lambda video_id, start, end: [f for f in dense if start <= f.timestamp_seconds <= end])
    provider._initialize()
    rows = provider.search_single("t1", top_k=3)
    assert rows[0]["frame_uid"] == _canonical_uid(1)
    refined = provider._dense_refine("t0", [dict(rows[0], visual_score=0.0)])
    assert refined[0]["dense_refined"] is True and refined[0]["frame_id"] == 12
    assert refined[0]["indexed_frame_id"] == 1
    trake = provider.handle({"query_type": "trake", "events": ["t0", "t2"], "top_k": 2})
    assert trake[0]["frame_ids"] == sorted(trake[0]["frame_ids"])
    assert "indexed_frame_ids" in trake[0]


def test_dense_refine_is_off_by_default(runtime, tmp_path):
    provider = QwenRuntimeSearch(
        processed_root=runtime[0],
        model_dir=_touch_model(tmp_path / "model"),
        encoder_factory=lambda: _ImageStubEncoder(4),
    )
    rows = provider.handle({"query_type": "kis", "query": "t0", "top_k": 2})
    assert all("dense_refined" not in row for row in rows)


def test_qwen_embedder_encode_images_truncates_and_normalises():
    import torch

    from backend.app.embeddings.qwen3_vl import Qwen3VlLocalEmbedder

    class FakeEmbedder:
        max_length = 256

        def process(self, inputs, normalize=False):
            assert all("image" in item and "instruction" not in item for item in inputs)
            # HD keyframes need far more than the 256-token query budget.
            assert self.max_length >= 2048
            return torch.tensor([[3.0, 4.0, 9.0], [0.0, 2.0, 9.0]])

    embedder = Qwen3VlLocalEmbedder(model_dir="unused")
    embedder._embedder = FakeEmbedder()
    vectors = embedder.encode_images(["a", "b"], 2)
    assert vectors.shape == (2, 2) and vectors.dtype == np.float32
    assert np.allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])
    assert embedder.encode_images([], 2).shape == (0, 2)
    assert embedder._embedder.max_length == 256  # query budget restored


def test_qa_span_mode_answers_from_best_evidence(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("QA_EXTRACTIVE_MODE", "span")
    provider = _search(runtime, _touch_model(tmp_path / "model"), "x")
    rows = provider.handle({"query_type": "qa", "query": "Biển số xe là gì?", "top_k": 6})
    ocr_row = next(row for row in rows if row["ocr_score"] > 0.0)
    assert "50H" in ocr_row["answer"] and ocr_row["answer_backend"] == "extractive"


def test_qa_mode_rejects_unknown_value(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("QA_EXTRACTIVE_MODE", "llm")
    with pytest.raises(ValueError, match="QA_EXTRACTIVE_MODE"):
        _search(runtime, _touch_model(tmp_path / "model"), "x")


def test_qa_decompose_searches_with_question_variant(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_QA_DECOMPOSE", "true")
    provider = _search(runtime, _touch_model(tmp_path / "model"), "x")
    provider._initialize()
    seen = []
    original = provider._encoder.encode_query

    def spy(query, dimension):
        seen.append(query)
        return original(query, dimension)

    provider._encoder.encode_query = spy
    provider.handle({"query_type": "qa", "query": "Biển số xe t2 là gì?", "top_k": 3})
    assert seen == ["Biển số xe t2 là gì?", "Biển số xe t2"]
    seen.clear()
    provider.handle({"query_type": "kis", "query": "Biển số xe t2 là gì?", "top_k": 3})
    assert seen == ["Biển số xe t2 là gì?"]


def test_search_variants_keep_best_visual_score_per_frame(runtime, tmp_path):
    provider = _search(runtime, _touch_model(tmp_path / "model"), "x")
    single = {row["frame_uid"]: row["visual_score"] for row in provider.search_single("t0", top_k=6)}
    merged = {row["frame_uid"]: row["visual_score"]
              for row in provider.search_single("t0", top_k=6, variants=["t2"])}
    assert single[_canonical_uid(0)] == 1.0 and single[_canonical_uid(2)] == 0.0
    assert merged[_canonical_uid(0)] == 1.0 and merged[_canonical_uid(2)] == 1.0


@pytest.mark.parametrize("offset", [0, 1])
def test_trake_leading_miss_interpolates_source_frames_before_the_id_offset(offset):
    from types import SimpleNamespace

    from backend.app.services.qwen_runtime_search import _trake_positions

    matched = {"frame_id": 1 + offset, "source_frame_index_zero_based": 1, "timestamp_seconds": 0.04}
    path = SimpleNamespace(matched=[matched])
    frame_ids, source, timestamp = _trake_positions(path, [None, None, (1, 0.04)])
    assert frame_ids == [offset, offset, 1 + offset]
    assert source == 0 and timestamp == 0.0


def test_qa_vlm_is_off_by_default(runtime, tmp_path):
    provider = _search(runtime, _touch_model(tmp_path / "model"), "x")
    provider._decode_frames = lambda *args: pytest.fail("decoded with the flag off")
    provider.handle({"query_type": "qa", "query": "Biển số xe là gì?", "top_k": 3})
    assert provider.vlm_ask is None and "qa_vlm" not in provider.last_query_metrics


def test_qa_vlm_flag_answers_from_decoded_frames(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("QA_VLM_ENABLED", "true")
    monkeypatch.setenv("QA_VLM_MODEL_DIR", str(tmp_path / "vlm-4b"))
    provider = _search(runtime, _touch_model(tmp_path / "model"), "x")
    prompts = []

    def ask(image, prompt):
        prompts.append(prompt)
        return '{"tiles": [1]}' if prompt.startswith("Ảnh này ghép") else "50H"

    provider.vlm_ask = ask
    provider._decode_frames = lambda video_id, timestamps: {
        time: Image.new("RGB", (64, 36)) for time in timestamps}
    rows = provider.handle({"query_type": "qa", "query": "Biển số xe là gì?", "top_k": 3})
    assert (rows[0]["answer"], rows[0]["answer_backend"], rows[0]["answer_model"]) == ("50H", "vlm", "vlm-4b")
    assert all(row["answer_backend"] == "extractive" for row in rows[1:])
    assert provider.last_query_metrics["qa_vlm"]["status"] == "ok"
    assert len(prompts) == 2
    provider.handle({"query_type": "kis", "query": "Biển số xe", "top_k": 3})
    assert len(prompts) == 2 and "qa_vlm" not in provider.last_query_metrics
