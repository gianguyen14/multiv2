import pytest

from backend.app.retrieval.fusion_ranking import (
    RankingConfig,
    boost_neighbors,
    diversify_rows,
    fuse_scores,
    normalize_visual,
    ranking_config_from_env,
)


def test_default_linear_fusion_matches_verified_formula():
    visual = [("a", 0.9), ("b", 0.5), ("c", 0.1)]
    fused = fuse_scores(visual, [("b", 1.0)], [("d", 0.5)], RankingConfig())
    assert fused["a"] == pytest.approx(0.70)
    assert fused["b"] == pytest.approx(0.70 * 0.5 + 0.18)
    assert fused["c"] == pytest.approx(0.0)
    assert fused["d"] == pytest.approx(0.12 * 0.5)


def test_rrf_fusion_uses_ranks_and_weights():
    config = RankingConfig(fusion="rrf", weights=(1.0, 1.0, 0.0), rrf_k=60)
    fused = fuse_scores([("a", 0.9), ("b", 0.8)], [("b", 0.3)], [("a", 1.0)], config)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_visual_range_floor_keeps_flat_lists_flat():
    assert normalize_visual([0.11, 0.10, 0.09]) == pytest.approx([1.0, 0.5, 0.0])
    assert normalize_visual([0.11, 0.10, 0.09], floor=0.1) == pytest.approx([0.2, 0.1, 0.0])
    assert normalize_visual([0.62, 0.40, 0.38], floor=0.1) == pytest.approx([1.0, 0.0833, 0.0], abs=1e-3)
    assert normalize_visual([0.5, 0.5]) == [1.0, 1.0]
    assert normalize_visual([0.5, 0.5], floor=0.1) == [0.0, 0.0]


def test_neighbor_boost_rewards_supported_frames_only():
    timeline = {"V": [(0.0, "v0"), (5.0, "v1"), (10.0, "v2"), (15.0, "v3")], "W": [(0.0, "w0")]}
    scores = {"v1": 1.0, "v2": 0.2, "v3": 0.1, "w0": 0.5}
    video_of = {"v1": "V", "v2": "V", "v3": "V", "w0": "W"}
    boosted = boost_neighbors(scores, timeline, video_of, RankingConfig(neighbor_boost=0.1, neighbor_window=2))
    assert boosted["v2"] == pytest.approx(0.2 + 0.1 * 1.0 + 0.1 * 0.1)
    assert boosted["v3"] == pytest.approx(0.1 + 0.1 * 1.0 / 2 + 0.1 * 0.2)
    assert boosted["w0"] == 0.5
    assert "v0" not in boosted
    assert boost_neighbors(scores, timeline, video_of, RankingConfig()) == scores


def _rows(*items):
    return [{"video_id": v, "timestamp_seconds": t, "score": s} for v, t, s in items]


def test_diversify_temporal_nms_and_quotas():
    rows = _rows(("A", 10, 0.9), ("A", 11, 0.8), ("A", 30, 0.7), ("B", 10, 0.6), ("A", 60, 0.5))
    assert diversify_rows(rows, RankingConfig(), 3) == rows[:3]
    nms = diversify_rows(rows, RankingConfig(diversify_gap_s=3.0), 10)
    assert [(r["video_id"], r["timestamp_seconds"]) for r in nms] == [("A", 10), ("A", 30), ("B", 10), ("A", 60)]
    quota = diversify_rows(rows, RankingConfig(early_cutoff=2, early_per_video=1, late_per_video=0), 10)
    assert [(r["video_id"], r["timestamp_seconds"]) for r in quota][:2] == [("A", 10), ("B", 10)]


def test_ranking_config_from_env(monkeypatch):
    monkeypatch.setenv("SEARCH_FUSION", "RRF")
    monkeypatch.setenv("SEARCH_FUSION_WEIGHTS", "1,0.6,0.5")
    monkeypatch.setenv("SEARCH_DIVERSIFY_GAP_S", "3")
    config = ranking_config_from_env()
    assert config.fusion == "rrf" and config.weights == (1.0, 0.6, 0.5)
    assert config.diversify_gap_s == 3.0
    monkeypatch.setenv("SEARCH_FUSION", "max")
    with pytest.raises(ValueError, match="SEARCH_FUSION"):
        ranking_config_from_env()
    monkeypatch.setenv("SEARCH_FUSION", "linear")
    monkeypatch.setenv("SEARCH_FUSION_WEIGHTS", "1,2")
    with pytest.raises(ValueError, match="three values"):
        ranking_config_from_env()
