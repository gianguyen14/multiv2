import json

from backend.app.competition_evaluation import evaluate_competition


def test_competition_evaluator_reports_all_cutoffs(tmp_path):
    (tmp_path / "kis.jsonl").write_text(json.dumps({"query_id": "k", "query": "x", "video_id": "v", "start_frame": 1, "end_frame": 2}) + "\n")
    (tmp_path / "qa.jsonl").write_text(json.dumps({"query_id": "q", "query": "x", "video_id": "v", "start_frame": 1, "end_frame": 2, "answers": ["blue"]}) + "\n")
    (tmp_path / "trake.jsonl").write_text(json.dumps({"query_id": "t", "events": ["x"], "video_id": "v", "windows": [{"start_frame": 1, "end_frame": 2}]}) + "\n")
    runners = {
        "kis": lambda record: [{"video_id": "v", "frame_id": 1}],
        "qa": lambda record: [{"video_id": "v", "frame_id": 1, "answer": "BLUE"}],
        "trake": lambda record: [{"video_id": "v", "frame_ids": [2]}],
    }
    report = evaluate_competition(tmp_path, runners)
    assert report["final_score"] == 1
    assert all(report[kind][f"r@{cutoff}"] == 1 for kind in runners for cutoff in (1, 5, 20, 50, 100))


def _write_dataset(root):
    (root / "kis.jsonl").write_text(
        json.dumps({"query_id": "k1", "query": "x", "video_id": "v", "start_frame": 10, "end_frame": 12}) + "\n"
        + json.dumps({"query_id": "k2", "query": "y", "video_id": "v", "start_frame": 50, "end_frame": 52}) + "\n")
    (root / "qa.jsonl").write_text(json.dumps({"query_id": "q", "query": "x", "video_id": "v",
        "start_frame": 1, "end_frame": 2, "answers": ["màu xanh"]}) + "\n")
    (root / "trake.jsonl").write_text(json.dumps({"query_id": "t", "events": ["a", "b"], "video_id": "v",
        "windows": [{"start_frame": 1, "end_frame": 2}, {"start_frame": 5, "end_frame": 6}]}) + "\n")


def test_per_query_details_and_first_hit_rank(tmp_path):
    _write_dataset(tmp_path)
    runners = {
        "kis": lambda record: [{"video_id": "w", "frame_id": 0}] * 3 + [{"video_id": "v", "frame_id": 11}],
        "qa": lambda record: [{"video_id": "v", "frame_id": 1, "answer": "Màu Xanh"}],
        "trake": lambda record: [{"video_id": "v", "frame_ids": [1, 9]}],
    }
    report = evaluate_competition(tmp_path, runners)
    kis = {q["query_id"]: q for q in report["queries"]["kis"]}
    assert kis["k1"]["first_hit_rank"] == 4 and kis["k1"]["r@1"] == 0 and kis["k1"]["r@5"] == 1
    assert kis["k2"]["first_hit_rank"] is None
    assert report["kis"]["queries"] == 2 and "latency_ms_p95" in report["kis"]
    assert report["qa"]["final_score"] == 1
    assert report["trake"]["final_score"] == 0.5


def test_compare_reports_pairs_queries_and_bootstraps(tmp_path):
    from backend.app.competition_evaluation import compare_reports

    _write_dataset(tmp_path)
    miss = {
        "kis": lambda record: [],
        "qa": lambda record: [],
        "trake": lambda record: [],
    }
    hit = {
        "kis": lambda record: [{"video_id": "v", "frame_id": record.start_frame}],
        "qa": lambda record: [{"video_id": "v", "frame_id": 1, "answer": "màu xanh"}],
        "trake": lambda record: [{"video_id": "v", "frame_ids": [1, 5]}],
    }
    baseline = evaluate_competition(tmp_path, miss)
    current = evaluate_competition(tmp_path, hit)
    result = compare_reports(current, baseline, iterations=200)
    assert result["delta"]["final_score"] == 1.0
    assert result["paired_delta_ci95"] == [1.0, 1.0]
    assert result["paired_queries"] == {"kis": 2, "qa": 1, "trake": 1}
    assert result["changed_queries"]["kis"] == 2
    assert compare_reports(current, current)["paired_delta_ci95"] == [0.0, 0.0]


def test_qa_answer_containment_is_a_diagnostic_not_the_score(tmp_path):
    _write_dataset(tmp_path)
    runners = {
        "kis": lambda record: [],
        "qa": lambda record: [{"video_id": "v", "frame_id": 1, "answer": "Trời có màu xanh ngắt"}],
        "trake": lambda record: [],
    }
    report = evaluate_competition(tmp_path, runners)
    assert report["qa"]["final_score"] == 0
    assert report["qa"]["answer_contained@1"] == 1
    assert report["queries"]["qa"][0]["answer_contained_rank"] == 1


def test_qa_answer_containment_needs_the_interval_and_a_whole_word(tmp_path):
    _write_dataset(tmp_path)
    runners = {
        "kis": lambda record: [],
        "qa": lambda record: [{"video_id": "v", "frame_id": 99, "answer": "màu xanh"},
            {"video_id": "v", "frame_id": 1, "answer": "màu xanhh"}],
        "trake": lambda record: [],
    }
    report = evaluate_competition(tmp_path, runners)
    assert report["qa"]["answer_contained@5"] == 0
    assert report["queries"]["qa"][0]["answer_contained_rank"] is None


def test_compare_omits_the_interval_when_query_sets_differ():
    from backend.app.competition_evaluation import compare_reports

    def report(ids, score):
        queries = {kind: [{"query_id": i, "final_score": score} for i in ids] for kind in ("kis", "qa", "trake")}
        return {"final_score": score, "queries": queries, **{kind: {"final_score": score} for kind in queries}}

    result = compare_reports(report(["a", "b"], 1.0), report(["a"], 0.0))
    assert "paired_delta_ci95" not in result and result["delta"]["final_score"] == 1.0
    assert "paired_delta_ci95" in compare_reports(report(["a"], 1.0), report(["a"], 0.0))
