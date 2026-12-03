import random
import time
from pathlib import Path

from backend.app.competition_data import load_jsonl
from backend.app.retrieval.competition_scoring import CUTOFFS, competition_score, kis_r_score, trake_r_score
from backend.app.video.text_evidence import normalize_text

KINDS = ("kis", "qa", "trake")
MAX_CUTOFF = max(CUTOFFS)


def evaluate_competition(ground_truth_root, runners):
    root = Path(ground_truth_root)
    paths = {kind: root / f"{kind}.jsonl" for kind in KINDS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing competition ground truth: " + ", ".join(missing))
    reports, queries = {}, {}
    for kind, path in paths.items():
        records = load_jsonl(path, kind)
        query_reports = []
        for record in records:
            started = time.perf_counter()
            submissions = runners[kind](record)
            latency_ms = (time.perf_counter() - started) * 1000.0
            scorer = _scorer(kind, record)
            report = competition_score(submissions, scorer)
            query_reports.append({
                "query_id": record.query_id,
                **report,
                "first_hit_rank": _first_hit_rank(submissions, scorer),
                "latency_ms": round(latency_ms, 2),
                **({"answer_contained_rank": _contained_rank(submissions, record)} if kind == "qa" else {}),
            })
        reports[kind] = _mean_report(query_reports)
        if kind == "qa":
            reports[kind].update(_contained_summary(query_reports))
        queries[kind] = query_reports
    reports["final_score"] = sum(reports[kind]["final_score"] for kind in KINDS) / len(KINDS)
    reports["queries"] = queries
    return reports


def _scorer(kind, record):
    if kind == "kis":
        truth = {"video_id": record.video_id, "start_frame": record.start_frame, "end_frame": record.end_frame,
            "extra_intervals": record.extra_intervals}
        return lambda item: kis_r_score(item, truth)
    if kind == "qa":
        truth = {"video_id": record.video_id, "start_frame": record.start_frame, "end_frame": record.end_frame,
            "extra_intervals": record.extra_intervals}
        answers = {normalize_text(value) for value in record.answers}
        return lambda item: kis_r_score(item, truth) * float(
            normalize_text(item.get("answer", "")) in answers)
    truth = {"video_id": record.video_id,
        "event_windows": [(value["start_frame"], value["end_frame"]) for value in record.windows]}
    return lambda item: trake_r_score(item, truth)


def _first_hit_rank(submissions, scorer, limit=MAX_CUTOFF):
    for rank, item in enumerate(submissions[:limit], 1):
        if scorer(item) > 0.0:
            return rank
    return None


def _contained_rank(submissions, record, limit=MAX_CUTOFF):
    """Diagnostic only: first rank whose interval is hit and whose answer text contains a gold answer.

    Unlike the official QA score this does not need an exact answer match, so it shows
    whether retrieval and extraction find the evidence even when no short answer is produced.
    """
    truth = {"video_id": record.video_id, "start_frame": record.start_frame, "end_frame": record.end_frame,
        "extra_intervals": record.extra_intervals}
    golds = [f" {normalize_text(value)} " for value in record.answers if normalize_text(value)]
    for rank, item in enumerate(submissions[:limit], 1):
        text = f" {normalize_text(item.get('answer', ''))} "
        if kis_r_score(item, truth) > 0.0 and any(gold in text for gold in golds):
            return rank
    return None


def _contained_summary(query_reports):
    total = len(query_reports) or 1
    ranks = [report["answer_contained_rank"] for report in query_reports]
    return {f"answer_contained@{cutoff}": sum(1 for rank in ranks if rank and rank <= cutoff) / total
        for cutoff in (1, 5)}


def _mean_report(reports):
    keys = ("final_score", *(f"r@{cutoff}" for cutoff in CUTOFFS))
    if not reports:
        return {key: 0.0 for key in keys}
    summary = {key: sum(report[key] for report in reports) / len(reports) for key in keys}
    latencies = sorted(report["latency_ms"] for report in reports)
    summary["queries"] = len(reports)
    summary["latency_ms_p50"] = latencies[len(latencies) // 2]
    summary["latency_ms_p95"] = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
    return summary


def compare_reports(current, baseline, *, iterations=2000, seed=0):
    """Per-kind and overall deltas with a paired bootstrap 95% CI.

    Queries are paired by ``query_id`` within each kind. The overall statistic
    matches ``final_score`` (the mean of the per-kind means), so the interval is
    only reported when every kind has the same non-empty query set in both
    reports; otherwise it would describe different queries than the delta.
    """
    delta = {kind: current[kind]["final_score"] - baseline[kind]["final_score"]
        for kind in KINDS if kind in current and kind in baseline}
    delta["final_score"] = current["final_score"] - baseline["final_score"]
    paired = {}
    comparable = True
    for kind in KINDS:
        old = {q["query_id"]: q["final_score"] for q in baseline.get("queries", {}).get(kind, [])}
        new = {q["query_id"]: q["final_score"] for q in current.get("queries", {}).get(kind, [])}
        shared = sorted(set(old) & set(new))
        comparable = comparable and bool(shared) and set(old) == set(new)
        if shared:
            paired[kind] = [new[qid] - old[qid] for qid in shared]
    if not comparable:
        return {"delta": delta, "paired_queries": {kind: len(diffs) for kind, diffs in paired.items()}}
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        kind_means = []
        for diffs in paired.values():
            draw = [diffs[rng.randrange(len(diffs))] for _ in diffs]
            kind_means.append(sum(draw) / len(draw))
        samples.append(sum(kind_means) / len(kind_means))
    samples.sort()
    low = samples[int(0.025 * (iterations - 1))]
    high = samples[int(0.975 * (iterations - 1))]
    changed = {kind: sum(1 for value in diffs if value != 0.0) for kind, diffs in paired.items()}
    return {
        "delta": delta,
        "paired_delta_ci95": [round(low, 4), round(high, 4)],
        "paired_queries": {kind: len(diffs) for kind, diffs in paired.items()},
        "changed_queries": changed,
    }
