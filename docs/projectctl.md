# Project Control CLI

`projectctl.py` is the operator entrypoint. It orchestrates existing modules and does not implement retrieval, indexing, OCR, ASR, KIS, Q&A, or TRAKE algorithms itself.

```bash
python projectctl.py doctor
python projectctl.py status
python projectctl.py info

python projectctl.py backend
python projectctl.py frontend
python projectctl.py dev

python projectctl.py ingest /path/to/videos
python projectctl.py preprocess /path/to/videos
python projectctl.py ocr /path/to/video-or-directory
python projectctl.py asr /path/to/video-or-directory
python projectctl.py index

python projectctl.py search "query"
python projectctl.py kis "query"
python projectctl.py qa "question"
python projectctl.py trake '["event one", "event two"]'

python projectctl.py evaluate --competition --ground-truth data/competition/ground_truth
python projectctl.py benchmark
python projectctl.py test
python projectctl.py clean --staging
```

Common options are `--json`, `--verbose`, and `--output PATH`. Search output is JSON by default with `--json`; an `.csv` output path writes tabular KIS/Q&A candidates. TRAKE accepts a JSON array, an object containing `events`, a JSON file, or pipe-separated event text.

Runtime configuration:

```bash
export VIDEO_PROCESSED_ROOT=/path/to/processed/videos
export SEARCH_MODEL_DEVICE=cpu
```

`preprocess` resumes M15 ingest by default, publishes the visual index, then runs OCR and ASR independently. Missing OCR is reported and skipped; it does not prevent visual ingestion or ASR. Explicit `ocr` fails with an actionable install message when Tesseract is absent. Faster Whisper model weights must already be cached or be downloadable.

`doctor` is the authoritative readiness summary. It checks FFmpeg/Faster Whisper, Tesseract, English/Vietnamese OCR language packs, competition ground truth, configured production index, and optional browser automation.

The server commands expose the same FastAPI application because the current frontend is served by FastAPI. `frontend` is retained as an operator alias rather than introducing a second development server.

## Retrieval evaluation and A/B comparison

`evaluate --competition` scores KIS, Q&A and TRAKE against `data/competition/ground_truth/{kis,qa,trake}.jsonl` (schema: `docs/competition_data.md`) with the mean of R@1/5/20/50/100. Q&A runs through the `qa` request type so the synthesized `answer` is scored, and every ranked TRAKE alignment is submitted, not only the first.

The report adds per-kind `queries`, `latency_ms_p50` and `latency_ms_p95`, and a top-level `queries` map with each query's R@k, `first_hit_rank` and latency.

```bash
# 1. Baseline on the current configuration
python projectctl.py evaluate --competition --save-baseline eval/baselines/base.json --json
# 2. Candidate configuration (e.g. a new scoring flag), compared query by query
SEARCH_SCORING=v2 python projectctl.py evaluate --competition --compare eval/baselines/base.json --json
```

`--compare` reports per-kind `delta`, a paired bootstrap 95% CI of the overall delta (`paired_delta_ci95`, queries paired by `query_id`), and how many queries changed. The interval is only reported when all three kinds have the same query IDs in both reports. Treat a change as an improvement only when the whole CI is above zero; `--max-regression` fails the run when the overall delta drops below the given threshold.
