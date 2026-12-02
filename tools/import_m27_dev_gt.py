"""Convert the hand-labelled M27 three-video GT into the evaluator's schema.

Source: ``scripts/create_m27_three_video_gt.py`` (L22_V001-L22_V003, frame
intervals labelled on sequential PyAV decode order at 30 fps). Output:
``data/competition/ground_truth/{kis,qa,trake}.jsonl`` plus ``manifest.json``
(schema: ``docs/competition_data.md``).

Mapping:
- KIS / Q&A: first accepted interval -> start/end_frame, the rest ->
  ``extra_intervals``. Q&A ``accepted_answers`` -> ``answers``.
- TRAKE: ``ordered_intervals`` -> ``windows``.
- Negative (abstention) Q&A items are written to ``qa_negative.jsonl`` for
  reference only; the competition scorer has no abstention credit.

The older 12-video ``scripts/build_m27_gt.py`` set is deliberately not
imported: its windows are coarse ASR-derived guesses (some cover the first
200 s), its queries copy ASR mistranscriptions, and one TRAKE item is out of
order.

Usage:
    python -m tools.import_m27_dev_gt [--output data/competition/ground_truth]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SCRIPT = ROOT / "scripts" / "create_m27_three_video_gt.py"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _source_rows() -> dict[str, list[dict]]:
    """Run the source script's build() in a scratch directory and read its JSONL."""
    spec = importlib.util.spec_from_file_location("create_m27_three_video_gt", SOURCE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
        previous = Path.cwd()
        os.chdir(scratch)
        try:
            module.build()
            out = Path(scratch) / "data/validation/m27_three_video_gt/v1"
            return {name: _read_jsonl(out / f"{name}.jsonl") for name in ("kis", "qa", "qa_negative", "trake")}
        finally:
            os.chdir(previous)


def _intervals(item: dict) -> tuple[list[int], list[list[int]]]:
    intervals = item.get("accepted_intervals") or [item["accepted_frame_interval"]]
    first, *rest = ([int(a), int(b)] for a, b in intervals)
    return first, rest


def convert(source: dict[str, list[dict]]) -> dict[str, list[dict]]:
    kis, qa, qa_negative, trake = [], [], [], []
    for index, item in enumerate(source["kis"], 1):
        (start, end), extra = _intervals(item)
        kis.append({"query_id": f"m27-kis-{index:03d}", "query": item["query"], "video_id": item["video_id"],
                    "start_frame": start, "end_frame": end, "extra_intervals": extra})
    for index, item in enumerate(source["qa"], 1):
        (start, end), extra = _intervals(item)
        qa.append({"query_id": f"m27-qa-{index:03d}", "query": item["question"], "video_id": item["video_id"],
                   "start_frame": start, "end_frame": end, "answers": item["accepted_answers"],
                   "extra_intervals": extra})
    for index, item in enumerate(source["qa_negative"], 1):
        qa_negative.append({"query_id": f"m27-qa-neg-{index:03d}", "query": item["question"],
                            "expected": "abstain"})
    for index, item in enumerate(source["trake"], 1):
        trake.append({"query_id": f"m27-trake-{index:03d}", "events": item["events"], "video_id": item["video_id"],
                      "windows": [{"start_frame": int(a), "end_frame": int(b)} for a, b in item["ordered_intervals"]]})
    return {"kis": kis, "qa": qa, "qa_negative": qa_negative, "trake": trake}


def write(converted: dict[str, list[dict]], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for name in ("kis", "qa", "trake", "qa_negative"):
        _write_jsonl(output / f"{name}.jsonl", converted[name])
        digest.update((output / f"{name}.jsonl").read_bytes())
    manifest = {
        "dataset_id": "m27_three_video_dev",
        "source": "scripts/create_m27_three_video_gt.py (hand-labelled, PyAV display-order frames, 30 fps)",
        "videos": sorted({row["video_id"] for row in converted["kis"] + converted["qa"] + converted["trake"]}),
        "counts": {name: len(rows) for name, rows in converted.items()},
        "sha256": digest.hexdigest(),
        "limitations": [
            "Development set: 3 videos only; scores are not representative of the full corpus.",
            "Frame IDs are zero-based source frames; evaluate with VIDEO_FRAME_ID_POLICY=zero_based.",
            "The active index must contain L22_V001-L22_V003 for these queries to be answerable.",
            "Q&A answers are matched exactly after normalisation; qa_negative.jsonl is reference only.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(ROOT / "data/competition/ground_truth"))
    args = parser.parse_args(argv)
    manifest = write(convert(_source_rows()), Path(args.output))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
