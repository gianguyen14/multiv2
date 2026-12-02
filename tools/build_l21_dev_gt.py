"""Build the L21 keyframe dev ground truth from ``tools/l21_dev_gt_spec.json``.

Each spec item names a keyframe range ``n: [start, end]`` (AIC map-keyframes
numbering). Windows become source-frame intervals
``[frame_idx(start), frame_idx(end + 1) - 1]``; the last keyframe of a video
extends ``TAIL_FRAMES`` frames. Output follows ``docs/competition_data.md``.

Usage:
    python -m tools.build_l21_dev_gt --map-keyframes data/raw/aic25/map-keyframes \
        [--output data/competition/l21_dev]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = Path(__file__).with_name("l21_dev_gt_spec.json")
TAIL_FRAMES = 90  # 3 s at 30 fps after a video's last keyframe


def load_map(path: Path) -> dict[int, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {int(row["n"]): int(row["frame_idx"]) for row in csv.DictReader(handle)}


def window(frames: dict[int, int], start_n: int, end_n: int) -> list[int]:
    if start_n not in frames or end_n not in frames or end_n < start_n:
        raise ValueError(f"keyframe range {start_n}-{end_n} is not in the map")
    end = frames[end_n + 1] - 1 if end_n + 1 in frames else frames[end_n] + TAIL_FRAMES
    return [frames[start_n], max(end, frames[start_n])]


def build(spec: dict, maps: dict[str, dict[int, int]]) -> dict[str, list[dict]]:
    out = {"kis": [], "qa": [], "trake": []}
    for kind in ("kis", "qa"):
        for index, item in enumerate(spec[kind], 1):
            frames = maps[item["video_id"]]
            start, end = window(frames, *item["n"])
            row = {"query_id": f"l21-{kind}-{index:03d}", "query": item["query"], "video_id": item["video_id"],
                   "start_frame": start, "end_frame": end,
                   "extra_intervals": [window(frames, *extra) for extra in item.get("extra_n", [])]}
            if kind == "qa":
                row["answers"] = item["answers"]
            out[kind].append(row)
    for index, item in enumerate(spec["trake"], 1):
        frames = maps[item["video_id"]]
        windows = [window(frames, *event["n"]) for event in item["events"]]
        if any(b[0] <= a[1] for a, b in pairwise(windows)):
            raise ValueError(f"TRAKE item {index} windows are not strictly ordered")
        out["trake"].append({"query_id": f"l21-trake-{index:03d}", "video_id": item["video_id"],
                             "events": [event["text"] for event in item["events"]],
                             "windows": [{"start_frame": a, "end_frame": b} for a, b in windows]})
    return out


def write(dataset: dict[str, list[dict]], spec: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for kind in ("kis", "qa", "trake"):
        path = output / f"{kind}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dataset[kind]), encoding="utf-8")
        digest.update(path.read_bytes())
    manifest = {
        "dataset_id": spec["dataset_id"],
        "authoring": spec["authoring"],
        "excluded": spec["excluded"],
        "videos": sorted({row["video_id"] for rows in dataset.values() for row in rows}),
        "counts": {kind: len(rows) for kind, rows in dataset.items()},
        "sha256": digest.hexdigest(),
        "limitations": [
            "Model-authored from keyframes and not human-verified; spot-check before trusting small deltas.",
            "Windows are keyframe spans, and every window contains indexed keyframes, so this measures ranking, not frame localisation.",
            "Run the cross-video duplicate audit after indexing: repeated news footage makes a query ambiguous.",
            "Frame IDs are zero-based source frames (map-keyframes frame_idx).",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map-keyframes", default=str(ROOT / "data/raw/aic25/map-keyframes"))
    parser.add_argument("--output", default=str(ROOT / "data/competition/l21_dev"))
    args = parser.parse_args(argv)
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    videos = {item["video_id"] for kind in ("kis", "qa", "trake") for item in spec[kind]}
    maps = {video: load_map(Path(args.map_keyframes) / f"{video}.csv") for video in videos}
    print(json.dumps(write(build(spec, maps), spec, Path(args.output)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
