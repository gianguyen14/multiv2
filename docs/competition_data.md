# Competition Data Contract

`data/competition/` is the internal import boundary for evaluation data. It is not an assertion about the organizer's eventual export format.

```text
data/competition/
├── videos/
└── ground_truth/
    ├── kis.jsonl
    ├── qa.jsonl
    └── trake.jsonl
```

Each JSONL file contains one JSON object per line.

## KIS

```json
{"query_id":"kis-001","query":"a cyclist crosses the road","video_id":"video_001","start_frame":500,"end_frame":510}
```

`start_frame` and `end_frame` are inclusive authoritative source-frame ordinals unless an imported dataset explicitly documents a different policy and converts it before writing this file.

KIS and Q&A records may add `extra_intervals`, a list of further inclusive `[start_frame, end_frame]` windows in the same video (for example a story reported twice). A submission is correct when its frame falls in any accepted window.

```json
{"query_id":"kis-002","query":"nhiệt độ đạt 40 độ C","video_id":"L22_V001","start_frame":700,"end_frame":950,"extra_intervals":[[10500,11000]]}
```

## Q&A

```json
{"query_id":"qa-001","query":"What color is the vehicle?","video_id":"video_002","start_frame":800,"end_frame":900,"answers":["màu xanh","blue"]}
```

`answers` contains accepted normalized semantic variants. Raw organizer labels should be preserved in the adapter source data.

## TRAKE

```json
{"query_id":"trake-001","events":["person enters","person sits"],"video_id":"video_003","windows":[{"start_frame":95,"end_frame":105},{"start_frame":145,"end_frame":155}]}
```

Events and windows are positional and must have equal non-zero lengths. Windows are inclusive.

`backend.app.competition_data.load_jsonl` validates these contracts. Organizer-specific imports implement `OrganizerAdapter.convert(source_path, destination_root)` and write only this internal representation, keeping organizer parsing outside retrieval and scoring code.


## Development ground truth (M27, three videos)

`python -m tools.import_m27_dev_gt` regenerates `data/competition/ground_truth/` from the hand-labelled set in `scripts/create_m27_three_video_gt.py`. That set covers L22_V001–L22_V003 and has 19 KIS, 11 Q&A and 6 TRAKE items, with frames labelled in sequential PyAV display order at 30 fps. The command also writes 10 negative "should abstain" questions to `qa_negative.jsonl` for reference only, and a `manifest.json` with counts, a SHA-256 and the limitations.

It is a development set, not a benchmark. Three videos cannot represent the corpus, and the active index must contain these videos. The coarser 12-video set in `scripts/build_m27_gt.py` is not imported because its windows are ASR-derived guesses and one TRAKE item is out of order. Replace or extend this directory with organizer ground truth through an `OrganizerAdapter` when it is available.

## Development ground truth (L21, keyframe-authored)

`python -m tools.build_l21_dev_gt --map-keyframes data/raw/aic25/map-keyframes` writes `data/competition/l21_dev/` from `tools/l21_dev_gt_spec.json` (36 KIS, 18 Q&A, 6 TRAKE over L21 videos). Each item names a keyframe range from the AIC `map-keyframes` numbering; windows become `[frame_idx(start), frame_idx(end + 1) - 1]`, and the last keyframe of a video extends 90 frames. A story that could not be told apart from other items is excluded and listed in the manifest.

The set was authored by a model from keyframe images and has not been checked by a person. Spot-check it before trusting small score differences. Frame IDs are zero-based source frames.

### Reachability against a sampled index

The packed Qwen database samples one frame every 10 seconds instead of using the official keyframes, so a window shorter than 10 seconds can hold no indexed frame. On this set, 27/36 KIS, 15/18 Q&A and 4/6 TRAKE items can be hit at all. Read scores against that ceiling, not against 1.0.

### Cross-video duplicates

News footage repeats across videos. Over the L21 set the audit found no duplicate anchors. In the M27 set, eight items (KIS 011, 012, 013, 016 and Q&A 001, 002, 004, 010) share studio or anchor shots with near-identical embeddings (cosine 0.96–0.98) in other L22 videos, so those queries are ambiguous.

### Q&A diagnostic

`answer_contained@1` and `@5` in the Q&A report give the share of queries whose result hits the answer interval and whose answer text contains a gold answer. They do not replace the official Q&A score, which needs an exact answer match; they show whether the evidence is retrieved when no short answer is produced.

### Running on macOS

faiss and torch each ship an OpenMP runtime and crash together. Import `torch` before `faiss`, and set `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1`.
