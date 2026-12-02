"""Score fusion and result-list shaping for the Qwen runtime.

Every option defaults to the verified runtime behaviour (linear
``0.70 * visual + 0.18 * ocr + 0.12 * asr`` over min-max visual scores, no
neighbour boost, no diversification). Alternatives are enabled by
configuration and must be judged with ``evaluate --competition --compare``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

DEFAULT_WEIGHTS = (0.70, 0.18, 0.12)


@dataclass(frozen=True)
class RankingConfig:
    fusion: str = "linear"  # "linear" | "rrf"
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS  # visual, ocr, asr
    rrf_k: float = 60.0
    visual_range_floor: float = 0.0  # 0 keeps plain min-max
    neighbor_boost: float = 0.0
    neighbor_window: int = 2
    diversify_gap_s: float = 0.0  # 0 disables temporal NMS
    early_cutoff: int = 20
    early_per_video: int = 0  # 0 = no quota
    late_per_video: int = 0  # 0 = no quota

    def __post_init__(self):
        if self.fusion not in ("linear", "rrf"):
            raise ValueError(f"SEARCH_FUSION must be linear or rrf, not {self.fusion!r}")
        if len(self.weights) != 3:
            raise ValueError("fusion weights need three values: visual, ocr, asr")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value in (None, "") else value


def ranking_config_from_env() -> RankingConfig:
    weights = tuple(float(part) for part in _env("SEARCH_FUSION_WEIGHTS", "0.70,0.18,0.12").split(","))
    return RankingConfig(
        fusion=_env("SEARCH_FUSION", "linear").strip().lower(),
        weights=weights,  # type: ignore[arg-type]
        rrf_k=float(_env("SEARCH_RRF_K", "60")),
        visual_range_floor=float(_env("SEARCH_VISUAL_RANGE_FLOOR", "0")),
        neighbor_boost=float(_env("SEARCH_NEIGHBOR_BOOST", "0")),
        neighbor_window=int(_env("SEARCH_NEIGHBOR_WINDOW", "2")),
        diversify_gap_s=float(_env("SEARCH_DIVERSIFY_GAP_S", "0")),
        early_cutoff=int(_env("SEARCH_DIVERSIFY_EARLY_CUTOFF", "20")),
        early_per_video=int(_env("SEARCH_PER_VIDEO_EARLY", "0")),
        late_per_video=int(_env("SEARCH_PER_VIDEO_LATE", "0")),
    )


def normalize_visual(values: list[float], floor: float = 0.0) -> list[float]:
    """Min-max over the recalled set; ``floor`` bounds the range from below.

    With a floor, a flat score list (no candidate clearly better than the
    rest) no longer stretches its best item to 1.0.
    """
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi == lo and floor <= 0.0:
        return [1.0 if hi > 0 else 0.0 for _ in values]
    span = max(hi - lo, floor)
    return [(value - lo) / span for value in values]


def fuse_scores(
    visual: list[tuple[str, float]],
    ocr: list[tuple[str, float]],
    asr: list[tuple[str, float]],
    config: RankingConfig,
) -> dict[str, float]:
    """Fused score per uid. Inputs are (uid, score) lists, best first."""
    uids = {uid for uid, _ in visual} | {uid for uid, _ in ocr} | {uid for uid, _ in asr}
    w_visual, w_ocr, w_asr = config.weights
    if config.fusion == "rrf":
        fused = dict.fromkeys(uids, 0.0)
        for weight, channel in ((w_visual, visual), (w_ocr, ocr), (w_asr, asr)):
            ordered = sorted(channel, key=lambda item: (-item[1], item[0]))
            for rank, (uid, _) in enumerate(ordered, 1):
                fused[uid] += weight / (config.rrf_k + rank)
        return fused
    vnorm = dict(zip((uid for uid, _ in visual),
                     normalize_visual([score for _, score in visual], config.visual_range_floor)))
    ocr_map, asr_map = dict(ocr), dict(asr)
    return {
        uid: w_visual * vnorm.get(uid, 0.0) + w_ocr * ocr_map.get(uid, 0.0) + w_asr * asr_map.get(uid, 0.0)
        for uid in uids
    }


def boost_neighbors(
    scores: dict[str, float],
    timeline: dict[str, list[tuple[float, str]]],
    video_of: dict[str, str],
    config: RankingConfig,
) -> dict[str, float]:
    """Add ``boost * s / d`` from candidates ``d`` indexed frames away (same video)."""
    if config.neighbor_boost <= 0.0 or config.neighbor_window <= 0:
        return dict(scores)
    position = {}
    for video_id in {video_of[uid] for uid in scores}:
        for index, (_, uid) in enumerate(timeline.get(video_id, ())):
            position[uid] = (video_id, index)
    boosted = dict(scores)
    for uid, score in scores.items():
        if uid not in position or score <= 0.0:
            continue
        video_id, index = position[uid]
        frames = timeline[video_id]
        for distance in range(1, config.neighbor_window + 1):
            for neighbor_index in (index - distance, index + distance):
                if 0 <= neighbor_index < len(frames):
                    neighbor = frames[neighbor_index][1]
                    if neighbor in boosted:
                        boosted[neighbor] += config.neighbor_boost * score / distance
    return boosted


def diversify_rows(rows: list[dict[str, Any]], config: RankingConfig, limit: int) -> list[dict[str, Any]]:
    """Temporal NMS and per-video quotas over rows sorted best first."""
    if config.diversify_gap_s <= 0.0 and config.early_per_video <= 0 and config.late_per_video <= 0:
        return rows[:limit]
    kept: list[dict[str, Any]] = []
    per_video: dict[str, list[float]] = {}
    for row in rows:
        video_id = row["video_id"]
        times = per_video.setdefault(video_id, [])
        timestamp = row.get("timestamp_seconds")
        if config.diversify_gap_s > 0.0 and timestamp is not None and any(
            abs(float(timestamp) - other) < config.diversify_gap_s for other in times
        ):
            continue
        early = len(kept) < config.early_cutoff
        quota = config.early_per_video if early else config.late_per_video
        if quota > 0 and len(times) >= quota:
            continue
        kept.append(row)
        if timestamp is not None:
            times.append(float(timestamp))
        else:
            times.append(float("nan"))
        if len(kept) >= limit:
            break
    return kept
