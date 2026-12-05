"""Visual Q&A over the top search rows with a local vision-language model (opt-in).

With ``QA_VLM_ENABLED=true`` the frames of the best Q&A rows are decoded from
the raw video, screened and read by :mod:`backend.app.retrieval.grid_screen`,
and the rows that yield an answer take it. Ranking is unchanged and every other
row keeps its text-based answer. Needs local weights (``QA_VLM_MODEL_DIR``) and
a raw video source; practical only on a GPU.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from backend.app.retrieval.grid_screen import Ask, GridScreenResult, answer_over_frames

CONTEXT_WINDOW_S = 5.0
MAX_ASR_CHARS = 800
MAX_OCR_CHARS = 350
MAX_NEW_TOKENS = 64

# decode(video_id, timestamps) -> {timestamp: image}; unreachable timestamps are absent
Decode = Callable[[str, list[float]], Mapping[float, Image.Image]]


@dataclass(frozen=True)
class QaVlmConfig:
    enabled: bool = False
    model_dir: str = ""
    candidates: int = 16


def qa_vlm_config_from_env() -> QaVlmConfig:
    config = QaVlmConfig(
        enabled=os.getenv("QA_VLM_ENABLED", "false").lower() == "true",
        model_dir=os.getenv("QA_VLM_MODEL_DIR", "").strip(),
        candidates=int(os.getenv("QA_VLM_CANDIDATES") or 16),
    )
    if config.enabled and not config.model_dir:
        raise ValueError("QA_VLM_ENABLED=true requires QA_VLM_MODEL_DIR")
    if config.candidates < 1:
        raise ValueError("QA_VLM_CANDIDATES must be at least 1")
    return config


class LocalVisionChat:
    """``ask(image, prompt)`` over local weights, loaded on first use. Never downloads."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._loaded = None
        self._lock = threading.Lock()

    def _load(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        cuda = torch.cuda.is_available()
        processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            self.model_dir, local_files_only=True,
            dtype=torch.float16 if cuda else torch.float32,
        )
        return torch, processor, model.to("cuda" if cuda else "cpu").eval()

    def __call__(self, image: Image.Image, prompt: str) -> str:
        with self._lock:
            if self._loaded is None:
                self._loaded = self._load()
            torch, processor, model = self._loaded
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            generated = output[:, inputs["input_ids"].shape[1]:]
            return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


def frame_context(
    video_id: str,
    timestamp_s: float,
    ocr_records: Sequence[Mapping[str, Any]],
    asr_records: Sequence[Mapping[str, Any]],
) -> str:
    """Speech and on-screen text within ``CONTEXT_WINDOW_S`` of a frame."""
    low, high = timestamp_s - CONTEXT_WINDOW_S, timestamp_s + CONTEXT_WINDOW_S
    speech = " ".join(
        str(r["raw_text"]) for r in asr_records
        if r["video_id"] == video_id and r["start"] <= high and r["end"] >= low)
    screen = " ".join(
        str(r["raw_text"]) for r in ocr_records
        if r["video_id"] == video_id and low <= r["timestamp_seconds"] <= high)
    parts = (("Lời nói", speech[:MAX_ASR_CHARS]), ("Chữ trên hình", screen[:MAX_OCR_CHARS]))
    return "\n".join(f"{label}: {text}" for label, text in parts if text)


def _load_frames(rows: Sequence[Mapping[str, Any]], decode: Decode) -> dict[int, Image.Image]:
    """Row position -> frame image, opening each video once.

    Rows without a timestamp and unreadable videos are skipped.
    """
    wanted: dict[str, dict[int, float]] = {}
    for position, row in enumerate(rows):
        if row.get("timestamp_seconds") is not None:
            wanted.setdefault(str(row["video_id"]), {})[position] = float(row["timestamp_seconds"])
    images: dict[int, Image.Image] = {}
    for video_id, times in wanted.items():
        try:
            decoded = decode(video_id, sorted(set(times.values())))
        except (OSError, RuntimeError, ValueError):
            continue
        images.update((position, decoded[time]) for position, time in times.items() if time in decoded)
    return images


def answer_rows(
    rows: list[dict[str, Any]],
    question: str,
    ask: Ask,
    decode: Decode,
    context_of: Callable[[Mapping[str, Any]], str],
    config: QaVlmConfig,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Write model answers into the top rows in place and return call metrics.

    A model or decoding failure leaves the existing answers untouched.
    """
    head = rows[: config.candidates]
    name = model_name or Path(config.model_dir).name
    try:
        images = _load_frames(head, decode)
        if not images:
            return {"status": "no_frames", "frames": 0}
        positions = sorted(images)
        result: GridScreenResult = answer_over_frames(
            question, [images[p] for p in positions], ask,
            contexts=[context_of(head[p]) for p in positions])
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return {"status": "error", "error": type(exc).__name__, "frames": 0}
    for found in result.answers:
        row = head[positions[found.index]]
        row.update(answer=found.answer, answer_backend="vlm", answer_model=name, answer_status="ok")
    return {
        "status": "ok",
        "frames": len(positions),
        "screen_calls": result.screen_calls,
        "detail_calls": result.detail_calls,
        "answered": len(result.answers),
        "used_fallback": result.used_fallback,
    }
