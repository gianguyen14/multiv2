"""Two-stage visual question answering over candidate frames.

Stage 1 packs ``tiles_per_grid`` candidate frames into one numbered contact
sheet and asks a vision-language model which tiles may hold the answer. Stage 2
sends only those tiles back at full resolution. A sheet costs about as many
vision tokens as one image, so most candidates are rejected cheaply.

Small details can vanish in a tile. When no sheet flags anything, or a reply
cannot be parsed, the highest-ranked frames are examined individually instead.

The model is injected as ``ask(image, prompt) -> str``; nothing here loads one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

Ask = Callable[[Image.Image, str], str]

NO_ANSWER = "KHÔNG"
MAX_ANSWER_CHARS = 100

SCREEN_PROMPT = (
    "Ảnh này ghép {count} khung hình, đánh số từ 1 đến {count}.\n"
    "Câu hỏi: {question}\n"
    "Khung nào có thể chứa thông tin để trả lời? Chọn tối đa {limit} khung phù hợp nhất. Chỉ trả về JSON dạng "
    '{{"tiles": [số, ...]}}, danh sách rỗng nếu không khung nào.'
)
DETAIL_PROMPT = (
    "Câu hỏi: {question}\n{context}"
    "Trả lời ngắn gọn bằng tiếng Việt, chỉ nêu đáp án; số viết bằng chữ số. "
    "Nếu ảnh và chữ kèm theo không đủ căn cứ thì trả lời đúng một từ: " + NO_ANSWER + "."
)


@dataclass(frozen=True)
class GridScreenConfig:
    tiles_per_grid: int = 16
    columns: int = 4
    tile_width: int = 480
    tile_height: int = 270
    max_per_sheet: int = 4  # tiles the screening prompt asks for at most
    max_detail: int = 4  # full-resolution calls after screening
    fallback_top: int = 3  # frames examined when screening finds nothing
    max_context_chars: int = 1200


@dataclass(frozen=True)
class FrameAnswer:
    index: int  # position in the candidate list
    answer: str


@dataclass(frozen=True)
class GridScreenResult:
    answers: tuple[FrameAnswer, ...]
    flagged: tuple[int, ...]
    screen_calls: int
    detail_calls: int
    used_fallback: bool


def build_grid(images: Sequence[Image.Image], config: GridScreenConfig) -> Image.Image:
    """Contact sheet with 1-based tile numbers, filled row by row."""
    if not images:
        raise ValueError("a grid needs at least one image")
    columns = min(config.columns, len(images))
    rows = -(-len(images) // columns)
    width, height = config.tile_width, config.tile_height
    sheet = Image.new("RGB", (columns * width, rows * height), "black")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=max(14, height // 9))
    for position, image in enumerate(images):
        tile = image.convert("RGB")
        tile.thumbnail((width, height))
        x, y = (position % columns) * width, (position // columns) * height
        sheet.paste(tile, (x + (width - tile.width) // 2, y + (height - tile.height) // 2))
        label = str(position + 1)
        left, top, right, bottom = draw.textbbox((x + 6, y + 4), label, font=font)
        draw.rectangle((left - 4, top - 4, right + 4, bottom + 4), fill="black")
        draw.text((x + 6, y + 4), label, fill="yellow", font=font)
    return sheet


def parse_tiles(reply: str, count: int) -> list[int] | None:
    """Zero-based tile positions from a screening reply; ``None`` if unreadable."""
    match = re.search(r"\{[^{}]*\}", reply or "")
    if match is None:
        return None
    try:
        tiles = json.loads(match.group(0))["tiles"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(tiles, list):
        return None
    return list(dict.fromkeys(t - 1 for t in tiles if type(t) is int and 1 <= t <= count))


def _clean_answer(reply: str) -> str:
    answer = " ".join((reply or "").split()).strip(" .\"'")
    return "" if answer.upper() == NO_ANSWER else answer[:MAX_ANSWER_CHARS]


def answer_over_frames(
    question: str,
    images: Sequence[Image.Image],
    ask: Ask,
    config: GridScreenConfig | None = None,
    contexts: Sequence[str] | None = None,
) -> GridScreenResult:
    """Screen ranked ``images`` in sheets, then answer from the flagged frames.

    ``contexts`` optionally gives OCR/ASR text per frame for the detail stage.
    Answers keep the candidate ranking order.
    """
    config = config or GridScreenConfig()
    if contexts is not None and len(contexts) != len(images):
        raise ValueError("contexts must match images")
    flagged: list[int] = []
    screen_calls = 0
    for start in range(0, len(images), config.tiles_per_grid):
        group = images[start:start + config.tiles_per_grid]
        prompt = SCREEN_PROMPT.format(count=len(group), question=question, limit=config.max_per_sheet)
        tiles = parse_tiles(ask(build_grid(group, config), prompt), len(group)) or []
        screen_calls += 1
        if len(group) > config.max_per_sheet and len(tiles) == len(group):
            tiles = []  # selecting every tile says nothing about any of them
        flagged.extend(start + position for position in tiles)
    flagged.sort()
    used_fallback = not flagged
    chosen = list(range(min(config.fallback_top, len(images)))) if used_fallback else flagged[: config.max_detail]
    answers = []
    for index in chosen:
        context = contexts[index].strip() if contexts is not None else ""
        prompt = DETAIL_PROMPT.format(
            question=question, context=f"Chữ và lời nói quanh khung: {context[:config.max_context_chars]}\n" if context else "")
        answer = _clean_answer(ask(images[index], prompt))
        if answer:
            answers.append(FrameAnswer(index, answer))
    return GridScreenResult(tuple(answers), tuple(flagged), screen_calls, len(chosen), used_fallback)
