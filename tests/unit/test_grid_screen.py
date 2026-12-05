import pytest
from PIL import Image

from backend.app.retrieval.grid_screen import (
    GridScreenConfig,
    answer_over_frames,
    build_grid,
    parse_tiles,
)


def _frames(count):
    return [Image.new("RGB", (1280, 720), (index, 0, 0)) for index in range(count)]


def test_grid_places_tiles_row_by_row():
    config = GridScreenConfig(tile_width=160, tile_height=90)
    sheet = build_grid([Image.new("RGB", (160, 90), color) for color in ["red"] * 4 + ["blue"]], config)
    assert sheet.size == (640, 180)
    assert sheet.getpixel((80, 60)) == (255, 0, 0)
    assert sheet.getpixel((80, 150)) == (0, 0, 255)
    assert sheet.getpixel((240, 150)) == (0, 0, 0)


def test_grid_rejects_no_images():
    with pytest.raises(ValueError):
        build_grid([], GridScreenConfig())


@pytest.mark.parametrize("reply,expected", [
    ('{"tiles": [2, 5]}', [1, 4]),
    ('Đáp: {"tiles": [3, 3, 99, 0, "4"]}', [2]),
    ('{"tiles": []}', []),
    ("khung 3", None),
    ('{"other": 1}', None),
    ('{"tiles": 3}', None),
])
def test_parse_tiles(reply, expected):
    assert parse_tiles(reply, 16) == expected


def test_only_flagged_frames_are_examined_in_rank_order():
    seen = []

    def ask(image, prompt):
        if "ghép" in prompt:
            return '{"tiles": [4]}' if len(seen) == 0 and not seen.append("sheet") else '{"tiles": [2]}'
        seen.append(image.getpixel((0, 0))[0])
        return " 6 xe máy. "

    result = answer_over_frames("Bao nhiêu xe?", _frames(20), ask)
    assert (result.screen_calls, result.detail_calls, result.used_fallback) == (2, 2, False)
    assert result.flagged == (3, 17) and seen[1:] == [3, 17]
    assert [(a.index, a.answer) for a in result.answers] == [(3, "6 xe máy"), (17, "6 xe máy")]


def test_unreadable_screen_falls_back_to_top_frames_and_drops_refusals():
    def ask(image, prompt):
        if "ghép" in prompt:
            return "không rõ"
        return "KHÔNG" if image.getpixel((0, 0))[0] != 1 else "Berlin"

    result = answer_over_frames("Ở đâu?", _frames(8), ask)
    assert result.used_fallback and result.detail_calls == 3
    assert [(a.index, a.answer) for a in result.answers] == [(1, "Berlin")]


def test_detail_stage_is_capped_and_receives_frame_text():
    prompts = []

    def ask(image, prompt):
        if "ghép" in prompt:
            return '{"tiles": [1, 2, 3, 4, 5, 6]}'
        prompts.append(prompt)
        return "x" * 200

    result = answer_over_frames("?", _frames(12), ask, contexts=[f"chữ {i}" for i in range(12)])
    assert result.detail_calls == 4 and "chữ 3" in prompts[-1]
    assert len(result.answers[0].answer) == 100


def test_contexts_must_match_images():
    with pytest.raises(ValueError, match="contexts"):
        answer_over_frames("?", _frames(2), lambda image, prompt: "", contexts=["a"])


def test_selecting_every_tile_is_treated_as_no_information():
    def ask(image, prompt):
        if "ghép" in prompt:
            assert "tối đa 4" in prompt
            return '{"tiles": [1, 2, 3, 4, 5, 6, 7, 8]}'
        return "ok"

    result = answer_over_frames("?", _frames(8), ask)
    assert result.flagged == () and result.used_fallback and result.detail_calls == 3
