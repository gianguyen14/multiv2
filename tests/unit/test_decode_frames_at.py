import shutil
import subprocess

import numpy as np
import pytest

from backend.app.video.video_decoder import (
    VideoDecodeError,
    decode_frames_at,
    iter_frames,
)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("seek") / "clip.mp4"
    # B-frames and a 2 s keyframe interval, so seeking has to decode forward.
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=25:duration=8",
                    "-c:v", "mpeg4", "-g", "50", "-bf", "2", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_seeked_frames_match_sequential_decoding(video):
    expected = {f.timestamp_seconds: np.asarray(f.image) for f in iter_frames(video)}
    wanted = sorted(expected)
    chosen = [wanted[0], wanted[37], wanted[50], wanted[51], wanted[100], wanted[151], wanted[-1]]
    found = decode_frames_at(video, list(reversed(chosen)))
    assert sorted(found) == chosen
    for timestamp in chosen:
        assert np.array_equal(np.asarray(found[timestamp]), expected[timestamp])


def test_timestamps_past_the_end_are_absent(video):
    assert list(decode_frames_at(video, [1.0, 99.0])) == [1.0]
    assert decode_frames_at(video, []) == {}


def test_invalid_input_is_rejected(video, tmp_path):
    with pytest.raises(ValueError, match="non-negative"):
        decode_frames_at(video, [-1.0])
    with pytest.raises(VideoDecodeError):
        decode_frames_at(tmp_path / "missing.mp4", [0.0])
