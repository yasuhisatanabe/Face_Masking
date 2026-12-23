from __future__ import annotations

import io
import subprocess
import threading
from pathlib import Path

import pytest

from facemask.effects import MaskStyle
from facemask.pipeline import process_video
from facemask.video import CancelledError, _StderrDrain, probe, read_frames

from .conftest import FixedDetector

RED = MaskStyle("solid", color=(0, 0, 255))


def test_silent_video_without_audio_stream_is_processed(tmp_path: Path):
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15",
            "-frames:v", "12", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent),
        ],
        check=True,
    )
    info = probe(silent)
    assert info.audio_codec is None
    out = tmp_path / "silent_masked.mp4"
    result = process_video(silent, out, RED, detector=FixedDetector())
    assert result.frames == 12
    assert probe(out).audio_codec is None


def test_odd_dimension_video_is_padded_and_encoded_cleanly(tmp_path: Path):
    odd = tmp_path / "odd.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=navy:size=321x241:rate=15",
            "-frames:v", "10", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv444p", str(odd),
        ],
        check=True,
    )
    info = probe(odd)
    assert (info.width, info.height) == (321, 241)
    out = tmp_path / "odd_masked.mp4"
    result = process_video(odd, out, RED, detector=FixedDetector())
    assert result.frames == 10
    out_info = probe(out)
    assert (out_info.width, out_info.height) == (322, 242)


def test_rotated_video_swaps_dimensions_correctly(tmp_path: Path):
    base = tmp_path / "base.mp4"
    rotated = tmp_path / "rotated.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x200:rate=15",
            "-frames:v", "10", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(base),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-display_rotation", "90", "-i", str(base),
            "-c", "copy", str(rotated),
        ],
        check=True,
    )
    info = probe(rotated)
    assert (info.width, info.height) == (200, 320)
    out = tmp_path / "rotated_masked.mp4"
    result = process_video(rotated, out, RED, detector=FixedDetector())
    assert result.frames == 10
    assert (probe(out).width, probe(out).height) == (200, 320)


def test_stderr_drain_consumes_large_output_without_blocking():
    payload = b"warning line from ffmpeg\n" * 10000  # ~250KB (>64KB OS pipe buffer)
    reader, writer = io.BytesIO(payload), None
    drain = _StderrDrain(reader)
    text = drain.text()
    assert "warning line from ffmpeg" in text
    assert len(text) <= 32 * 4096


def test_read_frames_stops_immediately_when_cancelled(sample_video: Path):
    info = probe(sample_video)
    cancel = threading.Event()
    frames_read = 0
    with pytest.raises(CancelledError):
        for _ in read_frames(sample_video, info, cancel=cancel):
            frames_read += 1
            if frames_read == 3:
                cancel.set()
    assert frames_read == 3
