from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from facemask.tracking import Detection

VIDEO_SIZE = (320, 240)
VIDEO_FRAMES = 30
FACE = Detection(x=100, y=60, w=40, h=50, score=0.9)


class FixedDetector:
    """毎フレーム同じ場所に顔を報告する検出器。動画入出力のテスト用。"""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [FACE]


class NoFaceDetector:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """音声付きの短いテスト動画を ffmpeg で生成する。"""
    path = tmp_path_factory.mktemp("video") / "sample.mp4"
    width, height = VIDEO_SIZE
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440",
            "-frames:v", str(VIDEO_FRAMES), "-shortest",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
        ],
        check=True,
    )
    return path
