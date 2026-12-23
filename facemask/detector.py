"""YuNet による顔検出。"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .models import ensure_yunet
from .tracking import Detection

# 追従側でヒステリシスをかけるため、検出器は低スコアの候補も返す
SCORE_FLOOR = 0.3
_NMS_THRESHOLD = 0.3
_TOP_K = 5000


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class FaceDetector:
    """フレームから顔候補を検出する。

    max_side より大きいフレームは縮小して検出し、座標を元の解像度に戻す。
    """

    def __init__(self, model_path: Path | None = None, max_side: int = 1920) -> None:
        self._model_path = str(model_path or ensure_yunet())
        self._max_side = max_side
        self._net: cv2.FaceDetectorYN | None = None
        self._input_size: tuple[int, int] | None = None

    def _prepare(self, width: int, height: int) -> float:
        ratio = min(1.0, self._max_side / max(width, height))
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        if self._net is None:
            self._net = cv2.FaceDetectorYN.create(
                self._model_path, "", size, SCORE_FLOOR, _NMS_THRESHOLD, _TOP_K
            )
        elif size != self._input_size:
            self._net.setInputSize(size)
        self._input_size = size
        return ratio

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        ratio = self._prepare(width, height)
        assert self._net is not None and self._input_size is not None
        image = frame if ratio == 1.0 else cv2.resize(
            frame, self._input_size, interpolation=cv2.INTER_AREA
        )
        _, faces = self._net.detect(image)
        if faces is None:
            return []
        return [
            Detection(
                x=float(f[0]) / ratio,
                y=float(f[1]) / ratio,
                w=float(f[2]) / ratio,
                h=float(f[3]) / ratio,
                score=float(f[14]),
            )
            for f in faces
            if f[2] > 0 and f[3] > 0
        ]
