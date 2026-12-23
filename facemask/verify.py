"""確信度の低い軌跡が本当に顔かを、拡大して検出し直すことで確かめる。

検出器は手・シャツの柄・ロゴなどを 0.6〜0.8 程度のスコアで顔と誤認することがある。
その場所を切り出して拡大し、もう一度検出にかけると、本物の顔は小さくても
高いスコアで再検出されるのに対し、誤検出はスコアが大きく落ちる。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .models import ensure_yunet
from .tracking import Detection, Track

# これ以上のスコアを含む軌跡は確認なしで顔とみなす
TRUSTED_SCORE = 0.85
# 1 つの軌跡につき、スコアの高い順に何フレームまで確かめるか
SAMPLES_PER_TRACK = 3

_INPUT_SIDE = 256
# 顔の大きさの何倍の範囲を切り出すか。背景の入り方で結果が変わるので 2 通り試す
_CONTEXTS = (2.5, 4.0)
_ZOOM_SCORE_FLOOR = 0.3
# 再検出された顔の大きさが、元の検出枠とこの倍率以上違えば別物とみなす。
# 大きな誤検出枠の中にたまたま小さな顔が映っていても、その枠を顔とは認めない
# （サンプル動画の本物の顔は 0.62〜1.36 倍に収まっていた）
_MAX_SIZE_MISMATCH = 1.7
# 確実な顔の下にある怪しい候補を、その人の体の一部とみなす範囲（顔の幅・高さの倍数）。
# 胸の前に出した手、シャツの柄などが顔と誤認されやすく、拡大再検出も通ることがある。
# ただし観客席（ひな壇）で斜め下や2段下に座る別人の顔を巻き込まないよう肩〜腰程度に絞る
_BODY_HALF_WIDTH = 1.5
_BODY_TOP = 0.8
_BODY_BOTTOM = 4.0
# 体の一部とみなすのは、顔と比べてこの割合以上の大きさの候補だけ。
# それより小さい候補は、奥にいる別の人の顔かもしれないので残す
_BODY_PART_MIN_SIZE = 0.4


class Verifier(Protocol):
    def score(self, frame: np.ndarray, detection: Detection) -> float: ...


class ZoomVerifier:
    def __init__(self, model_path: Path | None = None) -> None:
        self._net = cv2.FaceDetectorYN.create(
            str(model_path or ensure_yunet()), "", (_INPUT_SIDE, _INPUT_SIDE),
            _ZOOM_SCORE_FLOOR, 0.3, 100,
        )

    def score(self, frame: np.ndarray, detection: Detection) -> float:
        """detection の位置を拡大して検出し直したときの最高スコア。"""
        return max(self._score_at(frame, detection, context) for context in _CONTEXTS)

    def _score_at(self, frame: np.ndarray, detection: Detection, context: float) -> float:
        crop = square_crop(frame, detection, context)
        zoomed = cv2.resize(crop, (_INPUT_SIDE, _INPUT_SIDE), interpolation=cv2.INTER_CUBIC)
        _, faces = self._net.detect(zoomed)
        if faces is None:
            return 0.0
        # 切り出しの中央に、元の検出枠と同じくらいの大きさで見つかった顔だけを同じものとみなす
        middle = _INPUT_SIDE / 2
        expected = _INPUT_SIDE / context
        scores = [
            float(face[14])
            for face in faces
            if abs(face[0] + face[2] / 2 - middle) < expected / 2
            and abs(face[1] + face[3] / 2 - middle) < expected / 2
            and expected / _MAX_SIZE_MISMATCH < max(face[2], face[3]) < expected * _MAX_SIZE_MISMATCH
        ]
        return max(scores, default=0.0)


def is_on_body(detection: Detection, face: Detection) -> bool:
    """detection が、face の持ち主の胴体のあたりにあるか。"""
    dx = detection.center[0] - face.center[0]
    dy = detection.center[1] - face.center[1]
    return (
        abs(dx) <= _BODY_HALF_WIDTH * face.w
        and _BODY_TOP * face.h <= dy <= _BODY_BOTTOM * face.h
        and detection.size >= _BODY_PART_MIN_SIZE * face.size
    )


def drop_body_parts(tracks: Sequence[Track]) -> list[Track]:
    """確実な顔の胴体のあたりに出た、怪しい軌跡を除く。"""
    faces: dict[int, list[Detection]] = {}
    for track in tracks:
        if not needs_verification(track):
            for index, detection in track.items():
                faces.setdefault(index, []).append(detection)

    def is_body_part(track: Track) -> bool:
        on_body = sum(
            any(is_on_body(detection, face) for face in faces.get(index, []))
            for index, detection in track.items()
        )
        return 2 * on_body >= len(track)

    return [track for track in tracks if not (needs_verification(track) and is_body_part(track))]


def square_crop(frame: np.ndarray, detection: Detection, context: float) -> np.ndarray:
    height, width = frame.shape[:2]
    cx, cy = detection.center
    half = max(2, round(detection.size * context / 2))
    x0, y0 = round(cx) - half, round(cy) - half
    x1, y1 = x0 + 2 * half, y0 + 2 * half
    inside = frame[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)]
    if inside.size == 0:
        return np.zeros((2 * half, 2 * half, 3), np.uint8)
    # 画面の端にかかるぶんは端の画素を延ばして埋める
    return cv2.copyMakeBorder(
        inside,
        max(0, -y0), max(0, y1 - height), max(0, -x0), max(0, x1 - width),
        cv2.BORDER_REPLICATE,
    )


_square_crop = square_crop


def needs_verification(track: Track) -> bool:
    return max(detection.score for detection in track.values()) < TRUSTED_SCORE


def confirm_tracks(
    tracks: Sequence[Track],
    read_frame: Callable[[int], np.ndarray],
    verifier: Verifier,
    min_score: Callable[[Track], float],
    on_progress: Callable[[float], None] | None = None,
) -> list[Track]:
    """誤検出と判定した軌跡を除いて返す。

    read_frame はフレーム番号から画像を返す関数。拡大再検出のスコアが
    min_score(軌跡) 以上になった軌跡だけを顔と認める。
    """
    doubtful = [track for track in tracks if needs_verification(track)]
    confirmed = [track for track in tracks if not needs_verification(track)]
    for done, track in enumerate(doubtful, start=1):
        best = sorted(track, key=lambda index: track[index].score, reverse=True)
        needed = min_score(track)
        if any(
            verifier.score(read_frame(index), track[index]) >= needed
            for index in best[:SAMPLES_PER_TRACK]
        ):
            confirmed.append(track)
        if on_progress:
            on_progress(done / len(doubtful))
    return confirmed
