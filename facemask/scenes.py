"""場面転換（カット）の検出。

カットの前後で顔を同じ軌跡につなぐと、無関係な位置を補間したマスクが
画面を横切ってしまう。カットで軌跡を切るために使う。
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

_THUMBNAIL = (64, 36)
_PIXEL_DELTA = 30
# 画面収録のように動画が画面の一部にしか映っていなくても拾える割合
_MIN_CHANGE = 0.1
# カットは 1 フレームだけ突出する。パンや速い動きは前後も大きいので区別できる
_SPIKE_RATIO = 2.5


def signature(frame: np.ndarray) -> np.ndarray:
    """フレーム同士を安く比較するための縮小グレースケール画像。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, _THUMBNAIL, interpolation=cv2.INTER_AREA).astype(np.int16)


def change(previous: np.ndarray, current: np.ndarray) -> float:
    """2 つの signature の間で大きく変わった画素の割合。"""
    return float((np.abs(current - previous) > _PIXEL_DELTA).mean())


def find_cuts(changes: Sequence[float]) -> list[int]:
    """新しい場面が始まるフレーム番号を返す。changes[i] は i-1 から i への変化量。"""
    cuts = []
    for index in range(1, len(changes)):
        before = changes[index - 1]
        after = changes[index + 1] if index + 1 < len(changes) else 0.0
        if changes[index] >= max(_MIN_CHANGE, _SPIKE_RATIO * max(before, after)):
            cuts.append(index)
    return cuts
