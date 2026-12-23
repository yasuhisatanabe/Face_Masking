"""顔に重ねるオリジナルキャラクターの描画。画像ファイルを持たずコードで描く。"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import cv2
import numpy as np

SIZE = 512
_AA = cv2.LINE_AA

Color = tuple[int, int, int, int]  # BGRA

_DARK: Color = (40, 35, 35, 255)
_WHITE: Color = (250, 250, 250, 255)
_PINK: Color = (170, 150, 255, 255)


def _canvas() -> np.ndarray:
    return np.zeros((SIZE, SIZE, 4), np.uint8)


def _circle(img: np.ndarray, center: tuple[int, int], radius: int, color: Color) -> None:
    cv2.circle(img, center, radius, color, -1, _AA)


def _oval(
    img: np.ndarray, center: tuple[int, int], axes: tuple[int, int], color: Color, angle: float = 0
) -> None:
    cv2.ellipse(img, center, axes, angle, 0, 360, color, -1, _AA)


def _arc(img: np.ndarray, center: tuple[int, int], axes: tuple[int, int], start: int, end: int) -> None:
    cv2.ellipse(img, center, axes, 0, start, end, _DARK, 14, _AA)


def _polygon(img: np.ndarray, points: list[tuple[int, int]], color: Color) -> None:
    cv2.fillPoly(img, [np.array(points, np.int32)], color, _AA)


def _smile() -> np.ndarray:
    img = _canvas()
    _circle(img, (256, 256), 250, _DARK)
    _circle(img, (256, 256), 236, (70, 205, 255, 255))
    _oval(img, (176, 210), (26, 40), _DARK)
    _oval(img, (336, 210), (26, 40), _DARK)
    _arc(img, (256, 280), (120, 100), 20, 160)
    return img


def _cat() -> np.ndarray:
    img = _canvas()
    fur: Color = (80, 165, 245, 255)
    for ear, inner in (
        ([(40, 230), (60, 20), (220, 110)], [(80, 190), (88, 70), (180, 120)]),
        ([(472, 230), (452, 20), (292, 110)], [(432, 190), (424, 70), (332, 120)]),
    ):
        _polygon(img, ear, fur)
        _polygon(img, inner, _PINK)
    _oval(img, (256, 290), (240, 210), fur)
    _oval(img, (256, 370), (110, 80), _WHITE)
    _oval(img, (166, 260), (28, 42), _DARK)
    _oval(img, (346, 260), (28, 42), _DARK)
    _polygon(img, [(232, 322), (280, 322), (256, 350)], _PINK)
    _arc(img, (226, 352), (30, 30), 10, 170)
    _arc(img, (286, 352), (30, 30), 10, 170)
    for side in (-1, 1):
        for dy in (-22, 22):
            start = (256 + side * 120, 360)
            end = (256 + side * 235, 360 + dy)
            cv2.line(img, start, end, _DARK, 6, _AA)
    return img


def _panda() -> np.ndarray:
    img = _canvas()
    _circle(img, (96, 100), 82, _DARK)
    _circle(img, (416, 100), 82, _DARK)
    _oval(img, (256, 280), (240, 220), _DARK)
    _oval(img, (256, 280), (228, 208), _WHITE)
    _oval(img, (166, 260), (60, 78), _DARK, angle=25)
    _oval(img, (346, 260), (60, 78), _DARK, angle=-25)
    _circle(img, (172, 252), 22, _WHITE)
    _circle(img, (340, 252), 22, _WHITE)
    _circle(img, (176, 254), 10, _DARK)
    _circle(img, (336, 254), 10, _DARK)
    _oval(img, (256, 348), (34, 22), _DARK)
    _arc(img, (256, 372), (46, 36), 20, 160)
    return img


def _robot() -> np.ndarray:
    img = _canvas()
    body: Color = (190, 170, 140, 255)
    cv2.line(img, (256, 90), (256, 30), _DARK, 14, _AA)
    _circle(img, (256, 30), 26, (60, 70, 235, 255))
    for (x0, y0, x1, y1), color in (((16, 80, 496, 500), _DARK), ((30, 94, 482, 486), body)):
        radius = 56
        cv2.rectangle(img, (x0 + radius, y0), (x1 - radius, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + radius), (x1, y1 - radius), color, -1)
        for corner in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                       (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
            _circle(img, corner, radius, color)
    for x in (166, 346):
        _circle(img, (x, 230), 62, _DARK)
        _circle(img, (x, 230), 48, (235, 215, 70, 255))
        _circle(img, (x, 230), 18, _WHITE)
    cv2.rectangle(img, (146, 356), (366, 426), _DARK, -1)
    for x in range(160, 360, 40):
        cv2.rectangle(img, (x, 368), (x + 26, 414), _WHITE, -1)
    return img


_DRAWERS: dict[str, tuple[str, Callable[[], np.ndarray]]] = {
    "smile": ("にこちゃん", _smile),
    "cat": ("ネコ", _cat),
    "panda": ("パンダ", _panda),
    "robot": ("ロボット", _robot),
}

CHARACTER_LABELS: dict[str, str] = {key: label for key, (label, _) in _DRAWERS.items()}


@cache
def character_sprite(name: str) -> np.ndarray:
    """BGRA のキャラクター画像を返す。返り値は共有されるので書き換えないこと。"""
    if name not in _DRAWERS:
        raise KeyError(f"未知のキャラクターです: {name}")
    sprite = _DRAWERS[name][1]()
    sprite.setflags(write=False)
    return sprite


def sprite_from_image(data: bytes) -> np.ndarray:
    """ユーザーがアップロードした画像を BGRA のスプライトに変換する。"""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("画像として読み込めませんでした。PNG か JPEG を指定してください。")
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image, alpha=255.0 / np.iinfo(image.dtype).max)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    height, width = image.shape[:2]
    side = max(height, width)
    # 縦横比を保ったまま正方形の透明キャンバス中央に置く
    square = np.zeros((side, side, 4), np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top : top + height, left : left + width] = image
    if side > SIZE:
        square = cv2.resize(square, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return square
