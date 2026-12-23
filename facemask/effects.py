"""マスク領域だけを加工する。領域の外の画素には一切触れない。"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from .tracking import Box

KINDS = ("mosaic", "blur", "solid", "character")
UNDERLAYS = ("mosaic", "blur", "none")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def parse_hex_color(raw: str) -> tuple[int, int, int]:
    """#RRGGBB 形式の色文字列を OpenCV 用の BGR タプルに変換する。"""
    if not _HEX_COLOR_RE.match(raw):
        raise ValueError("#RRGGBB 形式で色を指定してください（例: #000000）")
    red, green, blue = (int(raw[i : i + 2], 16) for i in (1, 3, 5))
    return (blue, green, red)

# 強さ 1〜5 に対する、顔の長辺あたりのモザイク分割数。少ないほど粗い
_CELLS_BY_STRENGTH = {1: 12, 2: 9, 3: 7, 4: 5, 5: 4}
_MIN_CELL_PX = 2
# キャラクターの頭本体がモザイク楕円を完全に覆うための余白倍率
_SPRITE_MARGIN = 1.06


def _opaque_body_bounds(sprite: np.ndarray) -> tuple[float, float, float, float]:
    """スプライト中央付近で不透明に埋まっている本体領域 (cx, cy, w, h) を返す。

    耳やアンテナの間には透明な余白があるため、画像全体ではなく頭本体の領域を
    モザイク領域に合わせないと、上部にモザイクがはみ出して見えてしまう。
    """
    alpha = sprite[:, :, 3]
    height, width = alpha.shape
    mid_x = width // 2
    band_x = max(1, width // 8)
    full_rows = np.where(np.all(alpha[:, mid_x - band_x : mid_x + band_x] >= 250, axis=1))[0]
    if len(full_rows) < 2:
        return width / 2, height / 2, float(width), float(height)
    y0, y1 = float(full_rows[0]), float(full_rows[-1])
    mid_y = int(round((y0 + y1) / 2))
    band_y = max(1, height // 8)
    full_cols = np.where(np.all(alpha[mid_y - band_y : mid_y + band_y, :] >= 250, axis=0))[0]
    if len(full_cols) < 2:
        return width / 2, (y0 + y1) / 2, float(width), y1 - y0
    x0, x1 = float(full_cols[0]), float(full_cols[-1])
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def _alpha_bounds(sprite: np.ndarray) -> tuple[float, float, float, float]:
    """スプライト内の不透明画素（alpha > 0）の外接矩形 (cx, cy, w, h) を返す。"""
    ys, xs = np.where(sprite[:, :, 3] > 0)
    height, width = sprite.shape[:2]
    if len(xs) == 0:
        return width / 2, height / 2, float(width), float(height)
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    return (x0 + x1) / 2, (y0 + y1) / 2, max(1.0, x1 - x0), max(1.0, y1 - y0)


@dataclass(frozen=True)
class MaskStyle:
    kind: str = "mosaic"
    strength: int = 3
    color: tuple[int, int, int] = (0, 0, 0)  # BGR
    sprite: np.ndarray | None = None  # BGRA
    underlay: str = "mosaic"  # mosaic / blur / none (character の下地)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"未知のマスク種類です: {self.kind}")
        if self.strength not in _CELLS_BY_STRENGTH:
            raise ValueError("strength は 1〜5 で指定してください")
        if self.underlay not in UNDERLAYS:
            raise ValueError(f"未知の下地種類です: {self.underlay}")
        if self.kind == "character" and self.sprite is None:
            raise ValueError("キャラクターマスクには sprite が必要です")
        if self.kind == "character" and self.sprite is not None:
            bounds = (
                _alpha_bounds(self.sprite)
                if self.underlay == "none"
                else _opaque_body_bounds(self.sprite)
            )
            object.__setattr__(self, "_sprite_body", bounds)


def apply_masks(frame: np.ndarray, boxes: Iterable[Box], style: MaskStyle) -> None:
    """frame を直接書き換えて、各領域をマスクする。"""
    for box in boxes:
        _apply_one(frame, box, style)


def _apply_one(frame: np.ndarray, box: Box, style: MaskStyle) -> None:
    height, width = frame.shape[:2]
    x0 = max(0, math.floor(box.cx - box.w / 2))
    y0 = max(0, math.floor(box.cy - box.h / 2))
    x1 = min(width, math.ceil(box.cx + box.w / 2))
    y1 = min(height, math.ceil(box.cy + box.h / 2))
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]

    draw_base = not (style.kind == "character" and style.underlay == "none")
    if draw_base:
        if style.kind == "solid":
            covered = np.full_like(roi, style.color)
        else:
            smooth = style.kind == "blur" or (
                style.kind == "character" and style.underlay == "blur"
            )
            covered = _pixelate(roi, box, style.strength, smooth=smooth)

        ellipse = np.zeros(roi.shape[:2], np.uint8)
        # サブピクセル精度とアンチエイリアスで、ゆっくり動くマスクの輪郭のガタつきを抑える
        shift = 4
        factor = 1 << shift
        center = (round((box.cx - x0) * factor), round((box.cy - y0) * factor))
        axes = (max(1, math.ceil(box.w / 2 * factor)), max(1, math.ceil(box.h / 2 * factor)))
        cv2.ellipse(ellipse, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA, shift)
        alpha = ellipse[:, :, None].astype(np.float32) / 255.0
        roi[:] = (covered * alpha + roi * (1.0 - alpha) + 0.5).astype(np.uint8)

    if style.kind == "character":
        # 既定では透過部分のある画像でも顔が見えないよう、モザイクまたはぼかしの上に重ねる
        assert style.sprite is not None
        body = getattr(style, "_sprite_body")
        _draw_sprite(frame, box, style.sprite, body, fit_only=style.underlay == "none")


def _pixelate(roi: np.ndarray, box: Box, strength: int, *, smooth: bool) -> np.ndarray:
    cell = max(_MIN_CELL_PX, math.ceil(max(box.w, box.h) / _CELLS_BY_STRENGTH[strength]))
    height, width = roi.shape[:2]
    small_size = (max(1, round(width / cell)), max(1, round(height / cell)))
    small = cv2.resize(roi, small_size, interpolation=cv2.INTER_AREA)
    if not smooth:
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    # 縮小で細部を捨ててから拡大するので、ぼかしでも元の顔は復元できない
    enlarged = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    kernel = cell | 1
    return cv2.GaussianBlur(enlarged, (kernel, kernel), 0)


def _draw_sprite(
    frame: np.ndarray,
    box: Box,
    sprite: np.ndarray,
    body: tuple[float, float, float, float],
    *,
    fit_only: bool = False,
) -> None:
    scx, scy, sw, sh = body
    if fit_only:
        scale = (max(box.w, box.h) / max(sw, sh)) * _SPRITE_MARGIN
    else:
        scale = max(box.w / sw, box.h / sh) * _SPRITE_MARGIN
    sp_h, sp_w = sprite.shape[:2]
    left = box.cx - scx * scale
    top = box.cy - scy * scale
    height, width = frame.shape[:2]
    x0 = max(0, math.floor(left))
    y0 = max(0, math.floor(top))
    x1 = min(width, math.ceil(left + sp_w * scale))
    y1 = min(height, math.ceil(top + sp_h * scale))
    if x1 <= x0 or y1 <= y0:
        return
    # 整数座標に丸めずサブピクセル精度で配置して、動きが角つくのを防ぐ
    transform = np.array(
        [[scale, 0.0, left - x0], [0.0, scale, top - y0]],
        dtype=np.float32,
    )
    part = cv2.warpAffine(
        sprite,
        transform,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = part[:, :, 3:4].astype(np.float32) / 255.0
    target = frame[y0:y1, x0:x1]
    target[:] = (part[:, :, :3] * alpha + target * (1.0 - alpha) + 0.5).astype(np.uint8)
