from __future__ import annotations

import cv2
import numpy as np
import pytest

from facemask.characters import CHARACTER_LABELS, SIZE, character_sprite, sprite_from_image
from facemask.effects import MaskStyle, apply_masks, parse_hex_color
from facemask.tracking import Box

BOX = Box(cx=160, cy=120, w=80, h=100)


def noise_frame() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)


def styles() -> list[MaskStyle]:
    return [
        MaskStyle("mosaic"),
        MaskStyle("blur"),
        MaskStyle("solid", color=(0, 0, 255)),
        MaskStyle("character", sprite=character_sprite("cat")),
    ]


@pytest.mark.parametrize("style", styles(), ids=lambda s: s.kind)
def test_pixels_outside_the_mask_are_untouched(style: MaskStyle):
    frame = noise_frame()
    original = frame.copy()
    apply_masks(frame, [BOX], style)
    # キャラクターは頭本体で顔領域全体を覆い、耳やアンテナがその上に出るため余白ぶん外側を確認する
    outside = np.ones(frame.shape[:2], bool)
    if style.kind == "character":
        outside[40:185, 85:235] = False
    else:
        outside[60:180, 100:220] = False
    assert np.array_equal(frame[outside], original[outside])


@pytest.mark.parametrize("style", styles(), ids=lambda s: s.kind)
def test_face_area_is_replaced(style: MaskStyle):
    frame = noise_frame()
    original = frame.copy()
    apply_masks(frame, [BOX], style)
    core = (slice(100, 140), slice(140, 180))
    changed = np.any(frame[core] != original[core], axis=2)
    assert changed.mean() > 0.95


def test_mosaic_removes_detail():
    frame = noise_frame()
    apply_masks(frame, [BOX], MaskStyle("mosaic", strength=3))
    core = frame[100:140, 140:180].reshape(-1, 3)
    # 40x40 画素の中に、数個のブロックぶんの色しか残らない
    assert len(np.unique(core, axis=0)) <= 25


def test_stronger_mosaic_is_coarser():
    def colors(strength: int) -> int:
        frame = noise_frame()
        apply_masks(frame, [BOX], MaskStyle("mosaic", strength=strength))
        return len(np.unique(frame[80:160, 130:190].reshape(-1, 3), axis=0))

    assert colors(5) < colors(1)


def test_solid_fills_with_the_given_color():
    frame = noise_frame()
    apply_masks(frame, [BOX], MaskStyle("solid", color=(10, 20, 30)))
    assert np.all(frame[100:140, 140:180] == (10, 20, 30))


@pytest.mark.parametrize("style", styles(), ids=lambda s: s.kind)
@pytest.mark.parametrize(
    "box",
    [Box(0, 0, 60, 60), Box(319, 239, 60, 60), Box(-500, -500, 20, 20), Box(160, 120, 0.4, 0.4)],
    ids=["top-left", "bottom-right", "off-screen", "tiny"],
)
def test_masks_at_frame_edges_do_not_fail(style: MaskStyle, box: Box):
    frame = noise_frame()
    apply_masks(frame, [box], style)
    assert frame.shape == (240, 320, 3)


def test_transparent_character_still_hides_the_face():
    transparent = np.zeros((64, 64, 4), np.uint8)
    frame = noise_frame()
    original = frame.copy()
    apply_masks(frame, [BOX], MaskStyle("character", sprite=transparent))
    core = (slice(100, 140), slice(140, 180))
    assert np.any(frame[core] != original[core], axis=2).mean() > 0.95


def test_invalid_styles_are_rejected():
    with pytest.raises(ValueError):
        MaskStyle("sticker")
    with pytest.raises(ValueError):
        MaskStyle("mosaic", strength=9)
    with pytest.raises(ValueError):
        MaskStyle("character")


@pytest.mark.parametrize("name", CHARACTER_LABELS)
def test_builtin_characters_are_opaque_in_the_middle(name: str):
    sprite = character_sprite(name)
    assert sprite.shape == (SIZE, SIZE, 4)
    middle = sprite[SIZE // 3 : SIZE * 2 // 3, SIZE // 3 : SIZE * 2 // 3, 3]
    assert np.all(middle == 255)


@pytest.mark.parametrize("name", CHARACTER_LABELS)
def test_character_covers_entire_mosaic_area(name: str):
    # 下地モザイクが耳の間やアンテナ脇（上部）からはみ出して見えないことを確認する
    box = Box(cx=160, cy=120, w=80, h=120)
    black = np.zeros((240, 320, 3), np.uint8)
    white = np.full((240, 320, 3), 255, np.uint8)
    style = MaskStyle("character", sprite=character_sprite(name))
    apply_masks(black, [box], style)
    apply_masks(white, [box], style)
    # 楕円マスク内部で背景色の違いが一切透けていなければ、下地モザイクも完全に隠れている
    ellipse = np.zeros((240, 320), np.uint8)
    cv2.ellipse(ellipse, (round(box.cx), round(box.cy)), (round(box.w / 2), round(box.h / 2)), 0, 0, 360, 255, -1)
    assert np.array_equal(black[ellipse > 0], white[ellipse > 0])


def test_custom_image_becomes_a_square_sprite():
    ok, png = cv2.imencode(".png", np.full((100, 300, 3), 200, np.uint8))
    assert ok
    sprite = sprite_from_image(png.tobytes())
    assert sprite.shape[0] == sprite.shape[1] == 300
    assert sprite.shape[2] == 4
    assert sprite[0, 0, 3] == 0 and sprite[150, 150, 3] == 255


def test_non_image_data_is_rejected():
    with pytest.raises(ValueError):
        sprite_from_image(b"not an image")


def test_character_with_no_underlay_leaves_transparent_corners_untouched():
    # 横長スタンプなど、透過部分に楕円モザイクを出したくない場合
    sprite = np.zeros((128, 128, 4), np.uint8)
    sprite[48:80, 16:112] = (0, 255, 0, 255)
    frame = noise_frame()
    original = frame.copy()
    box = Box(cx=160, cy=120, w=80, h=80)
    apply_masks(frame, [box], MaskStyle("character", sprite=sprite, underlay="none"))
    # スプライト上部の透明領域（楕円内だが帯の外）は元画像のまま残る
    assert np.array_equal(frame[85:92, 155:165], original[85:92, 155:165])
    # 中央の不透明帯は緑色に塗られる
    assert np.all(frame[118:122, 155:165, 1] > 240)


def test_invalid_underlay_is_rejected():
    with pytest.raises(ValueError):
        MaskStyle("character", sprite=character_sprite("cat"), underlay="stripes")


def test_parse_hex_color_converts_to_bgr_and_validates():
    assert parse_hex_color("#ff8000") == (0, 128, 255)
    with pytest.raises(ValueError):
        parse_hex_color("ff8000")
