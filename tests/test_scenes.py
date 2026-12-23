from __future__ import annotations

import numpy as np

from facemask.scenes import change, find_cuts, signature


def frame(value: int) -> np.ndarray:
    return np.full((90, 160, 3), value, np.uint8)


def test_identical_frames_have_no_change():
    assert change(signature(frame(80)), signature(frame(80))) == 0.0


def test_completely_different_frames_change_fully():
    assert change(signature(frame(0)), signature(frame(255))) == 1.0


def test_isolated_spike_is_a_cut():
    assert find_cuts([0.0, 0.01, 0.02, 0.4, 0.02, 0.01]) == [3]


def test_cut_in_a_small_part_of_the_screen_is_found():
    # 画面収録などで動画が画面の一部にしか映っていない場合
    assert find_cuts([0.0, 0.04, 0.2, 0.05, 0.04]) == [2]


def test_sustained_motion_is_not_a_cut():
    assert find_cuts([0.0, 0.1, 0.12, 0.13, 0.11, 0.1]) == []


def test_small_changes_are_not_cuts():
    assert find_cuts([0.0, 0.0, 0.05, 0.0, 0.0]) == []


def test_cut_on_the_last_frame_is_found():
    assert find_cuts([0.0, 0.0, 0.5]) == [2]
