from __future__ import annotations

import pytest

from facemask.tracking import (
    Box,
    Detection,
    ManualMask,
    TrackingConfig,
    apply_manual_masks,
    build_tracks,
    mask_boxes,
)

CONFIG = TrackingConfig(start_score=0.6, max_gap=5, hold=2)


def face(x: float, score: float = 0.9, y: float = 100, size: float = 40) -> Detection:
    return Detection(x=x, y=y, w=size, h=size, score=score)


def covers(box, det: Detection) -> bool:
    cx, cy = det.center
    return abs(box.cx - cx) <= box.w / 2 and abs(box.cy - cy) <= box.h / 2


def test_moving_face_is_one_track():
    frames = [[face(100 + 10 * i)] for i in range(10)]
    tracks = build_tracks(frames, CONFIG)
    assert len(tracks) == 1
    assert sorted(tracks[0]) == list(range(10))


def test_two_faces_stay_separate():
    frames = [[face(100 + 5 * i), face(400 - 5 * i)] for i in range(10)]
    tracks = build_tracks(frames, CONFIG)
    assert len(tracks) == 2
    assert all(len(track) == 10 for track in tracks)


def test_missed_frames_are_filled_by_interpolation():
    frames = [[face(100)], [], [], [], [face(140)]]
    tracks = build_tracks(frames, CONFIG)
    boxes = mask_boxes(tracks, len(frames), CONFIG, scale=1.0)
    assert all(len(frame_boxes) == 1 for frame_boxes in boxes)
    # 検出の無い中間フレームでは、前後の中間位置が覆われている
    assert covers(boxes[2][0], face(120))


def test_gap_longer_than_limit_is_not_bridged():
    frames = [[face(100)]] + [[] for _ in range(CONFIG.max_gap + 5)] + [[face(100)]]
    assert len(build_tracks(frames, CONFIG)) == 2


def test_mask_extends_before_and_after_detection():
    frames = [[] for _ in range(10)]
    frames[5] = [face(100)]
    boxes = mask_boxes(build_tracks(frames, CONFIG), len(frames), CONFIG, scale=1.0)
    masked = [i for i, frame_boxes in enumerate(boxes) if frame_boxes]
    assert masked == [3, 4, 5, 6, 7]


def test_low_score_detection_alone_is_ignored():
    frames = [[face(100, score=0.4)] for _ in range(10)]
    assert build_tracks(frames, CONFIG) == []


def test_low_score_detections_extend_a_confident_track():
    # 横を向いてスコアが落ちた区間も、同じ顔としてマスクし続ける
    frames = [[face(100, score=0.35)], [face(102, score=0.9)], [face(104, score=0.35)]]
    tracks = build_tracks(frames, CONFIG)
    assert len(tracks) == 1
    assert sorted(tracks[0]) == [0, 1, 2]


def test_strict_keeps_persistent_low_score_track():
    frames = [[face(100, score=0.35)] for _ in range(6)]
    strict = TrackingConfig.for_video(30, "strict")
    standard = TrackingConfig.for_video(30, "standard")
    assert len(build_tracks(frames, strict)) == 1
    assert build_tracks(frames, standard) == []


def test_fast_motion_widens_the_mask():
    slow = [[face(100 + i)] for i in range(6)]
    fast = [[face(100 + 30 * i)] for i in range(6)]
    slow_box = mask_boxes(build_tracks(slow, CONFIG), 6, CONFIG, scale=1.0)[3][0]
    fast_box = mask_boxes(build_tracks(fast, CONFIG), 6, CONFIG, scale=1.0)[3][0]
    assert fast_box.w > slow_box.w + 20


def test_mask_always_covers_the_detection():
    frames = [[face(100 + 12 * i, size=40 + 3 * (i % 3))] for i in range(12)]
    boxes = mask_boxes(build_tracks(frames, CONFIG), 12, CONFIG, scale=1.0)
    for frame_dets, frame_boxes in zip(frames, boxes):
        det = frame_dets[0]
        box = frame_boxes[0]
        assert box.w >= det.w and box.h >= det.h
        assert covers(box, det)


def test_scale_enlarges_the_mask():
    frames = [[face(100)] for _ in range(3)]
    tracks = build_tracks(frames, CONFIG)
    small = mask_boxes(tracks, 3, CONFIG, scale=1.0)[1][0]
    large = mask_boxes(tracks, 3, CONFIG, scale=2.0)[1][0]
    assert large.w == pytest.approx(small.w * 2)


def test_unknown_sensitivity_is_rejected():
    with pytest.raises(ValueError):
        TrackingConfig.for_video(30, "extreme")


def test_tracks_do_not_continue_across_a_scene_cut():
    frames = [[face(100)] for _ in range(6)]
    tracks = build_tracks(frames, CONFIG, cuts=[3])
    assert sorted(sorted(track) for track in tracks) == [[0, 1, 2], [3, 4, 5]]


def test_mask_is_not_held_into_another_scene():
    frames = [[] for _ in range(12)]
    frames[5] = [face(100)]
    boxes = mask_boxes(build_tracks(frames, CONFIG, cuts=[5, 7]), 12, CONFIG, 1.0, cuts=[5, 7])
    assert [i for i, frame_boxes in enumerate(boxes) if frame_boxes] == [5, 6]


def test_distant_detection_after_a_gap_is_a_separate_track():
    # 離れた誤検出とつなぐと、間を補間したマスクが画面を横切ってしまう
    frames = [[face(100)], [], [], [], [face(100 + 40 * 3)]]
    assert len(build_tracks(frames, CONFIG)) == 2


def test_low_score_detection_far_from_the_face_is_not_attached():
    frames = [[face(100)], [], [], [face(100 + 60, score=0.35)]]
    tracks = build_tracks(frames, CONFIG)
    assert [sorted(track) for track in tracks] == [[0]]


def test_detection_of_very_different_size_is_a_separate_track():
    frames = [[face(100, size=40)], [face(100, size=80)]]
    assert len(build_tracks(frames, CONFIG)) == 2


def test_low_score_detections_cannot_inflate_a_track():
    # 場面のクロスフェード中などに、顔のそばへ少しずつ大きな誤検出が続いても、
    # それを伝ってマスクが膨らんではいけない
    frames = [[face(100, size=40)]] + [
        [face(100, score=0.4, size=40 * 1.25**step)] for step in range(1, 6)
    ]
    (track,) = build_tracks(frames, CONFIG)
    assert max(det.size for det in track.values()) <= 40 * 1.3


def test_low_score_detections_before_a_face_do_not_join_it_unless_they_match():
    junk = [[face(400, score=0.4, size=200)], [face(250, score=0.5, size=150)]]
    frames = junk + [[face(100, size=40)], [face(102, size=40)]]
    (track,) = build_tracks(frames, CONFIG)
    assert sorted(track) == [2, 3]


def test_low_score_detection_fills_a_gap_between_confident_ones():
    frames = [[face(100)], [face(110, score=0.4)], [face(120)]]
    (track,) = build_tracks(frames, CONFIG)
    assert track[1].score == 0.4


def test_low_score_detection_is_used_by_one_track_only():
    frames = [[face(100), face(130)], [face(115, score=0.4)]]
    tracks = build_tracks(frames, CONFIG)
    assert sorted(len(track) for track in tracks) == [1, 2]


def test_two_detections_on_one_face_become_a_single_mask():
    # 検出器が 1 つの顔に枠を 2 つ出すと、キャラクターが 2 つ重なって見えてしまう
    frames = [[Detection(100, 100, 40, 40, 0.9), Detection(95, 90, 64, 64, 0.7)]]
    boxes = mask_boxes(build_tracks(frames, CONFIG), 1, CONFIG, scale=1.5)[0]
    assert len(boxes) == 1
    assert all(covers(boxes[0], det) for det in frames[0])


def test_neighbouring_faces_keep_separate_masks():
    frames = [[face(100), face(100 + 55)]]
    boxes = mask_boxes(build_tracks(frames, CONFIG), 1, CONFIG, scale=1.5)[0]
    assert len(boxes) == 2


def test_mask_does_not_linger_where_a_face_was_before_a_jump_cut():
    # 背景が同じまま人物だけが飛ぶカットは、画面全体の変化では検出できない
    frames = [[face(100)] for _ in range(4)] + [[face(400)] for _ in range(4)]
    boxes = mask_boxes(build_tracks(frames, CONFIG), 8, CONFIG, scale=1.0)
    assert [len(frame_boxes) for frame_boxes in boxes] == [1] * 8
    assert covers(boxes[3][0], face(100)) and covers(boxes[4][0], face(400))


def test_mask_is_still_held_when_a_face_simply_disappears():
    frames = [[face(100)] for _ in range(4)] + [[] for _ in range(4)]
    boxes = mask_boxes(build_tracks(frames, CONFIG), 8, CONFIG, scale=1.0)
    assert [len(frame_boxes) for frame_boxes in boxes] == [1, 1, 1, 1, 1, 1, 0, 0]


def test_lower_zoom_score_is_accepted_only_for_lasting_tracks():
    # 再検出スコアの低い候補のうち、数フレームで消えるものは手やシャツの誤検出が多い
    strict = TrackingConfig.for_video(30, "strict")
    lasting = {index: face(100) for index in range(30)}
    brief = {index: face(100) for index in range(29)}
    assert strict.zoom_score_needed(lasting) == 0.5
    assert strict.zoom_score_needed(brief) == 0.7


def test_standard_sensitivity_never_lowers_the_zoom_score():
    standard = TrackingConfig.for_video(30, "standard")
    assert standard.zoom_score_needed({index: face(100) for index in range(300)}) == 0.7


def jitter(values: list[float]) -> float:
    """フレームごとの動きの変化（2 階差分）の最大値。大きいほどカクついて見える。"""
    return max(abs(a - 2 * b + c) for a, b, c in zip(values, values[1:], values[2:]))


def test_mask_moves_smoothly_when_detections_shake():
    # 検出枠は顔が止まっていても毎フレーム数ピクセルぶれる
    frames = [[face(100 + (6 if index % 2 else 0))] for index in range(40)]
    boxes = mask_boxes(build_tracks(frames, CONFIG), 40, CONFIG, scale=1.0)
    assert jitter([frame_boxes[0].cx for frame_boxes in boxes]) < 1.0
    assert all(covers(frame_boxes[0], frames[i][0]) for i, frame_boxes in enumerate(boxes))


def test_mask_grows_and_shrinks_gradually():
    sizes = [40] * 15 + [60] + [40] * 15
    frames = [[face(100, size=size)] for size in sizes]
    boxes = mask_boxes(build_tracks(frames, CONFIG), len(frames), CONFIG, scale=1.0)
    widths = [frame_boxes[0].w for frame_boxes in boxes]
    assert max(abs(a - b) for a, b in zip(widths, widths[1:])) < 6
    assert all(width >= size for width, size in zip(widths, sizes))


def test_smoothed_mask_still_contains_a_fast_moving_face():
    # 往復する顔をならすと位置が遅れるので、そのぶん広げて覆い続ける
    frames = [[face(100 + 30 * abs(index % 8 - 4))] for index in range(40)]
    boxes = mask_boxes(build_tracks(frames, CONFIG), 40, CONFIG, scale=1.0)
    for frame_boxes, detections in zip(boxes, frames):
        box, det = frame_boxes[0], detections[0]
        assert box.cx - box.w / 2 <= det.x and det.x + det.w <= box.cx + box.w / 2


def test_mask_reaches_above_the_face_to_cover_the_hair():
    # 検出枠は額〜顎だけ。髪型でも人は見分けられるので頭頂まで覆う
    det = face(100, size=40)
    box = mask_boxes(build_tracks([[det]], CONFIG), 1, CONFIG, scale=1.0)[0][0]
    above = det.y - (box.cy - box.h / 2)
    below = (box.cy + box.h / 2) - (det.y + det.h)
    assert above >= 0.25 * det.h
    assert above > below >= 0


def test_multi_person_head_turn_is_not_mistaken_for_jump_cut():
    # 選手 C が映り続けている最中に、選手 A が横を向いて途切れ、次のフレームで選手 B が現れた場合、
    # ジャンプカットと誤認して前後の延長（hold）を削ってはいけない
    frames = []
    for i in range(8):
        dets = [face(250, score=0.92)]  # 継続中の選手 C
        if i <= 3:
            dets.append(face(80, score=0.72))  # 選手 A（横を向いて途切れる）
        else:
            dets.append(face(420, score=0.72))  # 選手 B（振り向いて現れる）
        frames.append(dets)
    boxes = mask_boxes(build_tracks(frames, CONFIG), 8, CONFIG, scale=1.0)
    # フレーム 4 でも選手 A の延長マスクが残るので 3 人ぶんのマスクが存在する
    assert len(boxes[4]) == 3


def test_manual_spot_mask_is_applied_in_its_time_window():
    empty = [[] for _ in range(10)]
    manual = ManualMask(start_time=0.2, end_time=0.5, cx=120, cy=90, w=50, h=60)
    combined = apply_manual_masks(empty, [manual], fps=10.0)
    masked_indices = [i for i, b in enumerate(combined) if b]
    assert masked_indices == [2, 3, 4, 5]
    assert combined[3][0] == Box(120, 90, 50, 60)


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_non_positive_or_non_finite_scale_is_rejected(bad_scale: float):
    tracks = build_tracks([[face(100)]], CONFIG)
    with pytest.raises(ValueError):
        mask_boxes(tracks, 1, CONFIG, scale=bad_scale)
