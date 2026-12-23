from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from facemask.effects import MaskStyle
from facemask.pipeline import process_video, render_preview
from facemask.tracking import Detection
from facemask.video import VideoError, probe, read_frame_at, read_frames

from .conftest import FACE, VIDEO_FRAMES, VIDEO_SIZE, FixedDetector, NoFaceDetector

RED = MaskStyle("solid", color=(0, 0, 255))


def test_output_keeps_resolution_frames_and_audio(sample_video: Path, tmp_path: Path):
    output = tmp_path / "out.mp4"
    result = process_video(sample_video, output, RED, detector=FixedDetector())

    source_info, output_info = probe(sample_video), probe(output)
    assert (output_info.width, output_info.height) == VIDEO_SIZE
    assert output_info.fps_value == pytest.approx(source_info.fps_value)
    assert output_info.audio_codec == "aac"
    assert len(list(read_frames(output, output_info))) == VIDEO_FRAMES
    assert result.frames == result.masked_frames == VIDEO_FRAMES
    assert result.faces == 1


def test_face_is_masked_and_the_rest_is_preserved(sample_video: Path, tmp_path: Path):
    output = tmp_path / "out.mp4"
    process_video(sample_video, output, RED, detector=FixedDetector())

    info = probe(sample_video)
    before = read_frame_at(sample_video, info, 0.5).astype(int)
    after = read_frame_at(output, probe(output), 0.5).astype(int)

    cx, cy = (round(v) for v in FACE.center)
    blue, green, red = after[cy, cx]
    assert red > 200 and blue < 60 and green < 60
    # 顔から離れた場所は再エンコードの誤差程度しか変わらない
    assert np.abs(after[150:, :60] - before[150:, :60]).mean() < 6


def test_progress_runs_from_detection_to_rendering(sample_video: Path, tmp_path: Path):
    events: list[tuple[str, float]] = []
    process_video(
        sample_video, tmp_path / "out.mp4", RED,
        detector=FixedDetector(), progress=lambda stage, fraction: events.append((stage, fraction)),
    )
    fractions = [fraction for _, fraction in events]
    assert fractions == sorted(fractions)
    assert events[0][0] == "detect" and events[-1] == ("render", pytest.approx(1.0))


def test_video_without_faces_is_copied_unmasked(sample_video: Path, tmp_path: Path):
    result = process_video(sample_video, tmp_path / "out.mp4", RED, detector=NoFaceDetector())
    assert result.faces == 0 and result.masked_frames == 0
    assert (tmp_path / "out.mp4").exists()


def test_failure_leaves_no_partial_output(sample_video: Path, tmp_path: Path):
    class Exploding:
        def detect(self, frame):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        process_video(sample_video, tmp_path / "out.mp4", RED, detector=Exploding())
    assert list(tmp_path.iterdir()) == []


def test_non_video_file_is_rejected(tmp_path: Path):
    bogus = tmp_path / "bogus.mp4"
    bogus.write_text("this is not a video")
    with pytest.raises(VideoError):
        process_video(bogus, tmp_path / "out.mp4", RED, detector=FixedDetector())


def test_preview_masks_a_single_frame(sample_video: Path):
    info = probe(sample_video)
    frame = render_preview(sample_video, info, 0.2, RED, detector=FixedDetector())
    cx, cy = (round(v) for v in FACE.center)
    assert tuple(frame[cy, cx]) == (0, 0, 255)
    assert frame.shape == (VIDEO_SIZE[1], VIDEO_SIZE[0], 3)


class FixedScore:
    def __init__(self, result: float) -> None:
        self.result = result

    def score(self, frame: np.ndarray, detection: Detection) -> float:
        return self.result


class HandDetector:
    """顔かどうか怪しいスコアで、手の位置を報告する検出器。"""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [Detection(FACE.x, FACE.y, FACE.w, FACE.h, 0.6)]


def test_preview_does_not_mask_what_zoom_rejects(sample_video: Path):
    # 仕上がりでは除外される手やシャツが、プレビューでだけ隠れて見えてはいけない
    info = probe(sample_video)
    original = read_frame_at(sample_video, info, 0.2)
    frame = render_preview(
        sample_video, info, 0.2, RED, detector=HandDetector(), verifier=FixedScore(0.0)
    )
    assert np.array_equal(frame, original)


def test_preview_masks_a_doubtful_detection_that_zoom_confirms(sample_video: Path):
    info = probe(sample_video)
    frame = render_preview(
        sample_video, info, 0.2, RED, detector=HandDetector(), verifier=FixedScore(0.9)
    )
    cx, cy = (round(v) for v in FACE.center)
    assert tuple(frame[cy, cx]) == (0, 0, 255)


class FaceAndHandDetector:
    """確実な顔と、その胸の前に出した手を報告する検出器。"""

    hand = Detection(FACE.x + 5, FACE.y + 70, 30, 30, 0.6)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [FACE, self.hand]


def test_preview_does_not_mask_a_hand_in_front_of_the_body(sample_video: Path):
    info = probe(sample_video)
    original = read_frame_at(sample_video, info, 0.2)
    frame = render_preview(
        sample_video, info, 0.2, RED, detector=FaceAndHandDetector(), verifier=FixedScore(0.9)
    )
    hx, hy = (round(v) for v in FaceAndHandDetector.hand.center)
    assert tuple(frame[hy, hx]) == tuple(original[hy, hx])


def test_verification_uses_pass1_cfr_patches_without_seeking_video(
    sample_video: Path, tmp_path: Path, monkeypatch
):
    from facemask.pipeline import analyze_scan, scan_video

    class Doubtful:
        def detect(self, frame: np.ndarray) -> list[Detection]:
            return [Detection(100, 60, 40, 50, 0.65)]

    def forbid_seek(*args, **kwargs):
        raise AssertionError("パッチキャッシュがあるため read_frame_at は呼ばれないはず")

    monkeypatch.setattr("facemask.pipeline.read_frame_at", forbid_seek)
    scan = scan_video(sample_video, detector=Doubtful())
    analyzed = analyze_scan(scan, verifier=FixedScore(0.85))
    assert len(analyzed.tracks) == 1


def test_preview_reflects_sensitivity_original_mode_and_manual_masks(sample_video: Path):
    from facemask.tracking import ManualMask

    class FaintDetector:
        def detect(self, frame: np.ndarray) -> list[Detection]:
            return [Detection(FACE.x, FACE.y, FACE.w, FACE.h, 0.38)]

    info = probe(sample_video)
    original = read_frame_at(sample_video, info, 0.2)
    cx, cy = (round(v) for v in FACE.center)

    # 標準感度（閾値 0.45）では拾わないが、厳格感度（閾値 0.35 + zoom 0.55）では拾う
    std_frame = render_preview(
        sample_video, info, 0.2, RED, sensitivity="standard",
        detector=FaintDetector(), verifier=FixedScore(0.55),
    )
    strict_frame = render_preview(
        sample_video, info, 0.2, RED, sensitivity="strict",
        detector=FaintDetector(), verifier=FixedScore(0.55),
    )
    assert np.array_equal(std_frame, original)
    assert tuple(strict_frame[cy, cx]) == (0, 0, 255)

    # show_original=True ならマスクを描かない
    orig_mode = render_preview(
        sample_video, info, 0.2, RED, detector=FixedDetector(), show_original=True
    )
    assert np.array_equal(orig_mode, original)

    # 手動スポットマスクは検出ゼロでも指定時刻でマスクされる
    spot = ManualMask(start_time=0.1, end_time=0.4, cx=200, cy=150, w=40, h=40)
    manual_frame = render_preview(
        sample_video, info, 0.2, RED, detector=NoFaceDetector(), manual_masks=[spot]
    )
    assert tuple(manual_frame[150, 200]) == (0, 0, 255)


def test_compute_frame_boxes_memoizes_across_preview_scrubs(sample_video: Path, monkeypatch):
    import facemask.pipeline as pl
    from facemask.pipeline import analyze_scan, compute_frame_boxes, scan_video

    scan = scan_video(sample_video, detector=FixedDetector())
    analyzed = analyze_scan(scan)

    calls = 0
    real_mask_boxes = pl.mask_boxes

    def counting_mask_boxes(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_mask_boxes(*args, **kwargs)

    monkeypatch.setattr(pl, "mask_boxes", counting_mask_boxes)
    compute_frame_boxes(scan, analyzed, scale=1.7, excluded_tracks=[])
    compute_frame_boxes(scan, analyzed, scale=1.7, excluded_tracks=[])
    assert calls == 1

    # パラメータが変われば再計算される
    compute_frame_boxes(scan, analyzed, scale=2.0, excluded_tracks=[])
    assert calls == 2
