from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from facemask.effects import MaskStyle
from facemask.pipeline import process_video
from facemask.tracking import Detection
from facemask.verify import (
    SAMPLES_PER_TRACK,
    TRUSTED_SCORE,
    ZoomVerifier,
    _square_crop,
    confirm_tracks,
    drop_body_parts,
    needs_verification,
)

RED = MaskStyle("solid", color=(0, 0, 255))
BLANK = np.zeros((240, 320, 3), np.uint8)
MIN_ZOOM_SCORE = 0.7


def needs(track) -> float:
    return MIN_ZOOM_SCORE


def det(score: float, x: float = 100) -> Detection:
    return Detection(x=x, y=60, w=40, h=50, score=score)


class FakeVerifier:
    def __init__(self, result: float) -> None:
        self.result = result
        self.calls: list[Detection] = []

    def score(self, frame: np.ndarray, detection: Detection) -> float:
        self.calls.append(detection)
        return self.result


class DoubtfulDetector:
    """顔かどうか怪しいスコアで毎フレーム同じ場所を報告する検出器。"""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [det(0.7)]


def read_blank(index: int) -> np.ndarray:
    return BLANK


def test_confident_track_needs_no_verification():
    assert not needs_verification({0: det(0.5), 1: det(TRUSTED_SCORE)})
    assert needs_verification({0: det(0.5), 1: det(TRUSTED_SCORE - 0.01)})


def test_confident_tracks_are_kept_without_asking_the_verifier():
    verifier = FakeVerifier(0.0)
    tracks = [{0: det(0.95)}]
    assert confirm_tracks(tracks, read_blank, verifier, needs) == tracks
    assert verifier.calls == []


def test_doubtful_track_is_kept_when_zoom_confirms_it():
    tracks = [{0: det(0.7)}]
    assert confirm_tracks(tracks, read_blank, FakeVerifier(MIN_ZOOM_SCORE), needs) == tracks


def test_doubtful_track_is_dropped_when_zoom_rejects_it():
    confident, doubtful = {0: det(0.95)}, {0: det(0.7, x=200)}
    kept = confirm_tracks([doubtful, confident], read_blank, FakeVerifier(MIN_ZOOM_SCORE - 0.01), needs)
    assert kept == [confident]


def test_only_the_best_detections_of_a_track_are_checked():
    track = {index: det(0.5 + index * 0.02) for index in range(10)}
    verifier = FakeVerifier(0.0)
    confirm_tracks([track], read_blank, verifier, needs)
    assert [d.score for d in verifier.calls] == sorted(
        (d.score for d in track.values()), reverse=True
    )[:SAMPLES_PER_TRACK]


def test_verification_reads_the_frame_of_the_checked_detection():
    requested: list[int] = []

    def read(index: int) -> np.ndarray:
        requested.append(index)
        return BLANK

    confirm_tracks([{4: det(0.6), 9: det(0.8)}], read, FakeVerifier(1.0), needs)
    # スコアの高い 9 フレーム目で確認が取れたら、残りは読まない
    assert requested == [9]


def test_progress_reaches_one():
    seen: list[float] = []
    confirm_tracks([{0: det(0.7)}, {0: det(0.6, x=200)}], read_blank, FakeVerifier(0.0), needs, seen.append)
    assert seen == [0.5, 1.0]


@pytest.mark.parametrize(
    "detection",
    [det(0.7), Detection(-30, -30, 40, 40, 0.7), Detection(300, 220, 60, 60, 0.7),
     Detection(5000, 5000, 40, 40, 0.7)],
    ids=["inside", "top-left", "bottom-right", "off-screen"],
)
def test_crop_is_always_square(detection: Detection):
    crop = _square_crop(BLANK, detection, context=2.5)
    assert crop.shape[0] == crop.shape[1] > 0
    assert crop.shape[2] == 3


def test_zoom_verifier_finds_no_face_in_a_blank_frame():
    assert ZoomVerifier().score(BLANK, det(0.7)) == 0.0


class FakeNet:
    """拡大後の画像に対して、決まった顔を返す検出器の代役。"""

    def __init__(
        self, x: float, y: float, side: float, score: float
    ) -> None:
        face = np.zeros(15, np.float32)
        face[:4], face[14] = (x, y, side, side), score
        self.faces = np.array([face])

    def detect(self, image: np.ndarray):
        return 1, self.faces


def zoom_score_with(net: FakeNet) -> float:
    verifier = ZoomVerifier()
    verifier._net = net
    return verifier.score(BLANK, det(0.7))


def test_zoom_accepts_a_face_of_the_expected_size_at_the_centre():
    # 2.5 倍の範囲を 256px に拡大すると、元の検出枠は中央の約 102px になる
    assert zoom_score_with(FakeNet(78, 78, 100, 0.9)) == pytest.approx(0.9)


def test_zoom_ignores_a_much_smaller_face_inside_the_detection():
    # 大きな誤検出枠の中に小さな顔が映っていても、その枠を顔とは認めない
    assert zoom_score_with(FakeNet(118, 118, 20, 0.9)) == 0.0


def test_zoom_ignores_a_face_away_from_the_centre():
    assert zoom_score_with(FakeNet(0, 0, 100, 0.9)) == 0.0


def test_doubtful_track_under_a_confident_face_is_dropped_as_a_body_part():
    # 胸の前に出した手は顔と誤認されやすく、拡大再検出も通ることがある
    head = {0: Detection(100, 60, 40, 50, 0.95)}
    hand = {0: Detection(110, 130, 30, 30, 0.6)}
    assert drop_body_parts([head, hand]) == [head]


def test_small_doubtful_track_under_a_face_is_kept():
    # 奥にいる別の人の小さな顔かもしれない
    head = {0: Detection(100, 60, 40, 50, 0.95)}
    far_face = {0: Detection(115, 135, 10, 12, 0.6)}
    assert drop_body_parts([head, far_face]) == [head, far_face]


def test_doubtful_track_beside_a_face_is_kept():
    head = {0: Detection(100, 60, 40, 50, 0.95)}
    neighbour = {0: Detection(260, 60, 40, 50, 0.6)}
    assert drop_body_parts([head, neighbour]) == [head, neighbour]


def test_spectator_diagonally_below_in_stands_is_not_dropped_as_body_part():
    # 観客席（ひな壇）で斜め下や2段下にいる別人の顔を、上の人の胴体として消さない
    upper_spectator = {0: Detection(100, 40, 36, 44, 0.92)}
    diagonal_lower = {0: Detection(170, 100, 34, 42, 0.68)}
    two_rows_lower = {0: Detection(102, 240, 34, 42, 0.68)}
    kept = drop_body_parts([upper_spectator, diagonal_lower, two_rows_lower])
    assert kept == [upper_spectator, diagonal_lower, two_rows_lower]


def test_confident_track_under_another_face_is_kept():
    head = {0: Detection(100, 60, 40, 50, 0.95)}
    crouching = {0: Detection(105, 140, 40, 50, 0.95)}
    assert drop_body_parts([head, crouching]) == [head, crouching]


def test_pipeline_drops_tracks_the_verifier_rejects(sample_video: Path, tmp_path: Path):
    result = process_video(
        sample_video, tmp_path / "out.mp4", RED,
        detector=DoubtfulDetector(), verifier=FakeVerifier(0.0),
    )
    assert result.faces == 0 and result.masked_frames == 0


def test_pipeline_keeps_tracks_the_verifier_confirms(sample_video: Path, tmp_path: Path):
    result = process_video(
        sample_video, tmp_path / "out.mp4", RED,
        detector=DoubtfulDetector(), verifier=FakeVerifier(1.0),
    )
    assert result.faces == 1 and result.masked_frames == result.frames


def test_strict_sensitivity_accepts_a_lower_zoom_score_for_a_lasting_track(
    sample_video: Path, tmp_path: Path
):
    def faces(sensitivity: str) -> int:
        return process_video(
            sample_video, tmp_path / "out.mp4", RED,
            sensitivity=sensitivity, detector=DoubtfulDetector(), verifier=FakeVerifier(0.55),
        ).faces

    assert faces("standard") == 0
    assert faces("strict") == 1


def test_strict_sensitivity_still_drops_what_zoom_rejects(sample_video: Path, tmp_path: Path):
    # 確かめずに隠すと、画面全体を囲むような誤検出までマスクになってしまう
    result = process_video(
        sample_video, tmp_path / "out.mp4", RED,
        sensitivity="strict", detector=DoubtfulDetector(), verifier=FakeVerifier(0.0),
    )
    assert result.faces == 0


def test_progress_reports_the_verify_stage(sample_video: Path, tmp_path: Path):
    stages: list[str] = []
    process_video(
        sample_video, tmp_path / "out.mp4", RED,
        detector=DoubtfulDetector(), verifier=FakeVerifier(1.0),
        progress=lambda stage, fraction: stages.append(stage),
    )
    assert list(dict.fromkeys(stages)) == ["detect", "verify", "render"]
