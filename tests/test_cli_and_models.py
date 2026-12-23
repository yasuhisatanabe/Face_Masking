from __future__ import annotations

import hashlib
import io
import urllib.error
from pathlib import Path

import cv2
import numpy as np
import pytest

from facemask.__main__ import main
from facemask.models import YUNET_NAME, ModelError, ensure_yunet
from facemask.video import probe, read_frame_at


def test_cli_masks_video_with_custom_solid_color(sample_video: Path, tmp_path: Path, monkeypatch):
    from .conftest import FACE, FixedDetector

    monkeypatch.setattr("facemask.pipeline.FaceDetector", FixedDetector)
    output = tmp_path / "cli_out.mp4"
    main(["mask", str(sample_video), str(output), "--kind", "solid", "--color", "#ff0000"])
    assert output.exists()
    frame = read_frame_at(output, probe(output), 0.3)
    cx, cy = (round(v) for v in FACE.center)
    blue, green, red = (int(v) for v in frame[cy, cx])
    assert red > 200 and blue < 60 and green < 60


def test_cli_supports_character_underlay_option(sample_video: Path, tmp_path: Path, monkeypatch):
    from .conftest import FixedDetector

    monkeypatch.setattr("facemask.pipeline.FaceDetector", FixedDetector)
    sprite_path = tmp_path / "badge.png"
    ok, png = cv2.imencode(".png", np.full((64, 64, 4), (0, 255, 0, 255), np.uint8))
    assert ok
    sprite_path.write_bytes(png.tobytes())

    output = tmp_path / "char_out.mp4"
    main([
        "mask", str(sample_video), str(output),
        "--kind", "character", "--character-image", str(sprite_path),
        "--underlay", "none",
    ])
    assert output.exists()


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--scale", "0"],
        ["--scale", "-1.5"],
        ["--scale", "5.0"],
        ["--color", "red"],
        ["--underlay", "checker"],
    ],
)
def test_cli_rejects_invalid_arguments_cleanly(sample_video: Path, tmp_path: Path, bad_args: list[str]):
    with pytest.raises(SystemExit) as exc:
        main(["mask", str(sample_video), str(tmp_path / "out.mp4"), *bad_args])
    assert exc.value.code == 2


def test_cli_reports_missing_input_file_cleanly(tmp_path: Path):
    with pytest.raises(SystemExit) as exc:
        main(["mask", str(tmp_path / "missing.mp4"), str(tmp_path / "out.mp4")])
    assert "エラー:" in str(exc.value.code)


def test_ensure_yunet_reuses_valid_file(tmp_path: Path, monkeypatch):
    fake_bytes = b"fake-onnx-model"
    fake_hash = hashlib.sha256(fake_bytes).hexdigest()
    monkeypatch.setattr("facemask.models.YUNET_SHA256", fake_hash)
    model_file = tmp_path / YUNET_NAME
    model_file.write_bytes(fake_bytes)

    def fail_open(*args, **kwargs):
        raise AssertionError("検証済みモデルがあるときはダウンロードしないはず")

    monkeypatch.setattr("urllib.request.urlopen", fail_open)
    assert ensure_yunet(tmp_path) == model_file


def test_ensure_yunet_redownloads_when_corrupted(tmp_path: Path, monkeypatch):
    good_bytes = b"verified-onnx-data"
    good_hash = hashlib.sha256(good_bytes).hexdigest()
    monkeypatch.setattr("facemask.models.YUNET_SHA256", good_hash)
    (tmp_path / YUNET_NAME).write_bytes(b"corrupted")

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, timeout=30: io.BytesIO(good_bytes),
    )
    path = ensure_yunet(tmp_path)
    assert path.read_bytes() == good_bytes


def test_ensure_yunet_rejects_hash_mismatch_and_cleans_temp(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("facemask.models.YUNET_SHA256", "0" * 64)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, timeout=30: io.BytesIO(b"tampered-bytes"),
    )
    with pytest.raises(ModelError, match="ハッシュが一致しません"):
        ensure_yunet(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_ensure_yunet_retries_and_raises_on_network_failure(tmp_path: Path, monkeypatch):
    attempts = 0

    def broken_open(url, timeout=30):
        nonlocal attempts
        attempts += 1
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", broken_open)
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(ModelError, match="ダウンロードできませんでした"):
        ensure_yunet(tmp_path)
    assert attempts == 3
    assert list(tmp_path.iterdir()) == []
