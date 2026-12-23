"""顔検出モデル（YuNet, MIT License）の取得と検証。"""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    f"face_detection_yunet/{YUNET_NAME}"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

_DOWNLOAD_TIMEOUT_SEC = 30
_DOWNLOAD_ATTEMPTS = 3


class ModelError(RuntimeError):
    """モデルを用意できなかった。"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_yunet(model_dir: Path = MODEL_DIR) -> Path:
    """検証済みのモデルファイルのパスを返す。無ければダウンロードする。"""
    path = model_dir / YUNET_NAME
    if path.exists():
        if _sha256(path) == YUNET_SHA256:
            return path
        # 壊れたファイルや差し替えられたファイルは使わず取り直す
        path.unlink()

    model_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    last_error: Exception | None = None
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(YUNET_URL, timeout=_DOWNLOAD_TIMEOUT_SEC) as res:
                tmp.write_bytes(res.read())
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            time.sleep(2**attempt)
    else:
        tmp.unlink(missing_ok=True)
        raise ModelError(
            f"顔検出モデルをダウンロードできませんでした: {last_error}\n"
            f"手動で {YUNET_URL} を {path} に保存してください。"
        )

    actual = _sha256(tmp)
    if actual != YUNET_SHA256:
        tmp.unlink()
        raise ModelError(
            f"顔検出モデルのハッシュが一致しません（期待 {YUNET_SHA256}、実際 {actual}）。"
        )
    tmp.replace(path)
    return path
