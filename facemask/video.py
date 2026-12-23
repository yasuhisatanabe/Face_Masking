"""ffmpeg / ffprobe による動画の読み書き。

デコードとエンコードを ffmpeg に任せることで、回転メタデータや可変フレーム
レートを吸収し、元の解像度と音声を保ったまま出力する。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np

_PROBE_TIMEOUT_SEC = 60
# mp4 にそのまま入れられる音声コーデック。それ以外は AAC に変換する
_MP4_AUDIO_CODECS = {"aac", "mp3", "ac3", "eac3", "alac"}
_HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}
_HDR_TONEMAP_FILTER = (
    "zscale=t=linear:npl=100,format=gbrpf32le,"
    "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,format=bgr24"
)


class VideoError(RuntimeError):
    """動画を読み書きできなかった。"""


class CancelledError(RuntimeError):
    """ユーザーまたはシステムによって処理が中断された。"""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: str  # ffmpeg にそのまま渡せる分数表記（例: "30000/1001"）
    duration: float
    audio_codec: str | None
    is_hdr: bool = False

    @property
    def fps_value(self) -> float:
        return float(Fraction(self.fps))

    @property
    def frame_count(self) -> int:
        """概算のフレーム数。進捗表示にだけ使う。"""
        return max(1, round(self.duration * self.fps_value))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["fps"] = self.fps_value
        return data


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if path is None:
        raise VideoError(f"{tool} が見つかりません。ffmpeg をインストールしてください。")
    return path


@cache
def _has_hdr_tonemap() -> bool:
    """実行環境の ffmpeg が HDR トーンマッピングフィルタ（zscale + tonemap）を持つか。"""
    try:
        done = subprocess.run(
            [_require("ffmpeg"), "-v", "error", "-filters"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired, VideoError):
        return False
    return "zscale" in done.stdout and "tonemap" in done.stdout


def _decode_filter_args(info: VideoInfo) -> list[str]:
    if info.is_hdr and _has_hdr_tonemap():
        return ["-vf", _HDR_TONEMAP_FILTER]
    return []


def _extract_rotation(video_stream: dict) -> int:
    for item in video_stream.get("side_data_list", []):
        if "rotation" in item:
            try:
                return int(round(float(item["rotation"])))
            except (TypeError, ValueError):
                pass
    rotate_tag = video_stream.get("tags", {}).get("rotate")
    if rotate_tag is not None:
        try:
            return int(round(float(rotate_tag)))
        except (TypeError, ValueError):
            pass
    return 0


class _StderrDrain:
    """ffmpeg の stderr を非同期で読み続け、パイプ詰まりによるデッドロックを防ぐ。"""

    def __init__(self, stream) -> None:
        self._chunks: deque[bytes] = deque(maxlen=32)
        self._thread: threading.Thread | None = None
        if stream is not None:
            self._thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
            self._thread.start()

    def _read(self, stream) -> None:
        try:
            while chunk := stream.read(4096):
                self._chunks.append(chunk)
        except OSError:
            pass

    def text(self) -> str:
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return b"".join(self._chunks).decode(errors="replace")


def probe(path: Path) -> VideoInfo:
    command = [
        _require("ffprobe"), "-v", "error", "-show_streams", "-show_format",
        "-of", "json", str(path),
    ]
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=_PROBE_TIMEOUT_SEC
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoError("動画の解析がタイムアウトしました。") from exc
    if done.returncode != 0:
        raise VideoError(f"動画として読み込めませんでした: {done.stderr.strip()[-300:]}")

    data = json.loads(done.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise VideoError("映像ストリームが見つかりません。")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    fps = video.get("avg_frame_rate", "0/0")
    if Fraction(fps.split("/")[0]) == 0 or fps.endswith("/0"):
        fps = video.get("r_frame_rate", "0/0")
    if fps.endswith("/0") or Fraction(fps) <= 0:
        raise VideoError("フレームレートを取得できませんでした。")

    width, height = int(video["width"]), int(video["height"])
    rotation = _extract_rotation(video)
    if abs(rotation) % 180 == 90:
        # ffmpeg はデコード時に自動で回転するので、出てくるフレームは縦横が入れ替わる
        width, height = height, width

    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0)
    if duration <= 0 and video.get("nb_frames"):
        try:
            duration = int(video["nb_frames"]) / float(Fraction(fps))
        except (ValueError, ZeroDivisionError):
            duration = 0.0
    if duration <= 0:
        raise VideoError("動画の長さを取得できませんでした。")

    is_hdr = video.get("color_transfer") in _HDR_TRANSFERS
    return VideoInfo(
        width, height, fps, duration,
        audio.get("codec_name") if audio else None,
        is_hdr=is_hdr,
    )


def _finish(process: subprocess.Popen, drain: _StderrDrain, action: str) -> None:
    code = process.wait()
    stderr = drain.text()
    if code != 0:
        raise VideoError(f"{action}に失敗しました: {stderr.strip()[-500:]}")


def read_frames(
    path: Path,
    info: VideoInfo,
    *,
    cancel: threading.Event | None = None,
) -> Iterator[np.ndarray]:
    """BGR フレームを先頭から順に返す。固定フレームレートに揃える。"""
    command = [
        _require("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:v:0",
        "-fps_mode", "cfr", "-r", info.fps,
        *_decode_filter_args(info),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    size = info.width * info.height * 3
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    drain = _StderrDrain(process.stderr)
    assert process.stdout is not None
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise CancelledError("処理をキャンセルしました。")
            buffer = process.stdout.read(size)
            if len(buffer) < size:
                break
            yield np.frombuffer(buffer, np.uint8).reshape(info.height, info.width, 3).copy()
        _finish(process, drain, "動画のデコード")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def read_frame_at(path: Path, info: VideoInfo, seconds: float) -> np.ndarray:
    """指定時刻のフレームを 1 枚だけ返す。"""
    seconds = min(max(0.0, seconds), max(0.0, info.duration - 0.05))
    command = [
        _require("ffmpeg"), "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(path),
        "-map", "0:v:0", "-frames:v", "1",
        *_decode_filter_args(info),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    try:
        done = subprocess.run(command, capture_output=True, timeout=_PROBE_TIMEOUT_SEC)
    except subprocess.TimeoutExpired as exc:
        raise VideoError("フレームの取得がタイムアウトしました。") from exc
    size = info.width * info.height * 3
    if done.returncode != 0 or len(done.stdout) < size:
        raise VideoError(f"{seconds:.1f} 秒のフレームを取得できませんでした。")
    return np.frombuffer(done.stdout[:size], np.uint8).reshape(info.height, info.width, 3).copy()


class FrameWriter:
    """BGR フレームを H.264 でエンコードし、元動画の音声を付けて mp4 に書き出す。"""

    def __init__(self, destination: Path, source: Path, info: VideoInfo) -> None:
        audio = (
            ["-c:a", "copy"] if info.audio_codec in _MP4_AUDIO_CODECS
            else ["-c:a", "aac", "-b:a", "192k"]
        )
        color_tags = (
            ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
            if info.is_hdr and _has_hdr_tonemap() else []
        )
        command = [
            _require("ffmpeg"), "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{info.width}x{info.height}", "-r", info.fps, "-i", "-",
            "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0?",
            # yuv420p は偶数サイズが必須なので、奇数のときだけ端の画素を引き延ばして偶数化する
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            *color_tags,
            *audio, "-movflags", "+faststart", "-f", "mp4", str(destination),
        ]
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self._drain = _StderrDrain(self._process.stderr)

    def write(self, frame: np.ndarray) -> None:
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(frame.tobytes())
        except BrokenPipeError:
            # ffmpeg が先に終了している。理由は stderr に出ているので close で報告する
            self.close()
            raise

    def close(self) -> None:
        if self._process.stdin and not self._process.stdin.closed:
            try:
                self._process.stdin.close()
            except BrokenPipeError:
                pass
        _finish(self._process, self._drain, "動画のエンコード")

    def abort(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
