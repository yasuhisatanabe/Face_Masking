"""動画 1 本を「検出 → 追従 → マスクして書き出し」の 2 パスで処理する。"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import scenes
from .detector import Detector, FaceDetector
from .effects import MaskStyle, apply_masks
from .tracking import (
    Box,
    Detection,
    ManualMask,
    Track,
    TrackingConfig,
    apply_manual_masks,
    build_tracks,
    expand,
    mask_boxes,
    merge_overlapping,
)
from .verify import (
    TRUSTED_SCORE,
    Verifier,
    ZoomVerifier,
    confirm_tracks,
    drop_body_parts,
    is_on_body,
    needs_verification,
    square_crop,
)
from .video import FrameWriter, VideoInfo, probe, read_frame_at, read_frames

# 横顔やうつむいた頭でも髪がはみ出しにくい倍率（サンプル動画で見比べて決めた）
DEFAULT_SCALE = 1.7
MIN_SCALE = 1.0
MAX_SCALE = 3.0
# プレビューは 1 枚だけで追従できないため、本処理より低いスコアまで拾う
_PREVIEW_MIN_SCORE_STANDARD = 0.45
_PREVIEW_MIN_SCORE_STRICT = 0.35
_DETECT_END = 0.55
_VERIFY_END = 0.6
# 1 パス目で保持する検証・サムネイル用切り出し画像のメモリ上限（128MB）
_PATCH_CACHE_LIMIT_BYTES = 128 * 1024 * 1024
_PATCH_CONTEXT_MARGIN = 4.4

ProgressCallback = Callable[[str, float], None]


@dataclass(frozen=True)
class Result:
    frames: int
    faces: int
    masked_frames: int


@dataclass(frozen=True)
class TrackSummary:
    """検出された人物（軌跡）1 件の概要。画面での確認・ON/OFF 選択に使う。"""

    id: int
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    frame_count: int
    max_score: float
    best_frame: int

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time": round(self.start_time, 2),
            "end_time": round(self.end_time, 2),
            "frame_count": self.frame_count,
            "max_score": round(self.max_score, 3),
            "best_frame": self.best_frame,
        }


class _PatchStore:
    """1 パス目でデコードした CFR フレームから検出周辺の画素だけを保持する。

    VFR 動画で `ffmpeg -ss` シークを使うとフレーム番号がずれて拡大再検出が失敗する
    問題を防ぎつつ、全フレームを丸ごと保持せずに高速なインメモリ検証を実現する。
    """

    def __init__(self, width: int, height: int, limit_bytes: int = _PATCH_CACHE_LIMIT_BYTES) -> None:
        self.width = width
        self.height = height
        self._limit = limit_bytes
        self._used = 0
        self._patches: dict[int, list[tuple[int, int, np.ndarray]]] = {}
        self._complete_frames: set[int] = set()

    def capture(self, index: int, frame: np.ndarray, detections: Sequence[Detection], *, keep_all: bool = False) -> None:
        targets = [
            det for det in detections
            if keep_all or det.score < TRUSTED_SCORE
        ]
        if not targets:
            self._complete_frames.add(index)
            return
        saved: list[tuple[int, int, np.ndarray]] = []
        added_bytes = 0
        for det in targets:
            cx, cy = det.center
            half = max(4, math.ceil(det.size * _PATCH_CONTEXT_MARGIN / 2))
            x0 = max(0, round(cx) - half)
            y0 = max(0, round(cy) - half)
            x1 = min(self.width, round(cx) + half)
            y1 = min(self.height, round(cy) + half)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = frame[y0:y1, x0:x1].copy()
            added_bytes += crop.nbytes
            saved.append((x0, y0, crop))
        if self._used + added_bytes <= self._limit:
            self._patches[index] = saved
            self._used += added_bytes
            self._complete_frames.add(index)

    def has_frame(self, index: int) -> bool:
        return index in self._complete_frames

    def reconstruct(self, index: int) -> np.ndarray:
        canvas = np.zeros((self.height, self.width, 3), np.uint8)
        for x0, y0, crop in self._patches.get(index, ()):
            h, w = crop.shape[:2]
            canvas[y0 : y0 + h, x0 : x0 + w] = crop
        return canvas


@dataclass
class VideoScan:
    """1 パス目の全フレーム検出結果とカット位置のキャッシュ。"""

    source: Path
    info: VideoInfo
    detections: list[list[Detection]]
    cuts: list[int]
    patches: _PatchStore
    _zoom_memo: dict[tuple[int, float, float, float, float], float] = field(default_factory=dict)
    _boxes_memo: dict[tuple, tuple[list[Track], list[list[Box]]]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def frame_count(self) -> int:
        return len(self.detections)

    def read_cfr_frame(self, index: int) -> np.ndarray:
        if self.patches.has_frame(index):
            return self.patches.reconstruct(index)
        # 長尺動画でパッチ上限を超えた場合も、-ss シークではなく CFR デコード列の
        # 該当インデックスを読んでフレームずれを防ぐ
        for current, frame in enumerate(read_frames(self.source, self.info)):
            if current == index:
                return frame
        return read_frame_at(self.source, self.info, index / self.info.fps_value)

    def cached_zoom_score(
        self,
        frame_index: int,
        detection: Detection,
        compute: Callable[[], float],
    ) -> float:
        key = (
            frame_index,
            round(detection.x, 2),
            round(detection.y, 2),
            round(detection.w, 2),
            round(detection.h, 2),
        )
        with self._lock:
            cached = self._zoom_memo.get(key)
        if cached is not None:
            return cached
        value = compute()
        with self._lock:
            self._zoom_memo[key] = value
        return value

    def cached_boxes(
        self,
        key: tuple,
        compute: Callable[[], tuple[list[Track], list[list[Box]]]],
    ) -> tuple[list[Track], list[list[Box]]]:
        with self._lock:
            cached = self._boxes_memo.get(key)
        if cached is not None:
            return cached
        computed = compute()
        with self._lock:
            if len(self._boxes_memo) >= 4:
                self._boxes_memo.pop(next(iter(self._boxes_memo)))
            self._boxes_memo[key] = computed
        return computed


@dataclass(frozen=True)
class AnalyzedVideo:
    """特定の感度で構築・検証した軌跡一覧。"""

    sensitivity: str
    config: TrackingConfig
    tracks: list[Track]
    summaries: list[TrackSummary]


class _MemoizingVerifier:
    """同じ候補に対する拡大再検出スコアをメモ化し、感度切り替え時の再推論を省く。"""

    def __init__(self, inner: Verifier, scan: VideoScan) -> None:
        self._inner = inner
        self._scan = scan
        self._current_index = -1

    def bind_frame(self, index: int) -> None:
        self._current_index = index

    def score(self, frame: np.ndarray, detection: Detection) -> float:
        return self._scan.cached_zoom_score(
            self._current_index,
            detection,
            lambda: self._inner.score(frame, detection),
        )


def _validate_scale(scale: float) -> None:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale は正の数で指定してください。")


def scan_video(
    source: Path,
    *,
    info: VideoInfo | None = None,
    detector: Detector | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: threading.Event | None = None,
    keep_thumbnails: bool = False,
) -> VideoScan:
    """1 パス目: 全フレームの顔検出とカット検出を行う。"""
    info = info or probe(source)
    detector = detector or FaceDetector()
    total = info.frame_count
    patches = _PatchStore(info.width, info.height)

    detections: list[list[Detection]] = []
    changes: list[float] = []
    previous = None
    for index, frame in enumerate(read_frames(source, info, cancel=cancel)):
        frame_dets = detector.detect(frame)
        detections.append(frame_dets)
        patches.capture(index, frame, frame_dets, keep_all=keep_thumbnails)
        current = scenes.signature(frame)
        changes.append(0.0 if previous is None else scenes.change(previous, current))
        previous = current
        if progress is not None:
            progress(min(1.0, (index + 1) / total))
    if not detections:
        raise ValueError("動画からフレームを 1 枚も読み取れませんでした。")

    cuts = scenes.find_cuts(changes)
    return VideoScan(source=source, info=info, detections=detections, cuts=cuts, patches=patches)


def analyze_scan(
    scan: VideoScan,
    *,
    sensitivity: str = "standard",
    verifier: Verifier | None = None,
    progress: Callable[[float], None] | None = None,
) -> AnalyzedVideo:
    """スキャン結果から指定感度で軌跡を構築・拡大検証し、安定した順序で返す。"""
    config = TrackingConfig.for_video(scan.info.fps_value, sensitivity)
    tracks = drop_body_parts(build_tracks(scan.detections, config, scan.cuts))
    if any(needs_verification(track) for track in tracks):
        memo_verifier = _MemoizingVerifier(verifier or ZoomVerifier(), scan)

        def read_for_verify(index: int) -> np.ndarray:
            memo_verifier.bind_frame(index)
            return scan.read_cfr_frame(index)

        tracks = confirm_tracks(
            tracks,
            read_for_verify,
            memo_verifier,
            config.zoom_score_needed,
            progress,
        )

    # 出現フレーム順・座標順で安定した ID を振る
    ordered = sorted(
        tracks,
        key=lambda t: (min(t), round(t[min(t)].x, 1), round(t[min(t)].y, 1)),
    )
    fps = scan.info.fps_value
    summaries: list[TrackSummary] = []
    for idx, track in enumerate(ordered, start=1):
        start_f = min(track)
        end_f = max(track)
        best_f = max(track, key=lambda f: (track[f].score, track[f].size))
        summaries.append(
            TrackSummary(
                id=idx,
                start_frame=start_f,
                end_frame=end_f,
                start_time=start_f / fps,
                end_time=end_f / fps,
                frame_count=len(track),
                max_score=max(d.score for d in track.values()),
                best_frame=best_f,
            )
        )
    return AnalyzedVideo(
        sensitivity=sensitivity,
        config=config,
        tracks=ordered,
        summaries=summaries,
    )


def compute_frame_boxes(
    scan: VideoScan,
    analyzed: AnalyzedVideo,
    *,
    scale: float = DEFAULT_SCALE,
    excluded_tracks: Collection[int] = (),
    manual_masks: Sequence[ManualMask] = (),
) -> tuple[list[Track], list[list[Box]]]:
    """除外設定と手動マスクを反映したフレームごとのマスク領域を返す（直近の結果をメモ化）。"""
    _validate_scale(scale)
    excluded = frozenset(excluded_tracks)
    manuals = tuple(manual_masks)
    cache_key = (id(analyzed), round(scale, 4), excluded, manuals)

    def _compute() -> tuple[list[Track], list[list[Box]]]:
        selected_tracks = [
            track
            for summary, track in zip(analyzed.summaries, analyzed.tracks)
            if summary.id not in excluded
        ]
        boxes = mask_boxes(selected_tracks, scan.frame_count, analyzed.config, scale, scan.cuts)
        if manuals:
            boxes = apply_manual_masks(boxes, manuals, scan.info.fps_value)
        return selected_tracks, boxes

    return scan.cached_boxes(cache_key, _compute)


def timeline_summary(
    boxes: Sequence[Sequence[Box]],
    fps: float,
    *,
    buckets: int = 120,
) -> dict:
    """タイムライン表示用にマスク適用区間と未検出区間を集約する。"""
    total = len(boxes)
    if total == 0 or fps <= 0:
        return {"buckets": [], "segments": []}
    bucket_count = min(max(1, buckets), total)
    counts = [1 if frame_boxes else 0 for frame_boxes in boxes]
    bucket_values: list[float] = []
    for b in range(bucket_count):
        start = b * total // bucket_count
        end = max(start + 1, (b + 1) * total // bucket_count)
        bucket_values.append(round(sum(counts[start:end]) / (end - start), 3))

    segments: list[dict] = []
    in_mask = False
    seg_start = 0
    for i, has_mask in enumerate(counts):
        if bool(has_mask) and not in_mask:
            in_mask = True
            seg_start = i
        elif not bool(has_mask) and in_mask:
            in_mask = False
            segments.append({
                "start": round(seg_start / fps, 2),
                "end": round(i / fps, 2),
            })
    if in_mask:
        segments.append({
            "start": round(seg_start / fps, 2),
            "end": round(total / fps, 2),
        })
    return {"buckets": bucket_values, "segments": segments}


def track_thumbnail(
    scan: VideoScan,
    analyzed: AnalyzedVideo,
    track_id: int,
    *,
    size: int = 112,
) -> np.ndarray:
    """指定された軌跡の最も鮮明なフレームから顔周辺のサムネイル画像を切り出す。"""
    match = next(
        ((s, t) for s, t in zip(analyzed.summaries, analyzed.tracks) if s.id == track_id),
        None,
    )
    if match is None:
        raise KeyError(f"未知の軌跡 ID です: {track_id}")
    summary, track = match
    det = track[summary.best_frame]
    if scan.patches.has_frame(summary.best_frame):
        frame = scan.patches.reconstruct(summary.best_frame)
    else:
        frame = read_frame_at(scan.source, scan.info, summary.best_frame / scan.info.fps_value)
    crop = square_crop(frame, det, context=2.2)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def render_scanned_video(
    destination: Path,
    scan: VideoScan,
    analyzed: AnalyzedVideo,
    style: MaskStyle,
    *,
    scale: float = DEFAULT_SCALE,
    excluded_tracks: Collection[int] = (),
    manual_masks: Sequence[ManualMask] = (),
    progress: Callable[[float], None] | None = None,
    cancel: threading.Event | None = None,
) -> Result:
    """2 パス目: キャッシュ済みの検出・軌跡結果を使ってマスク動画を書き出す。"""
    selected_tracks, boxes = compute_frame_boxes(
        scan,
        analyzed,
        scale=scale,
        excluded_tracks=excluded_tracks,
        manual_masks=manual_masks,
    )

    partial = destination.with_name(destination.name + ".part")
    writer = FrameWriter(partial, scan.source, scan.info)
    try:
        for index, frame in enumerate(read_frames(scan.source, scan.info, cancel=cancel)):
            if index >= len(boxes):
                break
            apply_masks(frame, boxes[index], style)
            writer.write(frame)
            if progress is not None:
                progress((index + 1) / len(boxes))
        writer.close()
    except BaseException:
        writer.abort()
        partial.unlink(missing_ok=True)
        raise
    partial.replace(destination)
    return Result(
        frames=len(boxes),
        faces=len(selected_tracks),
        masked_frames=sum(1 for frame_boxes in boxes if frame_boxes),
    )


def process_video(
    source: Path,
    destination: Path,
    style: MaskStyle,
    *,
    scale: float = DEFAULT_SCALE,
    sensitivity: str = "standard",
    detector: Detector | None = None,
    verifier: Verifier | None = None,
    progress: ProgressCallback | None = None,
    excluded_tracks: Collection[int] = (),
    manual_masks: Sequence[ManualMask] = (),
    cancel: threading.Event | None = None,
) -> Result:
    """source の顔をマスクした動画を destination に書き出す。"""
    _validate_scale(scale)
    report = progress or (lambda stage, fraction: None)
    scan = scan_video(
        source,
        detector=detector,
        progress=lambda f: report("detect", _DETECT_END * f),
        cancel=cancel,
    )
    analyzed = analyze_scan(
        scan,
        sensitivity=sensitivity,
        verifier=verifier,
        progress=lambda f: report("verify", _DETECT_END + (_VERIFY_END - _DETECT_END) * f),
    )
    return render_scanned_video(
        destination,
        scan,
        analyzed,
        style,
        scale=scale,
        excluded_tracks=excluded_tracks,
        manual_masks=manual_masks,
        progress=lambda f: report("render", _VERIFY_END + (1.0 - _VERIFY_END) * f),
        cancel=cancel,
    )


def _draw_box_overlays(
    frame: np.ndarray,
    active_boxes: Sequence[Box],
    excluded_boxes: Sequence[Box] = (),
) -> None:
    for box in excluded_boxes:
        center = (round(box.cx), round(box.cy))
        axes = (max(1, round(box.w / 2)), max(1, round(box.h / 2)))
        cv2.ellipse(frame, center, axes, 0, 0, 360, (140, 140, 140), 2, cv2.LINE_AA)
    for box in active_boxes:
        center = (round(box.cx), round(box.cy))
        axes = (max(1, round(box.w / 2)), max(1, round(box.h / 2)))
        cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 220, 255), 2, cv2.LINE_AA)


def render_preview(
    source: Path,
    info: VideoInfo,
    seconds: float,
    style: MaskStyle,
    *,
    scale: float = DEFAULT_SCALE,
    sensitivity: str = "standard",
    detector: Detector | None = None,
    verifier: Verifier | None = None,
    scan: VideoScan | None = None,
    analyzed: AnalyzedVideo | None = None,
    excluded_tracks: Collection[int] = (),
    manual_masks: Sequence[ManualMask] = (),
    show_original: bool = False,
    show_boxes: bool = False,
) -> np.ndarray:
    """指定時刻の 1 フレームにマスクをかけて返す。設定の確認用。"""
    _validate_scale(scale)
    config = TrackingConfig.for_video(info.fps_value, sensitivity)
    frame = read_frame_at(source, info, seconds)

    excluded_boxes: list[Box] = []
    if scan is not None and analyzed is not None and scan.frame_count > 0:
        frame_idx = min(scan.frame_count - 1, max(0, round(seconds * info.fps_value)))
        _, all_boxes = compute_frame_boxes(
            scan,
            analyzed,
            scale=scale,
            excluded_tracks=excluded_tracks,
            manual_masks=manual_masks,
        )
        boxes = all_boxes[frame_idx]
        if show_boxes and excluded_tracks:
            kept_as_excluded = set(s.id for s in analyzed.summaries) - set(excluded_tracks)
            _, ex_all = compute_frame_boxes(
                scan, analyzed, scale=scale, excluded_tracks=kept_as_excluded
            )
            excluded_boxes = ex_all[frame_idx]
    else:
        detector = detector or FaceDetector()
        verifier = verifier or ZoomVerifier()
        floor = _PREVIEW_MIN_SCORE_STRICT if sensitivity == "strict" else _PREVIEW_MIN_SCORE_STANDARD
        min_zoom_score = (
            config.persistent_zoom_score
            if config.persistent_zoom_score is not None
            else config.min_zoom_score
        )
        # 本処理と同じ基準で怪しい候補をふるう。確かめずに描くと、プレビューでだけ
        # 手やシャツにマスクが出て、仕上がりと食い違う
        candidates = [det for det in detector.detect(frame) if det.score >= floor]
        faces = [det for det in candidates if det.score >= TRUSTED_SCORE]
        faces += [
            det
            for det in candidates
            if det.score < TRUSTED_SCORE
            and not any(is_on_body(det, face) for face in faces)
            and verifier.score(frame, det) >= min_zoom_score
        ]
        # 1 つの顔に出た複数の検出枠は 1 つのマスクにまとめる
        auto_boxes = [expand(*det.center, det.w, det.h, scale) for det in faces]
        extra = [m.to_box() for m in manual_masks if m.active_at(seconds)]
        boxes = merge_overlapping(auto_boxes + extra)

    if not show_original:
        apply_masks(frame, boxes, style)
    if show_boxes:
        _draw_box_overlays(frame, boxes, excluded_boxes)
    return frame
