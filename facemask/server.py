"""動画をアップロードしてマスク処理するローカル Web アプリ。"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from .characters import CHARACTER_LABELS, character_sprite, sprite_from_image
from .detector import Detector, FaceDetector
from .effects import MaskStyle, parse_hex_color
from .models import ModelError
from .pipeline import (
    DEFAULT_SCALE,
    MAX_SCALE,
    MIN_SCALE,
    AnalyzedVideo,
    VideoScan,
    analyze_scan,
    compute_frame_boxes,
    render_preview,
    render_scanned_video,
    scan_video,
    timeline_summary,
    track_thumbnail,
)
from .tracking import ManualMask
from .verify import Verifier, ZoomVerifier
from .video import CancelledError, VideoError, VideoInfo, probe

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_VIDEO_BYTES = 8 * 1024**3
MAX_IMAGE_BYTES = 10 * 1024**2
CUSTOM_CHARACTER = "custom"
_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}


class ManualMaskInput(BaseModel):
    id: str = ""
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)
    cx: float
    cy: float
    w: float = Field(gt=1.0, le=10000.0)
    h: float = Field(gt=1.0, le=10000.0)

    @model_validator(mode="after")
    def _normalize_order(self) -> ManualMaskInput:
        if self.end_time < self.start_time:
            self.start_time, self.end_time = self.end_time, self.start_time
        if not self.id:
            self.id = uuid.uuid4().hex[:8]
        return self

    def to_manual_mask(self) -> ManualMask:
        return ManualMask(
            start_time=self.start_time,
            end_time=self.end_time,
            cx=self.cx,
            cy=self.cy,
            w=self.w,
            h=self.h,
        )


class SelectionParams(BaseModel):
    excluded_tracks: list[int] = Field(default_factory=list)
    manual_masks: list[ManualMaskInput] = Field(default_factory=list)
    sensitivity: Literal["standard", "strict"] = "standard"
    scale: float = Field(DEFAULT_SCALE, ge=MIN_SCALE, le=MAX_SCALE)


class MaskParams(BaseModel):
    kind: Literal["mosaic", "blur", "solid", "character"] = "mosaic"
    strength: int = Field(3, ge=1, le=5)
    scale: float = Field(DEFAULT_SCALE, ge=MIN_SCALE, le=MAX_SCALE)
    character: str = "smile"
    color: str = Field("#000000", pattern=r"^#[0-9a-fA-F]{6}$")
    underlay: Literal["mosaic", "blur", "none"] = "mosaic"
    sensitivity: Literal["standard", "strict"] = "standard"


class PreviewParams(MaskParams):
    show_original: bool = False
    show_boxes: bool = False


class JobParams(MaskParams):
    excluded_tracks: list[int] | None = None
    manual_masks: list[ManualMaskInput] | None = None


class ScanParams(BaseModel):
    sensitivity: Literal["standard", "strict"] = "standard"


@dataclass
class Video:
    path: Path
    name: str
    info: VideoInfo
    sprite: np.ndarray | None = None
    scan: VideoScan | None = None
    analyzed: dict[str, AnalyzedVideo] = field(default_factory=dict)
    excluded_tracks: dict[str, set[int]] = field(default_factory=dict)
    manual_masks: list[ManualMaskInput] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class Job:
    video_id: str
    output: Path | None
    kind: str = "mask"  # mask / scan
    status: str = "queued"  # queued / running / done / error / cancelled
    stage: str = "queued"
    progress: float = 0.0
    error: str | None = None
    result: dict = field(default_factory=dict)
    cached: bool = False
    started_at: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def eta_seconds(self) -> float | None:
        if self.status != "running" or self.started_at is None or self.progress <= 0.03:
            return None
        elapsed = time.monotonic() - self.started_at
        if elapsed < 0.5:
            return None
        remaining = elapsed * (1.0 - self.progress) / max(self.progress, 0.01)
        return round(max(0.0, remaining), 1)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 4),
            "eta_seconds": self.eta_seconds(),
            "cached": self.cached,
            "error": self.error,
            "result": self.result,
        }


def _prepare_data_dir(base_dir: Path) -> tuple[Path, object | None]:
    """作業ディレクトリを安全に初期化する。

    別プロセスのサーバーが同じディレクトリで稼働中の場合はファイルを消さず、
    プロセス固有のサブディレクトリを使って衝突を防ぐ。
    """
    base_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = base_dir.parent / f".{base_dir.name}.lock"
    lock_file = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.seek(0)
        owner = lock_file.read().strip()
        if owner != str(os.getpid()):
            lock_file.close()
            isolated = base_dir / f"session_{os.getpid()}_{uuid.uuid4().hex[:6]}"
            isolated.mkdir(parents=True, exist_ok=True)
            return isolated, None

    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(str(os.getpid()))
    lock_file.flush()
    # 作業ファイルは起動のたびに消す。個人の映った動画を溜め込まないため
    shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir, lock_file


def _extract_hostname(host_header: str) -> str:
    value = host_header.strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        return value[: end + 1] if end != -1 else value
    return value.split(":", 1)[0]


async def _receive_stream(request: Request, path: Path, limit: int) -> None:
    size = 0
    try:
        with path.open("wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, "ファイルが大きすぎます。")
                file.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    if size == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "ファイルが空です。")


def _encode_image(ext: str, image: np.ndarray, params: list[int] | None = None) -> bytes:
    ok, encoded = cv2.imencode(ext, image, params or [])
    if not ok:
        raise HTTPException(500, "画像を生成できませんでした。")
    return encoded.tobytes()


class MaskingService:
    """動画・スキャンキャッシュ・バックグラウンドジョブの状態と実行ライフサイクルを管理する。"""

    def __init__(
        self,
        work_dir: Path,
        detector_factory: Callable[[], Detector],
        verifier_factory: Callable[[], Verifier],
    ) -> None:
        self.work_dir = work_dir
        self._detector_factory = detector_factory
        self._verifier_factory = verifier_factory
        self.videos: dict[str, Video] = {}
        self.jobs: dict[str, Job] = {}
        # 重い処理を同時に走らせると互いに遅くなるだけなので 1 本ずつ処理する
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self._thread_local = threading.local()

    def get_detector(self) -> Detector:
        if not hasattr(self._thread_local, "detector"):
            self._thread_local.detector = self._detector_factory()
        return self._thread_local.detector

    def get_verifier(self) -> Verifier:
        if not hasattr(self._thread_local, "verifier"):
            self._thread_local.verifier = self._verifier_factory()
        return self._thread_local.verifier

    def get_video(self, video_id: str) -> Video:
        if not _ID_PATTERN.match(video_id) or video_id not in self.videos:
            raise HTTPException(404, "動画が見つかりません。アップロードし直してください。")
        return self.videos[video_id]

    def get_job(self, job_id: str) -> Job:
        if not _ID_PATTERN.match(job_id) or job_id not in self.jobs:
            raise HTTPException(404, "処理が見つかりません。")
        return self.jobs[job_id]

    def register_video(self, video_id: str, path: Path, name: str, info: VideoInfo) -> Video:
        video = Video(path, Path(name).name or "video.mp4", info)
        self.videos[video_id] = video
        return video

    def delete_video(self, video_id: str) -> None:
        video = self.get_video(video_id)
        with self._lock:
            related_jobs = [j for j in self.jobs.values() if j.video_id == video_id]
        for job in related_jobs:
            job.cancel.set()
            if job.output is not None:
                job.output.unlink(missing_ok=True)
        video.path.unlink(missing_ok=True)
        self.videos.pop(video_id, None)

    def ensure_scanned(
        self,
        video: Video,
        cancel: threading.Event,
        on_progress: Callable[[float], None],
    ) -> VideoScan:
        if video.scan is not None:
            return video.scan
        scanned = scan_video(
            video.path,
            info=video.info,
            detector=self.get_detector(),
            progress=on_progress,
            cancel=cancel,
            keep_thumbnails=True,
        )
        with video.lock:
            if video.scan is None:
                video.scan = scanned
            return video.scan

    def ensure_analyzed(
        self,
        video: Video,
        sensitivity: str,
        progress: Callable[[float], None] | None = None,
    ) -> AnalyzedVideo:
        assert video.scan is not None
        with video.lock:
            existing = video.analyzed.get(sensitivity)
        if existing is not None:
            return existing
        computed = analyze_scan(
            video.scan,
            sensitivity=sensitivity,
            verifier=self.get_verifier(),
            progress=progress,
        )
        with video.lock:
            video.analyzed.setdefault(sensitivity, computed)
            return video.analyzed[sensitivity]

    def build_analysis_payload(
        self,
        video_id: str,
        video: Video,
        sensitivity: str,
        scale: float = DEFAULT_SCALE,
    ) -> dict:
        excluded = video.excluded_tracks.get(sensitivity, set())
        manual_models = list(video.manual_masks)
        if video.scan is None:
            return {
                "scanned": False,
                "sensitivity": sensitivity,
                "tracks": [],
                "timeline": {"buckets": [], "segments": []},
                "manual_masks": [m.model_dump() for m in manual_models],
            }
        analyzed = self.ensure_analyzed(video, sensitivity)
        _, boxes = compute_frame_boxes(
            video.scan,
            analyzed,
            scale=scale,
            excluded_tracks=excluded,
            manual_masks=[m.to_manual_mask() for m in manual_models],
        )
        tracks_payload = [
            {
                **summary.to_dict(),
                "excluded": summary.id in excluded,
                "thumbnail_url": f"/api/videos/{video_id}/tracks/{summary.id}.jpg?sensitivity={sensitivity}",
            }
            for summary in analyzed.summaries
        ]
        return {
            "scanned": True,
            "sensitivity": sensitivity,
            "tracks": tracks_payload,
            "timeline": timeline_summary(boxes, video.info.fps_value),
            "manual_masks": [m.model_dump() for m in manual_models],
        }

    def build_style(self, params: MaskParams, video: Video) -> MaskStyle:
        sprite = None
        if params.kind == "character":
            if params.character == CUSTOM_CHARACTER:
                if video.sprite is None:
                    raise HTTPException(400, "キャラクター画像がアップロードされていません。")
                sprite = video.sprite
            elif params.character in CHARACTER_LABELS:
                sprite = character_sprite(params.character)
            else:
                raise HTTPException(400, "未知のキャラクターです。")
        return MaskStyle(
            params.kind,
            params.strength,
            parse_hex_color(params.color),
            sprite,
            underlay=params.underlay,
        )

    def submit_job(
        self,
        video_id: str,
        *,
        kind: str,
        output: Path | None,
        cached: bool,
        worker: Callable[[Job, Callable[[str, float], None]], dict],
    ) -> str:
        """ジョブをキューに登録し、進捗更新・キャンセル・失敗時クリーンアップを共通制御する。"""
        job_id = uuid.uuid4().hex
        job = Job(video_id, output=output, kind=kind, cached=cached)
        self.jobs[job_id] = job

        def report(stage: str, fraction: float) -> None:
            with self._lock:
                job.stage, job.progress = stage, fraction

        def run() -> None:
            with self._lock:
                if job.cancel.is_set():
                    job.status, job.stage = "cancelled", "cancelled"
                    return
                job.status = "running"
                job.started_at = time.monotonic()
            try:
                result_payload = worker(job, report)
            except CancelledError:
                if job.output is not None:
                    job.output.unlink(missing_ok=True)
                with self._lock:
                    job.status, job.stage = "cancelled", "cancelled"
                return
            except Exception as exc:  # noqa: BLE001 - 失敗理由を画面に伝えるため全て受ける
                if job.output is not None:
                    job.output.unlink(missing_ok=True)
                with self._lock:
                    job.status, job.error = "error", str(exc) or type(exc).__name__
                return
            with self._lock:
                job.status, job.stage, job.progress = "done", "done", 1.0
                job.result = result_payload
            if kind == "mask":
                self._cleanup_old_outputs(video_id, keep_job_id=job_id)

        self._executor.submit(run)
        return job_id

    def cancel_job(self, job_id: str) -> dict:
        job = self.get_job(job_id)
        job.cancel.set()
        with self._lock:
            if job.status == "queued":
                job.status, job.stage = "cancelled", "cancelled"
            return job.to_dict()

    def job_dict(self, job_id: str) -> dict:
        job = self.get_job(job_id)
        with self._lock:
            return job.to_dict()

    def _cleanup_old_outputs(self, video_id: str, *, keep_job_id: str) -> None:
        with self._lock:
            stale = [
                j
                for jid, j in self.jobs.items()
                if j.video_id == video_id
                and jid != keep_job_id
                and j.output is not None
                and j.status in {"done", "error", "cancelled"}
            ]
        for old_job in stale:
            if old_job.output is not None:
                old_job.output.unlink(missing_ok=True)


def create_app(
    data_dir: Path | None = None,
    detector_factory: Callable[[], Detector] = FaceDetector,
    verifier_factory: Callable[[], Verifier] = ZoomVerifier,
    allowed_hosts: set[str] | None = None,
) -> FastAPI:
    work_dir, lock_handle = _prepare_data_dir(data_dir or PROJECT_DIR / "data")
    permitted_hosts = {h.lower() for h in (allowed_hosts or _LOCAL_HOSTS)} | _LOCAL_HOSTS
    service = MaskingService(work_dir, detector_factory, verifier_factory)

    app = FastAPI(title="Face Masking", docs_url=None, redoc_url=None)
    app.state._lock_handle = lock_handle
    app.state.service = service
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.middleware("http")
    async def local_origin_guard(request: Request, call_next):
        host = _extract_hostname(request.headers.get("host", ""))
        if host and host not in permitted_hosts:
            return JSONResponse(
                status_code=403,
                content={"detail": "ローカルホスト以外からのアクセスは拒否されました。"},
            )
        origin = request.headers.get("origin")
        if origin and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin_host = (urlparse(origin).hostname or "").lower()
            if origin_host not in permitted_hosts and f"[{origin_host}]" not in permitted_hosts:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "外部サイトからのリクエストは拒否されました。"},
                )
        return await call_next(request)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/characters")
    def list_characters() -> list[dict]:
        return [{"id": key, "label": label} for key, label in CHARACTER_LABELS.items()]

    @app.get("/api/characters/{name}.png")
    def character_image(name: str) -> Response:
        if name not in CHARACTER_LABELS:
            raise HTTPException(404, "未知のキャラクターです。")
        resized = cv2.resize(character_sprite(name), (128, 128), interpolation=cv2.INTER_AREA)
        return Response(_encode_image(".png", resized), media_type="image/png")

    @app.post("/api/videos")
    async def upload_video(request: Request, name: str = "video.mp4") -> dict:
        video_id = uuid.uuid4().hex
        path = service.work_dir / f"{video_id}.source"
        await _receive_stream(request, path, MAX_VIDEO_BYTES)
        try:
            info = await run_in_threadpool(probe, path)
        except VideoError as exc:
            path.unlink(missing_ok=True)
            raise HTTPException(400, str(exc)) from exc
        service.register_video(video_id, path, name, info)
        return {"id": video_id, "info": info.to_dict()}

    @app.delete("/api/videos/{video_id}")
    def delete_video(video_id: str) -> dict:
        service.delete_video(video_id)
        return {"deleted": video_id}

    @app.post("/api/videos/{video_id}/character")
    async def upload_character(video_id: str, request: Request) -> dict:
        video = service.get_video(video_id)
        path = service.work_dir / f"{video_id}.sprite"
        await _receive_stream(request, path, MAX_IMAGE_BYTES)
        try:
            video.sprite = sprite_from_image(path.read_bytes())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            path.unlink(missing_ok=True)
        return {"character": CUSTOM_CHARACTER}

    @app.get("/api/videos/{video_id}/character.png")
    def custom_character_image(video_id: str) -> Response:
        video = service.get_video(video_id)
        if video.sprite is None:
            raise HTTPException(404, "カスタム画像がアップロードされていません。")
        thumb = cv2.resize(video.sprite, (128, 128), interpolation=cv2.INTER_AREA)
        return Response(
            _encode_image(".png", thumb),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/videos/{video_id}/analysis")
    def get_analysis(
        video_id: str,
        sensitivity: Literal["standard", "strict"] = "standard",
        scale: Annotated[float, Query(ge=MIN_SCALE, le=MAX_SCALE)] = DEFAULT_SCALE,
    ) -> dict:
        video = service.get_video(video_id)
        return service.build_analysis_payload(video_id, video, sensitivity, scale)

    @app.put("/api/videos/{video_id}/selection")
    def update_selection(video_id: str, params: SelectionParams) -> dict:
        video = service.get_video(video_id)
        with video.lock:
            video.excluded_tracks[params.sensitivity] = {int(t) for t in params.excluded_tracks if t > 0}
            video.manual_masks = list(params.manual_masks)
        return service.build_analysis_payload(video_id, video, params.sensitivity, params.scale)

    @app.get("/api/videos/{video_id}/tracks/{track_id}.jpg")
    def get_track_thumbnail(
        video_id: str,
        track_id: int,
        sensitivity: Literal["standard", "strict"] = "standard",
    ) -> Response:
        video = service.get_video(video_id)
        if video.scan is None:
            raise HTTPException(404, "まだ顔スキャンが完了していません。")
        analyzed = service.ensure_analyzed(video, sensitivity)
        try:
            thumb = track_thumbnail(video.scan, analyzed, track_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return Response(
            _encode_image(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85]),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=300"},
        )

    @app.get("/api/videos/{video_id}/preview")
    def preview(
        video_id: str,
        params: Annotated[PreviewParams, Query()],
        t: Annotated[float, Query(ge=0)] = 0.0,
    ) -> Response:
        video = service.get_video(video_id)
        style = service.build_style(params, video)
        scan = video.scan
        analyzed = service.ensure_analyzed(video, params.sensitivity) if scan is not None else None
        excluded = video.excluded_tracks.get(params.sensitivity, set())
        manual = [m.to_manual_mask() for m in video.manual_masks]
        try:
            frame = render_preview(
                video.path,
                video.info,
                t,
                style,
                scale=params.scale,
                sensitivity=params.sensitivity,
                detector=service.get_detector(),
                verifier=service.get_verifier(),
                scan=scan,
                analyzed=analyzed,
                excluded_tracks=excluded,
                manual_masks=manual,
                show_original=params.show_original,
                show_boxes=params.show_boxes,
            )
        except (VideoError, ModelError) as exc:
            raise HTTPException(500, str(exc)) from exc
        return Response(
            _encode_image(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/videos/{video_id}/scan")
    def start_scan_job(video_id: str, params: ScanParams | None = None) -> dict:
        video = service.get_video(video_id)
        sensitivity = params.sensitivity if params else "standard"

        def worker(job: Job, report: Callable[[str, float], None]) -> dict:
            scan = service.ensure_scanned(
                video, job.cancel, lambda f: report("detect", 0.9 * f)
            )
            service.ensure_analyzed(
                video, sensitivity, lambda f: report("verify", 0.9 + 0.1 * f)
            )
            analysis = service.build_analysis_payload(video_id, video, sensitivity)
            return {"faces": len(analysis["tracks"]), "frames": scan.frame_count}

        job_id = service.submit_job(
            video_id, kind="scan", output=None, cached=video.scan is not None, worker=worker
        )
        return {"id": job_id}

    @app.post("/api/videos/{video_id}/jobs")
    def start_job(video_id: str, params: JobParams) -> dict:
        video = service.get_video(video_id)
        style = service.build_style(params, video)
        with video.lock:
            if params.excluded_tracks is not None:
                video.excluded_tracks[params.sensitivity] = {
                    int(t) for t in params.excluded_tracks if t > 0
                }
            if params.manual_masks is not None:
                video.manual_masks = list(params.manual_masks)
            excluded = set(video.excluded_tracks.get(params.sensitivity, set()))
            manual = [m.to_manual_mask() for m in video.manual_masks]
        using_cache = video.scan is not None
        output = service.work_dir / f"{uuid.uuid4().hex}.mp4"

        def worker(job: Job, report: Callable[[str, float], None]) -> dict:
            if video.scan is None:
                scan = service.ensure_scanned(
                    video, job.cancel, lambda f: report("detect", 0.55 * f)
                )
                analyzed = service.ensure_analyzed(
                    video, params.sensitivity, lambda f: report("verify", 0.55 + 0.05 * f)
                )
                render_base = 0.60
            else:
                scan = video.scan
                analyzed = service.ensure_analyzed(
                    video, params.sensitivity, lambda f: report("verify", 0.10 * f)
                )
                render_base = 0.10

            assert job.output is not None
            result = render_scanned_video(
                job.output,
                scan,
                analyzed,
                style,
                scale=params.scale,
                excluded_tracks=excluded,
                manual_masks=manual,
                progress=lambda f: report("render", render_base + (1.0 - render_base) * f),
                cancel=job.cancel,
            )
            return {
                "frames": result.frames,
                "faces": result.faces,
                "detected_faces": len(analyzed.summaries),
                "masked_frames": result.masked_frames,
                "cached": using_cache,
            }

        job_id = service.submit_job(
            video_id, kind="mask", output=output, cached=using_cache, worker=worker
        )
        return {"id": job_id}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        return service.cancel_job(job_id)

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        return service.job_dict(job_id)

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str, download: bool = False) -> FileResponse:
        job = service.get_job(job_id)
        if job.status != "done" or job.output is None or not job.output.exists():
            raise HTTPException(409, "処理がまだ完了していません。")
        video = service.videos.get(job.video_id)
        stem = Path(video.name).stem if video is not None else "video"
        return FileResponse(
            job.output,
            media_type="video/mp4",
            filename=f"{stem}_masked.mp4" if download else None,
        )

    return app
