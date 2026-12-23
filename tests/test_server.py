from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from facemask.server import create_app
from facemask.tracking import Detection
from facemask.video import probe

from .conftest import FACE, VIDEO_SIZE, FixedDetector


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "data", detector_factory=FixedDetector))


@pytest.fixture
def video_id(client: TestClient, sample_video: Path) -> str:
    response = client.post("/api/videos?name=match.mp4", content=sample_video.read_bytes())
    assert response.status_code == 200
    return response.json()["id"]


def wait_for(client: TestClient, job_id: str) -> dict:
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("処理が終わりませんでした")


def decode(content: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)


def test_index_page_is_served(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "Face Masking" in response.text
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_upload_reports_video_info(client: TestClient, sample_video: Path):
    response = client.post("/api/videos?name=match.mp4", content=sample_video.read_bytes())
    info = response.json()["info"]
    assert (info["width"], info["height"]) == VIDEO_SIZE
    assert info["fps"] == pytest.approx(30)


def test_upload_rejects_non_video(client: TestClient, tmp_path: Path):
    response = client.post("/api/videos?name=notes.mp4", content=b"just some text")
    assert response.status_code == 400
    assert list((tmp_path / "data").iterdir()) == []


def test_upload_rejects_empty_body(client: TestClient):
    assert client.post("/api/videos", content=b"").status_code == 400


def test_preview_returns_masked_frame(client: TestClient, video_id: str):
    response = client.get(
        f"/api/videos/{video_id}/preview", params={"kind": "solid", "color": "#ff0000", "t": 0.2}
    )
    assert response.status_code == 200
    image = decode(response.content)
    cx, cy = (round(v) for v in FACE.center)
    blue, green, red = (int(v) for v in image[cy, cx])
    assert red > 200 and blue < 60 and green < 60


@pytest.mark.parametrize(
    "params",
    [{"kind": "sticker"}, {"strength": 9}, {"scale": 10}, {"color": "red"},
     {"kind": "character", "character": "dragon"}, {"kind": "character", "character": "custom"}],
)
def test_preview_rejects_invalid_settings(client: TestClient, video_id: str, params: dict):
    response = client.get(f"/api/videos/{video_id}/preview", params=params)
    assert response.status_code in (400, 422)


@pytest.mark.parametrize("bad_id", ["nope", "..%2F..%2Fetc", "0" * 32])
def test_unknown_ids_are_not_found(client: TestClient, bad_id: str):
    assert client.get(f"/api/videos/{bad_id}/preview").status_code == 404
    assert client.get(f"/api/jobs/{bad_id}").status_code == 404
    assert client.post(f"/api/videos/{bad_id}/jobs", json={}).status_code == 404


def test_job_produces_downloadable_masked_video(client: TestClient, video_id: str, tmp_path: Path):
    job_id = client.post(f"/api/videos/{video_id}/jobs", json={"kind": "mosaic"}).json()["id"]
    job = wait_for(client, job_id)
    assert job["status"] == "done", job["error"]
    assert job["result"]["faces"] == 1

    response = client.get(f"/api/jobs/{job_id}/result", params={"download": True})
    assert response.status_code == 200
    assert "match_masked.mp4" in response.headers["content-disposition"]
    saved = tmp_path / "saved.mp4"
    saved.write_bytes(response.content)
    info = probe(saved)
    assert (info.width, info.height) == VIDEO_SIZE


def test_job_rejects_invalid_settings(client: TestClient, video_id: str):
    response = client.post(f"/api/videos/{video_id}/jobs", json={"sensitivity": "paranoid"})
    assert response.status_code == 422


def test_custom_character_can_be_uploaded_and_used(client: TestClient, video_id: str):
    ok, png = cv2.imencode(".png", np.full((64, 64, 3), (0, 255, 0), np.uint8))
    assert ok
    assert client.post(f"/api/videos/{video_id}/character", content=png.tobytes()).status_code == 200

    response = client.get(
        f"/api/videos/{video_id}/preview", params={"kind": "character", "character": "custom"}
    )
    cx, cy = (round(v) for v in FACE.center)
    blue, green, red = (int(v) for v in decode(response.content)[cy, cx])
    assert green > 200 and blue < 60 and red < 60


def test_custom_character_rejects_non_image(client: TestClient, video_id: str):
    response = client.post(f"/api/videos/{video_id}/character", content=b"not an image")
    assert response.status_code == 400


def test_builtin_character_images_are_served(client: TestClient):
    characters = client.get("/api/characters").json()
    assert characters
    for character in characters:
        response = client.get(f"/api/characters/{character['id']}.png")
        assert response.status_code == 200
        assert decode(response.content) is not None
    assert client.get("/api/characters/dragon.png").status_code == 404


def test_working_files_are_cleared_on_startup(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "leftover.mp4").write_bytes(b"old")
    create_app(data, detector_factory=FixedDetector)
    assert list(data.iterdir()) == []


class TwoPersonDetector:
    """左右に 2 人の顔を報告する検出器。人物ごとの ON/OFF 選択テスト用。"""

    left = Detection(x=40, y=60, w=40, h=50, score=0.95)
    right = Detection(x=220, y=60, w=40, h=50, score=0.92)
    detect_calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        TwoPersonDetector.detect_calls += 1
        return [self.left, self.right]


def test_second_job_uses_detection_cache_and_allows_excluding_a_person(
    sample_video: Path, tmp_path: Path
):
    TwoPersonDetector.detect_calls = 0
    client = TestClient(create_app(tmp_path / "data", detector_factory=TwoPersonDetector))
    vid = client.post("/api/videos?name=doubles.mp4", content=sample_video.read_bytes()).json()["id"]

    # 1 回目のジョブでスキャン結果がキャッシュされる
    job1_id = client.post(
        f"/api/videos/{vid}/jobs", json={"kind": "solid", "color": "#ff0000"}
    ).json()["id"]
    job1 = wait_for(client, job1_id)
    assert job1["status"] == "done"
    assert job1["result"]["faces"] == 2
    assert job1["result"]["cached"] is False
    calls_after_first = TwoPersonDetector.detect_calls
    assert calls_after_first > 0

    # 分析エンドポイントと人物サムネイルが取得できる
    analysis = client.get(f"/api/videos/{vid}/analysis").json()
    assert analysis["scanned"] is True
    assert len(analysis["tracks"]) == 2
    assert analysis["timeline"]["buckets"]
    thumb = client.get(analysis["tracks"][0]["thumbnail_url"])
    assert thumb.status_code == 200
    assert decode(thumb.content) is not None

    # 人物 #1（左の選手）を除外して 2 回目のジョブを実行すると、再検出ゼロで右の選手だけマスクされる
    sel = client.put(
        f"/api/videos/{vid}/selection",
        json={"excluded_tracks": [1], "manual_masks": [], "sensitivity": "standard"},
    )
    assert sel.status_code == 200
    assert sel.json()["tracks"][0]["excluded"] is True

    job2_id = client.post(
        f"/api/videos/{vid}/jobs", json={"kind": "solid", "color": "#0000ff"}
    ).json()["id"]
    job2 = wait_for(client, job2_id)
    assert job2["status"] == "done"
    assert job2["result"]["cached"] is True
    assert job2["result"]["faces"] == 1
    assert TwoPersonDetector.detect_calls == calls_after_first

    # プレビューでも左の選手はマスクされず、右の選手は青くマスクされる
    prev = decode(
        client.get(
            f"/api/videos/{vid}/preview",
            params={"kind": "solid", "color": "#0000ff", "t": 0.2},
        ).content
    )
    lx, ly = (round(v) for v in TwoPersonDetector.left.center)
    rx, ry = (round(v) for v in TwoPersonDetector.right.center)
    assert prev[ry, rx, 0] > 200 and prev[ry, rx, 2] < 50  # BGR Blue
    assert not (prev[ly, lx, 0] > 200 and prev[ly, lx, 2] < 50)


def test_manual_spot_mask_and_custom_character_replacement(
    client: TestClient, video_id: str
):
    # カスタム画像をアップロードしてサムネイル取得後、別の色（赤）の画像に差し替えられる
    _, green_png = cv2.imencode(".png", np.full((64, 64, 3), (0, 255, 0), np.uint8))
    assert client.post(f"/api/videos/{video_id}/character", content=green_png.tobytes()).status_code == 200
    assert client.get(f"/api/videos/{video_id}/character.png").status_code == 200

    _, red_png = cv2.imencode(".png", np.full((64, 64, 3), (0, 0, 255), np.uint8))
    assert client.post(f"/api/videos/{video_id}/character", content=red_png.tobytes()).status_code == 200
    preview = decode(
        client.get(
            f"/api/videos/{video_id}/preview",
            params={"kind": "character", "character": "custom", "t": 0.2},
        ).content
    )
    cx, cy = (round(v) for v in FACE.center)
    assert preview[cy, cx, 2] > 200 and preview[cy, cx, 1] < 50

    # 手動スポットマスクを追加すると、顔以外の指定座標もプレビューで隠れる
    client.put(
        f"/api/videos/{video_id}/selection",
        json={
            "excluded_tracks": [],
            "manual_masks": [
                {"start_time": 0.0, "end_time": 0.8, "cx": 260, "cy": 180, "w": 40, "h": 40}
            ],
        },
    )
    manual_prev = decode(
        client.get(
            f"/api/videos/{video_id}/preview",
            params={"kind": "solid", "color": "#00ff00", "t": 0.2},
        ).content
    )
    assert manual_prev[180, 260, 1] > 200


def test_delete_video_cleans_up_files_and_scan_endpoint_works(
    client: TestClient, sample_video: Path, tmp_path: Path
):
    vid = client.post("/api/videos?name=temp.mp4", content=sample_video.read_bytes()).json()["id"]
    scan_job_id = client.post(f"/api/videos/{vid}/scan", json={"sensitivity": "standard"}).json()["id"]
    done = wait_for(client, scan_job_id)
    assert done["status"] == "done"

    assert client.delete(f"/api/videos/{vid}").status_code == 200
    assert client.get(f"/api/videos/{vid}/analysis").status_code == 404
    assert list((tmp_path / "data").iterdir()) == []


def test_cancel_endpoint_marks_job_cancelled(sample_video: Path, tmp_path: Path):
    gate = time

    class SlowDetector:
        def detect(self, frame: np.ndarray) -> list[Detection]:
            gate.sleep(0.05)
            return [FACE]

    client = TestClient(create_app(tmp_path / "data", detector_factory=SlowDetector))
    vid = client.post("/api/videos?name=slow.mp4", content=sample_video.read_bytes()).json()["id"]
    job_id = client.post(f"/api/videos/{vid}/jobs", json={"kind": "mosaic"}).json()["id"]
    time.sleep(0.08)
    cancel_res = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_res.status_code == 200
    for _ in range(100):
        status = client.get(f"/api/jobs/{job_id}").json()["status"]
        if status in ("cancelled", "done", "error"):
            break
        time.sleep(0.03)
    assert status == "cancelled"
    assert client.get(f"/api/jobs/{job_id}/result").status_code == 409


def test_non_local_host_and_cross_site_origin_are_rejected(client: TestClient, sample_video: Path):
    # DNS Rebinding 対策: 外部 Host ヘッダを拒否
    rebind = client.get("/api/characters", headers={"Host": "evil.attacker.example:8765"})
    assert rebind.status_code == 403

    # 外部サイトからの CSRF POST を拒否
    csrf = client.post(
        "/api/videos",
        content=sample_video.read_bytes(),
        headers={"Origin": "https://evil.attacker.example"},
    )
    assert csrf.status_code == 403

    # ローカル Origin は許可
    ok = client.post(
        "/api/videos",
        content=sample_video.read_bytes(),
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert ok.status_code == 200
