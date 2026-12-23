"""検出結果を時間方向につなぎ、取りこぼしを埋めてマスク領域を決める。

動画全体の検出結果が揃ってから処理するため、検出が途切れたフレームを
前後の検出から補間でき、検出の前後にもマスクを延ばせる。
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """左上座標と大きさで表した顔候補。"""

    x: float
    y: float
    w: float
    h: float
    score: float

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def size(self) -> float:
        return max(self.w, self.h)


@dataclass(frozen=True)
class Box:
    """中心座標と大きさで表したマスク領域。"""

    cx: float
    cy: float
    w: float
    h: float


@dataclass(frozen=True)
class ManualMask:
    """ユーザーが時刻範囲と位置を指定して追加するスポットマスク。"""

    start_time: float
    end_time: float
    cx: float
    cy: float
    w: float
    h: float

    def active_at(self, seconds: float) -> bool:
        lo, hi = min(self.start_time, self.end_time), max(self.start_time, self.end_time)
        return lo - 1e-6 <= seconds <= hi + 1e-6

    def to_box(self) -> Box:
        return Box(cx=float(self.cx), cy=float(self.cy), w=float(self.w), h=float(self.h))


@dataclass(frozen=True)
class TrackingConfig:
    # この値以上の検出を一度でも含む軌跡だけを顔として採用する
    start_score: float = 0.6
    # 低スコアだけの軌跡でも、この回数以上検出されたら採用する（0 で無効）
    weak_track_length: int = 0
    # 検出が途切れても同じ顔として待つフレーム数
    max_gap: int = 20
    # 軌跡の前後にマスクを延ばすフレーム数
    hold: int = 8
    # 確信度の低い軌跡は拡大再検出で確かめる。そのとき顔と認める最低スコア
    min_zoom_score: float = 0.7
    # 長く続く軌跡に限って認める、より低い再検出スコア（None で無効）。
    # 再検出スコアが低い候補のうち、ぼけた顔は同じ場所に映り続けるが、
    # 動く手やシャツのしわなどの誤検出は数フレームで消える
    persistent_zoom_score: float | None = None
    persistent_length: int = 30
    # マスクの動きをならす強さ（フレーム数）。検出枠は毎フレーム数ピクセルずつ
    # ぶれるので、そのまま使うとマスクが小刻みに震えて見える
    smoothing: int = 3

    @classmethod
    def for_video(cls, fps: float, sensitivity: str = "standard") -> TrackingConfig:
        presets = {
            # 値はサンプル動画での実測から決めた。再検出スコアが 0.5 を下回る候補には
            # 画面全体や上半身を囲む巨大な誤検出が含まれるので、厳格でもそこまでは下げない
            "standard": {"start_score": 0.6, "weak_track_length": 0},
            "strict": {"start_score": 0.45, "weak_track_length": 5, "persistent_zoom_score": 0.5},
        }
        if sensitivity not in presets:
            raise ValueError(f"未知の検出感度です: {sensitivity}")
        return cls(
            max_gap=max(1, round(fps * 0.7)),
            hold=max(1, round(fps * 0.25)),
            persistent_length=max(1, round(fps)),
            smoothing=max(1, round(fps * 0.1)),
            **presets[sensitivity],
        )

    def zoom_score_needed(self, track: Track) -> float:
        """この軌跡を顔と認めるのに必要な、拡大再検出のスコア。"""
        if self.persistent_zoom_score is not None and len(track) >= self.persistent_length:
            return self.persistent_zoom_score
        return self.min_zoom_score


Track = dict[int, Detection]

# 1 フレームで顔の大きさの何倍まで動いても同じ顔とみなすか
_GATE_PER_FRAME = 1.0
_GATE_GROWTH_PER_GAP = 0.25
# 検出が途切れた後でも、これ以上離れた検出は別物とみなす（顔の大きさの倍数）。
# 離れた誤検出とつながると、その間を補間したマスクが画面を横切ってしまう
_MAX_GATE = 2.0
# 同じ顔の検出枠は、ぶれても 1.4 倍程度しか変わらない（サンプル動画での実測）。
# これより違う検出をつなぐと、誤検出の大きな枠に引かれてマスクが膨らむ
_MAX_SIZE_RATIO = 1.5
# 低スコアの検出は誤検出が多いので、軌跡の位置・大きさとよく合うものだけ付け足す
_WEAK_GATE = 1.0
_WEAK_SIZE_RATIO = 1.3
# 検出枠は額〜顎しか含まない。髪型でも人は見分けられるので、頭頂まで覆うよう
# 上側にだけ、顔の高さのこの割合ぶんマスクを足す
_HAIR_MARGIN = 0.3
# 2 つのマスクが、小さい方の面積のこの割合以上重なったら 1 つにまとめる
_MERGE_OVERLAP = 0.3


def build_tracks(
    frames: Sequence[Sequence[Detection]],
    config: TrackingConfig,
    cuts: Sequence[int] = (),
) -> list[Track]:
    """フレームごとの検出を、同じ顔ごとの軌跡にまとめる。

    cuts は新しい場面が始まるフレーム番号。軌跡は場面をまたがない。

    軌跡の骨格は確信度の高い検出だけで作る。低スコアの検出を同列につなぐと、
    場面がクロスフェードする間などに出る誤検出を伝って軌跡が顔から離れ、
    巨大なマスクや、同じ顔への二重のマスクになる。
    """
    strong = [[d for d in dets if d.score >= config.start_score] for dets in frames]
    weak = [[d for d in dets if d.score < config.start_score] for dets in frames]
    bounds = _scene_bounds(cuts, len(frames))

    tracks = _link(strong, config.max_gap, bounds)
    leftover = _attach_weak(tracks, weak, config.max_gap, bounds)
    if config.weak_track_length > 0:
        tracks += [
            track
            for track in _link(leftover, config.max_gap, bounds)
            if len(track) >= config.weak_track_length
        ]
    return tracks


def _scene_bounds(cuts: Sequence[int], frame_count: int) -> list[int]:
    return [0, *sorted(cuts), frame_count]


def _scene_of(bounds: Sequence[int], frame: int) -> tuple[int, int]:
    """frame を含む場面の、最初のフレームと最後のフレーム。"""
    scene = bisect.bisect_right(bounds, frame) - 1
    return bounds[scene], bounds[scene + 1] - 1


def _link(
    frames: Sequence[Sequence[Detection]], max_gap: int, bounds: Sequence[int]
) -> list[Track]:
    finished: list[Track] = []
    active: list[Track] = []
    last_frame: dict[int, int] = {}
    cut_frames = set(bounds)

    for index, detections in enumerate(frames):
        still_active = []
        for track in active:
            if index in cut_frames or index - last_frame[id(track)] > max_gap:
                finished.append(track)
            else:
                still_active.append(track)
        active = still_active

        pairs = []
        for t, track in enumerate(active):
            last = track[last_frame[id(track)]]
            gap = index - last_frame[id(track)]
            for d, det in enumerate(detections):
                big, small = max(last.size, det.size), min(last.size, det.size)
                if small <= 0 or big / small > _MAX_SIZE_RATIO:
                    continue
                reach = big * min(_MAX_GATE, _GATE_PER_FRAME + _GATE_GROWTH_PER_GAP * (gap - 1))
                distance = _distance(last.center, det.center) / reach
                if distance < 1.0:
                    pairs.append((distance, t, d))

        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for _, t, d in sorted(pairs):
            if t in used_tracks or d in used_detections:
                continue
            used_tracks.add(t)
            used_detections.add(d)
            active[t][index] = detections[d]
            last_frame[id(active[t])] = index

        for d, det in enumerate(detections):
            if d not in used_detections:
                track = {index: det}
                active.append(track)
                last_frame[id(track)] = index

    finished.extend(active)
    return finished


def _attach_weak(
    tracks: Sequence[Track],
    weak: Sequence[Sequence[Detection]],
    max_gap: int,
    bounds: Sequence[int],
) -> list[list[Detection]]:
    """低スコアの検出を、位置と大きさが合う軌跡に付け足す。残った検出を返す。

    横を向いてスコアが落ちた顔を隠し続けるための処理。大きさは必ず確信度の高い
    検出と比べるので、低スコアの検出をいくつ伝っても軌跡が別物に化けることはない。
    """
    taken: list[set[int]] = [set() for _ in weak]

    def claim(track: Track, frame: int, center: tuple[float, float], size: float) -> bool:
        best = None
        for d, det in enumerate(weak[frame]):
            if d in taken[frame]:
                continue
            if max(size, det.size) > _WEAK_SIZE_RATIO * min(size, det.size):
                continue
            distance = _distance(center, det.center) / (size * _WEAK_GATE)
            if distance < 1.0 and (best is None or distance < best[0]):
                best = (distance, d)
        if best is None:
            return False
        taken[frame].add(best[1])
        track[frame] = weak[frame][best[1]]
        return True

    # 長い軌跡ほど本物の顔である見込みが高いので、先に選ばせる
    for track in sorted(tracks, key=len, reverse=True):
        anchors = sorted(track)
        for before, after in zip(anchors, anchors[1:]):
            for frame in range(before + 1, after):
                t = (frame - before) / (after - before)
                a, b = track[before], track[after]
                center = (a.center[0] + (b.center[0] - a.center[0]) * t,
                          a.center[1] + (b.center[1] - a.center[1]) * t)
                claim(track, frame, center, a.size + (b.size - a.size) * t)

        first_frame, last_frame = _scene_of(bounds, anchors[0])
        for anchor, step, limit in ((anchors[-1], 1, last_frame), (anchors[0], -1, first_frame)):
            # 位置は直前に付け足した検出を追うが、大きさは端の確かな検出と比べ続ける
            size, previous, frame = track[anchor].size, anchor, anchor + step
            while (limit - frame) * step >= 0 and abs(frame - previous) <= max_gap:
                if claim(track, frame, track[previous].center, size):
                    previous = frame
                frame += step

    return [
        [det for d, det in enumerate(dets) if d not in taken[frame]]
        for frame, dets in enumerate(weak)
    ]


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def mask_boxes(
    tracks: Sequence[Track],
    frame_count: int,
    config: TrackingConfig,
    scale: float,
    cuts: Sequence[int] = (),
) -> list[list[Box]]:
    """各フレームでマスクすべき領域を返す。"""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale は正の数で指定してください。")
    result: list[list[Box]] = [[] for _ in range(frame_count)]
    bounds = _scene_bounds(cuts, frame_count)
    jumped_out, jumped_in = _jump_cuts(tracks, config)
    for track in tracks:
        observed = np.array(sorted(track))
        # 前後への延長が別の場面にはみ出さないよう、場面の境界で止める
        scene_first, scene_last = _scene_of(bounds, int(observed[0]))
        first = max(scene_first, int(observed[0]) - config.hold)
        last = min(scene_last, int(observed[-1]) + config.hold)
        if id(track) in jumped_in:
            first = int(observed[0])
        if id(track) in jumped_out:
            last = int(observed[-1])
        if last < first:
            continue
        frames = np.arange(first, last + 1)

        def series(values: list[float]) -> np.ndarray:
            # np.interp は範囲外を端の値で埋めるので、前後の延長もこれで済む
            return np.interp(frames, observed, values)

        dets = [track[int(f)] for f in observed]
        seen_cx = series([d.center[0] for d in dets])
        seen_cy = series([d.center[1] for d in dets])
        cx = _smooth(seen_cx, config.smoothing)
        cy = _smooth(seen_cy, config.smoothing)

        # まずサイズを時間方向にならしてフレームごとのブレを抑える。そのうえで、
        # scale で広がったマスクからはみ出す分（位置の平滑化誤差や速い動き）だけを
        # 不足分として滑らかに足す。生のサイズや誤差を scale 前に足してから
        # rolling max で広げると、動きのたびにマスクが大きく膨らんで縮む原因になる
        raw_w = series([d.w for d in dets])
        raw_h = series([d.h for d in dets])
        base_w = _smooth(raw_w, 2 * config.smoothing)
        base_h = _smooth(raw_h, 2 * config.smoothing)
        speed_w = _smooth(np.minimum(_speed(cx), base_w), config.smoothing)
        speed_h = _smooth(np.minimum(_speed(cy), base_h), config.smoothing)
        needed_w = raw_w + 2 * np.abs(seen_cx - cx) + speed_w
        needed_h = raw_h + 2 * np.abs(seen_cy - cy) + speed_h
        extra_w = _smooth_envelope(np.maximum(0.0, needed_w - base_w * scale), 2 * config.smoothing)
        extra_h = _smooth_envelope(np.maximum(0.0, needed_h - base_h * scale), 2 * config.smoothing)
        w = base_w + extra_w / scale
        h = base_h + extra_h / scale

        for i, frame in enumerate(frames):
            result[int(frame)].append(expand(cx[i], cy[i], w[i], h[i], scale))
    return [merge_overlapping(boxes) for boxes in result]


def apply_manual_masks(
    boxes: Sequence[Sequence[Box]],
    manual_masks: Sequence[ManualMask],
    fps: float,
) -> list[list[Box]]:
    """自動追従したマスク領域に、ユーザーが指定したスポットマスクを重ねる。"""
    if not manual_masks or fps <= 0:
        return [list(frame_boxes) for frame_boxes in boxes]
    combined: list[list[Box]] = []
    for index, frame_boxes in enumerate(boxes):
        seconds = index / fps
        extra = [m.to_box() for m in manual_masks if m.active_at(seconds)]
        if extra:
            combined.append(merge_overlapping(list(frame_boxes) + extra))
        else:
            combined.append(list(frame_boxes))
    return combined


def _jump_cuts(tracks: Sequence[Track], config: TrackingConfig) -> tuple[set[int], set[int]]:
    """ジャンプカットで途切れた軌跡と、そこから始まった軌跡の id を返す。

    背景が同じまま人物だけが飛ぶカットは、画面全体の変化が小さく scenes では拾えない。
    はっきり映っていた顔が消えた次のフレームに、同じ大きさの顔が別の位置へはっきり
    現れたら、それはカットである。前後への延長をやめないと、顔のない元の位置に
    マスクが残ってしまう。

    ただし複数人が映る場面で、別の人物の軌跡がそのフレーム境界をまたいで連続して
    いるのに、横を向いた選手 A が途切れた直後に選手 B が振り向いただけのケースを
    ジャンプカットと誤認しないよう保護する。
    """
    ended: dict[int, list[Track]] = {}
    for track in tracks:
        if len(track) >= 2:
            ended.setdefault(max(track), []).append(track)
    jumped_out: set[int] = set()
    jumped_in: set[int] = set()
    for track in tracks:
        if len(track) < 2:
            continue
        start = min(track)
        ended_prev = ended.get(start - 1, [])
        if not ended_prev:
            continue
        continuing = sum(
            1
            for t in tracks
            if (start - 1) in t
            and start in t
            and min(t[start - 1].score, t[start].score) >= config.start_score
        )
        # 他の人物が途切れず映り続けている場合、単なる別人の顔向き変化の可能性が高い。
        # 両端とも正面級の確信度（0.85 以上）で、かつ継続人数が途切れた人数以下のときだけ認める
        min_required_score = 0.85 if continuing > 0 else config.start_score
        if continuing > len(ended_prev):
            continue
        new = track[start]
        for other in ended_prev:
            old = other[start - 1]
            sizes = sorted((old.size, new.size))
            if (
                min(old.score, new.score) >= min_required_score
                and sizes[0] > 0
                and sizes[1] / sizes[0] <= _MAX_SIZE_RATIO
            ):
                jumped_out.add(id(other))
                jumped_in.add(id(track))
    return jumped_out, jumped_in


def merge_overlapping(boxes: list[Box]) -> list[Box]:
    """大きく重なったマスクを、両方を覆う 1 つにまとめる。

    検出器が 1 つの顔に枠を 2 つ出すことがあり、そのまま描くと
    同じ人にキャラクターが 2 つ重なって見える。
    """
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if _overlap(merged[i], merged[j]) >= _MERGE_OVERLAP:
                    merged[i] = _union(merged[i], merged.pop(j))
                    changed = True
                    break
            if changed:
                break
    return merged


def _edges(box: Box) -> tuple[float, float, float, float]:
    return box.cx - box.w / 2, box.cy - box.h / 2, box.cx + box.w / 2, box.cy + box.h / 2


def _overlap(a: Box, b: Box) -> float:
    """重なりの面積が、小さい方のマスクの面積に占める割合。"""
    ax0, ay0, ax1, ay1 = _edges(a)
    bx0, by0, bx1, by1 = _edges(b)
    width, height = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    smaller = min(a.w * a.h, b.w * b.h)
    if width <= 0 or height <= 0 or smaller <= 0:
        return 0.0
    return width * height / smaller


def _union(a: Box, b: Box) -> Box:
    ax0, ay0, ax1, ay1 = _edges(a)
    bx0, by0, bx1, by1 = _edges(b)
    x0, y0, x1, y1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
    return Box(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, w=x1 - x0, h=y1 - y0)


def expand(cx: float, cy: float, w: float, h: float, scale: float) -> Box:
    """検出枠を、髪や輪郭まで含めた頭全体を覆うマスク領域に広げる。"""
    hair = h * _HAIR_MARGIN
    return Box(cx=float(cx), cy=float(cy - hair / 2), w=float(w * scale), h=float(h * scale + hair))


def _smooth(values: np.ndarray, sigma: int) -> np.ndarray:
    """時間方向のガウシアン平滑化。前後を均等に見るので遅れは出ない。"""
    radius = 3 * sigma
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel / kernel.sum(), mode="valid")


def _smooth_envelope(values: np.ndarray, radius: int) -> np.ndarray:
    """values を下回らない、なめらかな曲線を返す。

    単にならすと必要な大きさを下回るフレームができて顔がはみ出す。前後 radius
    フレームの最大値を取ってから、合計で radius を超えない幅の移動平均を 2 回
    かけると、どのフレームでも元の値以上のまま、伸び縮みがなめらかになる。
    """
    result = _rolling(values, radius, np.max)
    first = radius // 2
    for width in (first, radius - first):
        result = _rolling(result, width, np.mean)
    return result


def _rolling(values: np.ndarray, radius: int, reduce) -> np.ndarray:
    if radius <= 0:
        return values
    padded = np.pad(values, radius, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    return reduce(windows, axis=1)


def _speed(values: np.ndarray) -> np.ndarray:
    if len(values) < 2:
        return np.zeros_like(values)
    return np.abs(np.gradient(values))
