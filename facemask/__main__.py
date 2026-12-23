"""コマンドライン入口。`python -m facemask serve` / `python -m facemask mask in.mp4 out.mp4`"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

from .characters import CHARACTER_LABELS, character_sprite, sprite_from_image
from .effects import KINDS, UNDERLAYS, MaskStyle, parse_hex_color
from .models import ModelError, ensure_yunet
from .pipeline import DEFAULT_SCALE, MAX_SCALE, MIN_SCALE, process_video
from .video import VideoError


def _parse_scale(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("数値を指定してください") from exc
    if not (MIN_SCALE <= value <= MAX_SCALE):
        raise argparse.ArgumentTypeError(
            f"{MIN_SCALE}〜{MAX_SCALE} の範囲で指定してください"
        )
    return value


def _parse_color(raw: str) -> tuple[int, int, int]:
    try:
        return parse_hex_color(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .server import create_app

    ensure_yunet()
    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app = create_app(allowed_hosts={args.host})
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def _mask(args: argparse.Namespace) -> None:
    sprite = None
    if args.kind == "character":
        if args.character_image:
            sprite = sprite_from_image(args.character_image.read_bytes())
        else:
            sprite = character_sprite(args.character)
    style = MaskStyle(
        args.kind,
        args.strength,
        color=args.color,
        sprite=sprite,
        underlay=args.underlay,
    )

    def progress(stage: str, fraction: float) -> None:
        label = {"detect": "顔を検出中", "verify": "誤検出を確認中"}.get(stage, "書き出し中")
        print(f"\r{label} {fraction * 100:5.1f}%", end="", file=sys.stderr, flush=True)

    result = process_video(
        args.input, args.output, style,
        scale=args.scale, sensitivity=args.sensitivity, progress=progress,
    )
    print(file=sys.stderr)
    print(f"{args.output}: {result.faces} 個の顔を {result.masked_frames}/{result.frames} フレームでマスクしました")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="facemask", description="動画の顔をマスクします")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="Web アプリを起動する")
    # 個人の映った動画を扱うので、既定では自分の PC からしか接続できないようにする
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--no-browser", action="store_true")
    serve.set_defaults(run=_serve)

    mask = commands.add_parser("mask", help="動画ファイルを直接処理する")
    mask.add_argument("input", type=Path)
    mask.add_argument("output", type=Path)
    mask.add_argument("--kind", choices=KINDS, default="mosaic")
    mask.add_argument("--strength", type=int, choices=range(1, 6), default=3)
    mask.add_argument("--scale", type=_parse_scale, default=DEFAULT_SCALE)
    mask.add_argument("--color", type=_parse_color, default=(0, 0, 0))
    mask.add_argument("--sensitivity", choices=("standard", "strict"), default="standard")
    mask.add_argument("--character", choices=tuple(CHARACTER_LABELS), default="smile")
    mask.add_argument("--character-image", type=Path)
    mask.add_argument("--underlay", choices=UNDERLAYS, default="mosaic")
    mask.set_defaults(run=_mask)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (VideoError, ModelError, ValueError, OSError) as exc:
        sys.exit(f"エラー: {exc}")


if __name__ == "__main__":
    main()
