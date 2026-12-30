"""Command line interface."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .media import MediaError, batch, probe, render, split
from .transcribe import transcribe


def add_render_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", choices=["vertical", "square", "landscape"], default="vertical")
    parser.add_argument("--fit", choices=["pad", "crop"], default="pad",
                        help="Pad to preserve all imagery, or crop centrally to fill")
    parser.add_argument("--crf", type=int, default=23, help="H.264 quality; lower is higher quality")
    parser.add_argument("--overwrite", action="store_true")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aivf", description="Local-first creator video toolkit")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Show video metadata in JSON")
    inspect.add_argument("source", type=Path)
    single = sub.add_parser("render", help="Export a resized MP4")
    single.add_argument("source", type=Path)
    single.add_argument("destination", type=Path)
    single.add_argument("--subtitles", type=Path, help="Burn an existing UTF-8 SRT file")
    add_render_options(single)
    many = sub.add_parser("batch", help="Resize all supported files in a folder")
    many.add_argument("source", type=Path)
    many.add_argument("destination", type=Path)
    add_render_options(many)
    clips = sub.add_parser("split", help="Split a video into consecutive time-based shorts")
    clips.add_argument("source", type=Path)
    clips.add_argument("destination", type=Path)
    clips.add_argument("--seconds", type=float, default=30)
    add_render_options(clips)
    ai = sub.add_parser("transcribe", help="Generate approximate SRT or text with OpenAI")
    ai.add_argument("source", type=Path)
    ai.add_argument("destination", type=Path)
    ai.add_argument("--chunk-seconds", type=float, default=8)
    ai.add_argument("--model", default="gpt-transcribe")
    ai.add_argument("--language", help="Optional spoken language hint")
    ai.add_argument("--allow-upload", action="store_true",
                    help="Consent to uploading extracted audio to the API (costs may apply)")
    ai.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "inspect":
            print(json.dumps(asdict(probe(args.source)), indent=2))
            return 0
        if args.command == "transcribe":
            try:
                result = transcribe(args.source, args.destination, model=args.model,
                                    chunk_seconds=args.chunk_seconds,
                                    language=args.language, overwrite=args.overwrite,
                                    allow_upload=args.allow_upload)
            except Exception as exc:
                if type(exc).__module__.startswith("openai"):
                    raise MediaError(f"Transcription API failed ({type(exc).__name__}); check account, model and connectivity") from exc
                raise
            print(result)
            return 0
        options = dict(preset=args.preset, fit=args.fit, crf=args.crf, overwrite=args.overwrite)
        if args.command == "render":
            results = [render(args.source, args.destination, subtitles=args.subtitles, **options)]
        elif args.command == "batch":
            results = batch(args.source, args.destination, **options)
        else:
            results = split(args.source, args.destination, args.seconds, **options)
        for result in results:
            print(result)
        return 0
    except (MediaError, ValueError, OSError) as exc:
        print(f"aivf: {exc}", file=sys.stderr)
        return 1
