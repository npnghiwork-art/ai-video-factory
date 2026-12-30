"""FFmpeg helpers. Inputs are local files; no shell commands are used."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

PRESETS = {"vertical": (1080, 1920), "square": (1080, 1080), "landscape": (1920, 1080)}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    width: int
    height: int
    has_audio: bool


def run(args: list[str], cwd: Path | None = None) -> str:
    if not shutil.which(args[0]):
        raise MediaError(f"Required executable not found: {args[0]}")
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        raise MediaError(result.stderr.strip() or f"{args[0]} failed")
    return result.stdout


def local_input(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise MediaError(f"Not a local file: {path}")
    return path


def probe(path: Path) -> MediaInfo:
    path = local_input(path)
    data = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                           "-of", "json", str(path)]))
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise MediaError("Input has no video stream")
    try:
        duration = float(data["format"]["duration"])
        width, height = int(video["width"]), int(video["height"])
    except (KeyError, ValueError, TypeError) as exc:
        raise MediaError("Could not determine video dimensions or duration") from exc
    if not math.isfinite(duration) or duration <= 0 or min(width, height) <= 0:
        raise MediaError("Invalid media metadata")
    return MediaInfo(duration, width, height,
                     any(s.get("codec_type") == "audio" for s in streams))


def video_filter(preset: str, fit: str) -> str:
    if preset not in PRESETS or fit not in {"pad", "crop"}:
        raise ValueError("Invalid preset or fit mode")
    w, h = PRESETS[preset]
    if fit == "crop":
        return (f"scale={w}:{h}:force_original_aspect_ratio=increase:"
                f"force_divisible_by=2,crop={w}:{h},setsar=1")
    return (f"scale={w}:{h}:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1")


def segments(duration: float, length: float) -> list[tuple[float, float]]:
    if not all(math.isfinite(v) and v > 0 for v in (duration, length)):
        raise ValueError("Duration and segment length must be positive, finite values")
    count = math.ceil(duration / length)
    if count > 10000:
        raise ValueError("Too many segments; choose a longer segment duration")
    return [(i * length, min(length, duration - i * length)) for i in range(count)
            if duration - i * length > 1e-6]


def render(source: Path, destination: Path, *, preset: str = "vertical",
           fit: str = "pad", start: float = 0, duration: float | None = None,
           subtitles: Path | None = None, crf: int = 23, overwrite: bool = False) -> Path:
    source = local_input(source)
    destination = destination.expanduser().resolve()
    if source == destination:
        raise MediaError("Output must differ from input")
    if destination.suffix.lower() != ".mp4":
        raise MediaError("Output must have an .mp4 extension")
    if destination.exists() and not overwrite:
        raise MediaError(f"Output already exists: {destination} (use --overwrite)")
    if not 0 <= crf <= 51:
        raise ValueError("CRF must be in 0–51")
    if not math.isfinite(start) or start < 0 or (duration is not None and
            (not math.isfinite(duration) or duration <= 0)):
        raise ValueError("Invalid start or duration")
    if subtitles is not None and start:
        raise ValueError("Subtitle times must be relative to clip; burn subtitles after splitting")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aivf-", dir=destination.parent) as temp:
        work = Path(temp)
        filt = video_filter(preset, fit)
        if subtitles is not None:
            sub = local_input(subtitles)
            if sub.suffix.lower() != ".srt":
                raise MediaError("Subtitles must be an SRT file")
            shutil.copyfile(sub, work / "captions.srt")
            filt += ",subtitles=filename=captions.srt"
        output = work / "result.mp4"
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-y", "-ss", str(start), "-i", str(source)]
        if duration is not None:
            args += ["-t", str(duration)]
        args += ["-map", "0:V:0", "-map", "0:a:0?", "-vf", filt, "-c:v", "libx264",
                 "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                 "-map_metadata", "-1", "-map_chapters", "-1", str(output)]
        run(args, cwd=work)
        if destination.exists() and not overwrite:
            raise MediaError(f"Output already exists: {destination}")
        output.replace(destination)
    return destination


def batch(source_dir: Path, output_dir: Path, **options) -> list[Path]:
    src, dst = source_dir.expanduser().resolve(), output_dir.expanduser().resolve()
    if not src.is_dir():
        raise MediaError(f"Not a directory: {src}")
    if src == dst:
        raise MediaError("Input and output directories must differ")
    destinations = set()
    jobs = []
    for file in sorted(src.iterdir()):
        if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS:
            target = dst / f"{file.stem}.mp4"
            if target.name.casefold() in destinations:
                raise MediaError(f"Multiple inputs share the same output filename: {target.name}")
            destinations.add(target.name.casefold())
            jobs.append((file, target))
    if not jobs:
        raise MediaError("No supported video files found")
    if not options.get("overwrite"):
        existing = next((target for _, target in jobs if target.exists()), None)
        if existing:
            raise MediaError(f"Output already exists: {existing}")
    return [render(file, target, **options) for file, target in jobs]


def split(source: Path, output_dir: Path, length: float, **options) -> list[Path]:
    source = local_input(source)
    output_dir = output_dir.expanduser().resolve()
    clips = segments(probe(source).duration, length)
    jobs = [(start, dur, output_dir / f"{source.stem}-{i:03d}.mp4")
            for i, (start, dur) in enumerate(clips, 1)]
    if not options.get("overwrite"):
        existing = next((path for _, _, path in jobs if path.exists()), None)
        if existing:
            raise MediaError(f"Output already exists: {existing}")
    return [render(source, path, start=start, duration=dur, **options)
            for start, dur, path in jobs]
