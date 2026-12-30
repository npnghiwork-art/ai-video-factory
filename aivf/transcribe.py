"""Explicit opt-in AI transcription using short local audio extracts."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .media import MediaError, local_input, probe, run, segments


def timestamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def render_srt(parts: list[tuple[float, float, str]]) -> str:
    cues = []
    for start, duration, text in parts:
        text = " ".join(text.split())
        if text:
            cues.append(f"{len(cues)+1}\n{timestamp(start)} --> {timestamp(start + duration)}\n{text}")
    return "\n\n".join(cues) + ("\n" if cues else "")


def transcribe(source: Path, destination: Path, *, model: str = "gpt-transcribe",
               chunk_seconds: float = 8, language: str | None = None,
               overwrite: bool = False, allow_upload: bool = False) -> Path:
    if not allow_upload:
        raise MediaError("OpenAI transcription uploads audio; pass --allow-upload to consent")
    if not os.getenv("OPENAI_API_KEY"):
        raise MediaError("Set OPENAI_API_KEY in your environment")
    if not 3 <= chunk_seconds <= 30:
        raise ValueError("Chunk length must be between 3 and 30 seconds")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise MediaError("Install the optional AI dependency: pip install '.[ai]'") from exc
    source = local_input(source)
    destination = destination.expanduser().resolve()
    if destination == source or destination.suffix.lower() not in {".srt", ".txt"}:
        raise MediaError("Choose a separate .srt or .txt output")
    if destination.exists() and not overwrite:
        raise MediaError(f"Output already exists: {destination}")
    info = probe(source)
    if not info.has_audio:
        raise MediaError("Input has no audio stream")
    client = OpenAI()
    parts = []
    with tempfile.TemporaryDirectory(prefix="aivf-audio-") as tmp:
        wav = Path(tmp) / "chunk.wav"
        for start, duration in segments(info.duration, chunk_seconds):
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                 "-ss", str(start), "-i", str(source), "-t", str(duration),
                 "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
            kwargs = {"model": model}
            if language:
                kwargs["prompt"] = f"Expected spoken language: {language}."
            with wav.open("rb") as audio:
                response = client.audio.transcriptions.create(file=audio, **kwargs)
            parts.append((start, duration, response.text))
    content = (render_srt(parts) if destination.suffix.lower() == ".srt"
               else "\n".join(t.strip() for _, _, t in parts if t.strip()) + "\n")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aivf-", dir=destination.parent) as tmp:
        temp = Path(tmp) / "result"
        temp.write_text(content, encoding="utf-8")
        if destination.exists() and not overwrite:
            raise MediaError(f"Output already exists: {destination}")
        temp.replace(destination)
    return destination
