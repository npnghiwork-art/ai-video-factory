import shutil
import tempfile
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch, Mock
from pathlib import Path

from aivf.media import MediaError, batch, probe, render, run, segments, split, video_filter
from aivf.transcribe import render_srt, timestamp, transcribe


class UnitTests(unittest.TestCase):
    def test_segments_include_remainder(self):
        self.assertEqual(segments(65, 30), [(0, 30), (30, 30), (60, 5)])
        self.assertEqual(segments(60, 30), [(0, 30), (30, 30)])
        with self.assertRaises(ValueError):
            segments(60, 0)

    def test_filter(self):
        self.assertIn("pad=1080:1920", video_filter("vertical", "pad"))
        self.assertIn("crop=1080:1080", video_filter("square", "crop"))

    def test_srt(self):
        self.assertEqual(timestamp(3661.25), "01:01:01,250")
        self.assertEqual(render_srt([(0, 2, " Hello\nworld "), (2, 2, ""), (4, 1, "Hi")]),
                         "1\n00:00:00,000 --> 00:00:02,000\nHello world\n\n"
                         "2\n00:00:04,000 --> 00:00:05,000\nHi\n")

    def test_ai_transcription_mock(self):
        from aivf.media import MediaInfo
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp4"
            source.write_bytes(b"synthetic placeholder")
            destination = root / "result.srt"
            mock_create = Mock(return_value=SimpleNamespace(text="Xin chào"))
            mock_client = SimpleNamespace(audio=SimpleNamespace(
                transcriptions=SimpleNamespace(create=mock_create)))
            fake_module = SimpleNamespace(OpenAI=lambda: mock_client)
            def make_audio(args):
                Path(args[-1]).write_bytes(b"fake wav")
            with patch.dict(sys.modules, {"openai": fake_module}), \
                 patch.dict("os.environ", {"OPENAI_API_KEY": "synthetic-test-value"}), \
                 patch("aivf.transcribe.probe", return_value=MediaInfo(5, 100, 100, True)), \
                 patch("aivf.transcribe.run", side_effect=make_audio):
                transcribe(source, destination, chunk_seconds=3, allow_upload=True)
            self.assertEqual(mock_create.call_count, 2)
            self.assertIn("Xin chào", destination.read_text(encoding="utf-8"))
            self.assertIn("00:00:03,000 --> 00:00:05,000", destination.read_text(encoding="utf-8"))

    def test_ai_requires_consent(self):
        with self.assertRaisesRegex(MediaError, "allow-upload"):
            transcribe(Path("dummy.mp4"), Path("dummy.srt"))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.input = self.root / "source"
        self.input.mkdir()
        self.source = self.input / "demo.mp4"
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             "testsrc2=size=160x90:rate=10", "-t", "1.2", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", str(self.source)])

    def test_render_resolution_and_no_overwrite(self):
        target = self.root / "out.mp4"
        render(self.source, target, preset="square")
        info = probe(target)
        self.assertEqual((info.width, info.height), (1080, 1080))
        self.assertFalse(info.has_audio)
        with self.assertRaisesRegex(MediaError, "already exists"):
            render(self.source, target)

    def test_batch_and_split(self):
        outputs = batch(self.input, self.root / "batch", preset="landscape")
        self.assertEqual(len(outputs), 1)
        self.assertEqual(probe(outputs[0]).width, 1920)
        clips = split(self.source, self.root / "clips", .7, preset="vertical")
        self.assertEqual(len(clips), 2)
        self.assertEqual(probe(clips[0]).height, 1920)
        self.assertLess(probe(clips[1]).duration, .7)

    def test_existing_subtitle(self):
        filters = run(["ffmpeg", "-hide_banner", "-filters"])
        if " subtitles " not in filters:
            self.skipTest("libass filter unavailable")
        srt = self.root / "captions.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nDemo\n", encoding="utf-8")
        output = render(self.source, self.root / "captioned.mp4", subtitles=srt,
                        preset="square")
        self.assertEqual(probe(output).height, 1080)


if __name__ == "__main__":
    unittest.main()
