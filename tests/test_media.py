import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.io import wavfile

from scripts import extract_cat_meows as extractor


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", *args])


def read_mp3(path):
    samples = ffmpeg("-i", path, "-f", "s16le", "pipe:1")
    return np.frombuffer(samples, dtype="<i2")


class MediaTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.source = self.root / "tone.wav"
        rate = 44100
        samples = np.sin(2 * np.pi * 700 * np.arange(rate) / rate)
        wavfile.write(self.source, rate, (12000 * samples).astype(np.int16))

    def test_delayed_first_track_and_private_metadata(self):
        movie = self.root / "two tracks.mov"
        ffmpeg("-itsoffset", "0.7", "-i", self.source, "-f", "lavfi", "-i",
               "anullsrc=r=44100:cl=stereo:d=3", "-f", "lavfi", "-i",
               "color=s=16x16:r=1:d=4", "-map", "2:v", "-map", "0:a", "-map", "1:a",
               "-disposition:a:0", "0", "-disposition:a:1", "default",
               "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-metadata", "artist=private-fixture", movie)

        decoded = self.root / "decoded.wav"
        extractor.extract_wav(movie, decoded, 44100)
        self.assertAlmostEqual(extractor.media_duration(decoded), 1.0)
        table = self.root / "times.tsv"
        table.write_text("0.1 0.3\n", encoding="utf-8")
        out = self.root / "clips"
        subprocess.run([sys.executable, "-B", extractor.__file__, movie, "--out",
                        out, "--segments", table, "--no-spectrogram"], check=True,
                       capture_output=True)
        clip, = out.glob("*.mp3")
        audio = read_mp3(clip)
        self.assertAlmostEqual(len(audio), 8820, delta=1)
        self.assertGreater(np.abs(audio).max(), 5000)
        tags = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                        "format_tags:stream_tags", "-of", "json", clip])
        self.assertNotIn(b"private-fixture", tags)

    def test_literal_percent_in_spectrogram_path_without_pillow(self):
        parent = self.root / "sound %02d ' 停"
        parent.mkdir()
        table = self.root / "times.tsv"
        table.write_text("0.1 0.3\n", encoding="utf-8")
        clips = parent / "clips"
        argv = [extractor.__file__, str(self.source), "--out", str(clips),
                "--segments", str(table)]
        output = io.StringIO()
        with mock.patch.dict(sys.modules, {"PIL": None}), mock.patch.object(sys, "argv", argv):
            with contextlib.redirect_stdout(output):
                self.assertEqual(extractor.main(), 0)
        self.assertTrue((clips / "spectrogram.png").is_file())
        self.assertIn(str(clips / "spectrogram.png"), output.getvalue())
        self.assertNotIn("spectrogram_marked.png", output.getvalue())

    def test_short_clip_is_not_extended(self):
        dest = self.root / "short.mp3"
        start, end = 0.12345, 0.12727
        extractor.export_mp3(self.source, dest, start, end, "192k", False)
        self.assertAlmostEqual(len(read_mp3(dest)), (end - start) * 44100, delta=1)
        with self.assertRaisesRegex(ValueError, "one output audio sample"):
            extractor.export_mp3(self.source, dest, 0.1, 0.100001, "192k", False)
        extractor.export_mp3(self.source, dest, 0.1, 0.1 + 1 / 44100, "192k", False)
        # An MP3 decoder can return padding for clips this short.
        self.assertGreaterEqual(len(read_mp3(dest)), 1)
        with self.assertRaisesRegex(ValueError, "ffmpeg failed"):
            extractor.export_mp3(self.source, dest, 2.0, 3.0, "192k", True)

    def test_subprocess_diagnostic_handles_non_utf8(self):
        with self.assertRaisesRegex(ValueError, "failed: invalid"):
            extractor.run([sys.executable, "-c",
                           r"import sys; sys.stderr.buffer.write(b'invalid \xff'); sys.exit(1)"])

    def test_truncated_audio_is_rejected(self):
        self.source.write_bytes(self.source.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "ffmpeg failed"):
            extractor.extract_wav(self.source, self.root / "decoded.wav", 44100)

    def test_decoded_wav_size_limit(self):
        with mock.patch.object(extractor, "MAX_WAV_BYTES", 4096):
            with self.assertRaisesRegex(ValueError, "smaller than 4 GiB"):
                extractor.extract_wav(self.source, self.root / "decoded.wav", 44100)

    def test_video_only_and_empty_audio(self):
        source = self.root / "video.mov"
        ffmpeg("-f", "lavfi", "-i", "color=s=16x16:r=1:d=1", "-c:v", "mpeg4", source)
        empty = self.root / "empty.wav"
        wavfile.write(empty, 44100, np.empty(0, dtype=np.int16))
        for path in (source, empty):
            with self.subTest(path=path):
                result = subprocess.run([sys.executable, "-B", extractor.__file__, path,
                                         "--out", self.root / "clips"], capture_output=True)
                self.assertEqual(result.returncode, 1)
                self.assertNotIn(b"Traceback", result.stderr)
                self.assertFalse((self.root / "clips").exists())
