import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_cat_meows.py"


class ExtractionSmokeTest(unittest.TestCase):
    def test_detect_and_recut(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source = root / "tones.wav"
            rate = 44100
            starts = (1.0, 3.2)
            audio = np.zeros(5 * rate, dtype=np.int16)
            t = np.arange(rate // 3) / rate
            burst = 24000 * np.hanning(t.size) * np.sin(2 * np.pi * 700 * t)
            for start in starts:
                i = round(start * rate)
                audio[i : i + t.size] = burst.astype(np.int16)
            wavfile.write(source, rate, audio)

            clips = root / "clips"
            subprocess.run([sys.executable, SCRIPT, source, "--out", clips,
                            "--sample-rate", "22050"], check=True, capture_output=True)
            with (clips / "segments.txt").open() as manifest:
                rows = list(csv.DictReader(manifest, delimiter="\t"))
            self.assertEqual(len(rows), len(starts))
            self.assertEqual(len(list(clips.glob("*.mp3"))), len(starts))
            for row, start in zip(rows, starts):
                self.assertLessEqual(float(row["start_s"]), start)
                self.assertGreaterEqual(float(row["end_s"]), start + t.size / rate)
                self.check_mp3(clips / row["file"], float(row["duration_s"]))
            self.assertGreater((clips / "spectrogram.png").stat().st_size, 0)
            try:
                from PIL import Image
            except ImportError:
                pass
            else:
                with Image.open(clips / "spectrogram_marked.png") as marked:
                    marked.verify()

            corrected = root / "corrected.tsv"
            corrected.write_text("index\tstart_s\tend_s\n01\t0.900\t1.450\n")
            recut = root / "recut"
            subprocess.run([sys.executable, SCRIPT, source, "--out", recut,
                            "--segments", corrected, "--bitrate", "0.128M",
                            "--normalize", "--no-spectrogram"], check=True, capture_output=True)
            with (recut / "segments.txt").open() as manifest:
                row, = csv.DictReader(manifest, delimiter="\t")
            self.assertEqual((row["start_s"], row["end_s"]), ("0.900", "1.450"))
            self.assertFalse(any(recut.glob("*.png")))
            self.check_mp3(recut / row["file"], 0.55, bitrate=128000)

    def check_mp3(self, path, seconds, bitrate=192000):
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_name,channels,bit_rate:format=duration", "-of", "json", path],
            check=True, capture_output=True, text=True,
        )
        info = json.loads(result.stdout)
        stream, = info["streams"]
        self.assertEqual((stream["codec_name"], stream["channels"]), ("mp3", 1))
        self.assertEqual(int(stream["bit_rate"]), bitrate)
        # MP3 encoders can add a small amount of padding.
        self.assertAlmostEqual(float(info["format"]["duration"]), seconds, delta=0.07)


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.source = self.root / "- quiet '$ audio.wav"
        with wave.open(str(self.source), "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", "none"))
            wav.writeframes(bytes(88200))
        self.table = self.root / "cuts.tsv"
        self.out = self.root / "out"

    def run_cli(self, *args, env=None):
        return subprocess.run([sys.executable, "-B", SCRIPT, *args], env=env, cwd=self.root,
                              capture_output=True, text=True, errors="replace")

    def assert_failed(self, result, message, code=1):
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_help_with_only_standard_library(self):
        result = subprocess.run([sys.executable, "-B", "-S", SCRIPT, "--help"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--segments", result.stdout)

    def test_invalid_options_have_usage_exit_code(self):
        for flag, value in (("--pad", "nan"), ("--pad", "-0.1"), ("--join-gap", "inf"),
                            ("--threshold", "-1"), ("--min-duration", "-1"),
                            ("--low-hz", "6000"), ("--high-hz", "0"),
                            ("--sample-rate", "0"), ("--sample-rate", "-1"),
                            ("--sample-rate", "100"), ("--bitrate", "0"),
                            ("--bitrate", "100k"), ("--bitrate", "invalid")):
            with self.subTest(flag=flag, value=value):
                result = self.run_cli(self.source, "--out", self.out, flag, value)
                self.assert_failed(result, "error:", code=2)
        self.assertFalse(self.out.exists())

    def test_missing_files_tools_and_silence(self):
        for source in (self.root / "missing", self.root):
            self.assert_failed(self.run_cli(source, "--out", self.out), "regular file")
        self.assert_failed(self.run_cli(self.source, "--out", self.out,
                                        "--segments", self.table), "Segment table")
        self.assert_failed(self.run_cli(self.source, "--out", self.out,
                                        env={**os.environ, "PATH": ""}), "ffmpeg")
        self.assert_failed(self.run_cli(self.source, "--out", self.out), "No segments found")
        self.table.write_bytes(b"1\t\xff")
        self.assert_failed(self.run_cli(self.source, "--out", self.out,
                                        "--segments", self.table), "UTF-8")
        self.assertFalse(self.out.exists())

    def test_literal_tilde_in_relative_paths(self):
        source = self.source.rename(self.root / "~literal audio.wav")
        self.table.write_text("0.2 0.3\n", encoding="utf-8")
        result = self.run_cli(source.name, "--out", "~clips with spaces", "--segments",
                              self.table.name, "--no-spectrogram")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "~clips with spaces" / "segments.txt").is_file())

    def test_padding_stops_at_source_end_after_resampling(self):
        samples = np.zeros(3 * 44100 + 2, dtype=np.int16)
        t = np.arange(4410) / 44100
        samples[44100:48510] = (12000 * np.sin(2 * np.pi * 700 * t)).astype(np.int16)
        wavfile.write(self.source, 44100, samples)
        result = self.run_cli(self.source, "--out", self.out, "--sample-rate", "11025",
                              "--pad", "10", "--no-spectrogram")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "segments.txt").open() as handle:
            row, = csv.DictReader(handle, delimiter="\t")
        self.assertAlmostEqual(float(row["end_s"]), len(samples) / 44100, places=8)

    def test_two_runs_cannot_mix_their_outputs(self):
        self.table.write_text("0.2 0.3\n", encoding="utf-8")
        with ThreadPoolExecutor(2) as pool:
            runs = [pool.submit(self.run_cli, self.source, "--out", self.out, "--segments",
                                self.table, "--no-spectrogram") for _ in range(2)]
            self.assertEqual(sorted(job.result().returncode for job in runs), [0, 1])
        self.assertEqual(len(list(self.out.glob("*.mp3"))), 1)
        self.assertTrue((self.out / "segments.txt").is_file())

    def test_failed_batch_can_be_retried_without_stale_files(self):
        self.out.mkdir()
        args = (self.source, "--out", self.out, "--segments", self.table, "--no-spectrogram")
        self.table.write_text("0.1 0.4\n0.5 0.500001\n", encoding="utf-8")
        self.assert_failed(self.run_cli(*args), "one output audio sample")
        self.assertEqual(list(self.out.iterdir()), [])
        self.table.write_text("0.1201 0.1204\n", encoding="utf-8")
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        table = self.out / "segments.txt"
        with table.open() as handle:
            row, = csv.DictReader(handle, delimiter="\t")
        self.assertEqual([float(row[key]) for key in ("start_s", "end_s", "duration_s")],
                         [0.1201, 0.1204, 0.0003])
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.assert_failed(self.run_cli(*args), "new or empty")
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.out.iterdir()})
        recut = self.run_cli(self.source, "--out", self.root / "again", "--segments", table,
                             "--no-spectrogram")
        self.assertEqual(recut.returncode, 0, recut.stderr)
        self.assertEqual((self.root / "again" / "segments.txt").read_bytes(), table.read_bytes())
