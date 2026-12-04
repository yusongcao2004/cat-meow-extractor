import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from scripts import extract_cat_meows as extractor


class SegmentTableTest(unittest.TestCase):
    def parse(self, data):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "edited cuts.tsv"
            path.write_bytes(data)
            return extractor.parse_segments(path, 5.0)

    def test_valid_tables(self):
        for data in (
            b"\xef\xbb\xbf# cuts\r\nstart_s,end_s\r\n-1,.5\r\n.25,8\r\n",
            b"-1 .5\n.25 8\n",
            b"index\tstart_s\tend_s\tduration_s\tfile\n"
            b"01\t-1\t.5\t1.5\tclip one.mp3\n02\t.25\t8\t7.75\tclip two.mp3\n",
        ):
            with self.subTest(data=data):
                rows = self.parse(data)
                self.assertEqual([(a, b) for a, b, _ in rows], [(0, .5), (.25, 5)])

    def test_invalid_row_cannot_turn_into_another_cut(self):
        for data in (
            b"index start_s end_s\n01 3 2",
            b"index start_s end_s\n01 2",
            b"index,start_s,end_s,duration_s\n01,,2,3",
            b"index start_s end_s\none 2 3",
            b"1 2\n3 error",
            b"1 2\n3 inf",
            b"1 2\nnan 4",
            b"1 2\n6 7",
            b"1 2\n2 2",
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "line 2"):
                self.parse(data)

    def test_empty_and_misencoded_tables(self):
        for data in (b"", b"# cuts\nstart_s end_s\n"):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "no intervals"):
                self.parse(data)
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            self.parse(b"1 \xff")


class DetectorEdgeTest(unittest.TestCase):
    def detect(self, size, threshold=0.9, join_gap=0):
        return extractor.detect_segments(
            np.zeros(size, dtype=np.float32), 44100, threshold, 0, join_gap, 0, 100, 5000
        )

    def test_less_than_two_analysis_frames(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for size in (0, 1, 1536, 2047, 2559):
                with self.subTest(size=size):
                    self.assertEqual(self.detect(size), [])

    def test_smoothing_short_recording_keeps_only_real_frames(self):
        # Two complete frames, shorter than the usual nine-frame smoothing window.
        with patch.object(ndimage, "median_filter", wraps=ndimage.median_filter) as median, \
                patch.object(extractor, "robust_z", side_effect=np.ones_like):
            rows = self.detect(2560, join_gap=1e308)
        self.assertEqual(median.call_args.kwargs["size"], (1, 3))
        self.assertEqual(len(rows), 1)
        start, end, center = rows[0]
        self.assertLessEqual(0, start)
        self.assertLessEqual(end, 2560 / 44100)
        self.assertLess(start, center)
        self.assertLess(center, end)

    def test_zero_padding_and_join_gap_keep_separate_single_frames(self):
        def peaks(score):
            values = np.zeros_like(score)
            values[[4, 9]] = 1
            return values

        with patch.object(extractor, "robust_z", side_effect=peaks):
            rows = self.detect(16000)
        self.assertEqual(len(rows), 2)
        for start, end, center in rows:
            self.assertLess(start, center)
            self.assertLess(center, end)
        self.assertLess(rows[0][1], rows[1][0])
