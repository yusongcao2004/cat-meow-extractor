---
name: cat-meow-extractor
description: Detect possible cat meows in local audio or video, export MP3 clips with padding and recut them from an edited table of times.
---

# Cat Meow Extractor

1. Use Python 3 with NumPy and SciPy. Make sure both `ffmpeg` with MP3 encoding support and `ffprobe` are on PATH. Install Pillow if numbered spectrogram overlays are needed.
2. Run the bundled `scripts/extract_cat_meows.py` with the source file as its first argument and a fresh output directory after `--out`. Quote paths that contain spaces. Times are in seconds from the beginning of the first audio track.
3. Read `segments.txt` and listen to the clips. When spectrograms are enabled, check `spectrogram_marked.png` with Pillow or `spectrogram.png` otherwise. Speech or background noise may trigger detections. Check quiet calls and the tails of nearby calls by ear.
4. To change the cuts, edit the `start_s` and `end_s` columns in a copy of the table. To supply new intervals, use two numeric columns separated by spaces, tabs or commas. Intervals may overlap.
5. Rerun the same script on the source with `--segments` followed by the edited table and `--out` followed by a fresh directory. Check the resulting clips against the table.

Use `--threshold` to change sensitivity, `--pad` for extra time at each end and `--join-gap` to adjust how close detections can be before merging. See `--help` for the other options.
