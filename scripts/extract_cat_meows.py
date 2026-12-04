#!/usr/bin/env python3
"""Extract likely complete cat meows from a media file into MP3 clips."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


MAX_WAV_BYTES = 1 << 32


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True,
                            encoding="utf-8", errors="replace")
    if result.returncode:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise ValueError(f"{cmd[0]} failed: {detail}")


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"Missing required command: {name}")


def local_path(path: Path) -> Path:
    try:
        path = path.expanduser()
    except RuntimeError:
        # A leading tilde can also be part of a recording's literal name.
        pass
    return path.resolve()


def media_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
    except (EOFError, wave.Error) as exc:
        raise ValueError("Could not read the decoded audio track.") from exc
    if duration <= 0:
        raise ValueError("The first audio track is empty.")
    return duration


def extract_wav(source: Path, wav_path: Path, sample_rate: int) -> None:
    run(
        [
            "ffmpeg",
            "-y",
            "-xerror",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-fs",
            str(MAX_WAV_BYTES),
            str(wav_path),
        ]
    )
    if wav_path.stat().st_size >= MAX_WAV_BYTES:
        raise ValueError(f"Decoded WAV must be smaller than 4 GiB at {sample_rate} Hz.")


def read_audio(wav_path: Path) -> tuple[int, np.ndarray]:
    import numpy as np
    from scipy.io import wavfile

    sr, audio = wavfile.read(wav_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak:
        audio /= peak
    return sr, audio


def robust_z(values: np.ndarray) -> np.ndarray:
    import numpy as np

    med = np.median(values)
    mad = np.median(np.abs(values - med)) + 1e-9
    return (values - med) / (1.4826 * mad)


def detect_segments(
    audio: np.ndarray,
    sr: int,
    threshold: float,
    pad: float,
    join_gap: float,
    min_duration: float,
    low_hz: float,
    high_hz: float,
) -> list[tuple[float, float, float]]:
    import numpy as np
    from scipy import ndimage, signal

    nperseg = 2048
    noverlap = 1536
    if len(audio) < nperseg + (nperseg - noverlap):
        return []
    freqs, times, stft = signal.stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    mag = np.abs(stft)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band):
        return []

    band_mag = mag[band]
    band_freqs = freqs[band]
    log_mag = 20 * np.log10(band_mag + 1e-6)

    hop = float(times[1] - times[0])
    bg_window = max(3, int(round(2.0 / hop)))
    if bg_window % 2 == 0:
        bg_window += 1
    bg_window = min(bg_window, 2 * len(times) - 1)

    background = ndimage.median_filter(log_mag, size=(1, bg_window), mode="nearest")
    residual = np.maximum(log_mag - background, 0)

    weights = 1 / np.sqrt(np.maximum(band_freqs, 1) / 600)
    weights = np.clip(weights, 0.35, 1.8)
    score = (residual * weights[:, None]).mean(axis=0)

    energy = np.log10((band_mag**2).sum(axis=0) + 1e-12)
    lo, hi = np.percentile(energy, [10, 95])
    energy_norm = (energy - lo) / (hi - lo + 1e-9)
    score *= 0.5 + 0.8 * np.clip(energy_norm, 0, 1)

    smooth_window = min(len(times), max(1, int(round(0.10 / hop))))
    score = np.convolve(score, np.ones(smooth_window) / smooth_window, mode="same")
    z = robust_z(score)

    active = np.where(z > threshold)[0]
    if active.size == 0:
        return []

    duration = len(audio) / sr
    join_frames = max(1, int(round(min(join_gap, duration) / hop)))
    intervals: list[tuple[int, int]] = []
    start = active[0]
    prev = active[0]
    for frame in active[1:]:
        if frame - prev <= join_frames:
            prev = frame
        else:
            intervals.append((start, prev))
            start = prev = frame
    intervals.append((start, prev))

    segments: list[tuple[float, float, float]] = []
    for start_frame, end_frame in intervals:
        start_s = max(0.0, float(times[start_frame]) - hop / 2 - pad)
        end_s = min(duration, float(times[end_frame]) + hop / 2 + pad)
        if end_s - start_s < min_duration:
            continue
        peak_frame = start_frame + int(np.argmax(z[start_frame : end_frame + 1]))
        segments.append((start_s, end_s, float(times[peak_frame])))

    return merge_segments(segments, max_gap=min(join_gap, 0.08))


def merge_segments(
    segments: list[tuple[float, float, float]], max_gap: float
) -> list[tuple[float, float, float]]:
    merged: list[list[float]] = []
    for start, end, center in sorted(segments):
        if not merged or start - merged[-1][1] > max_gap:
            merged.append([start, end, center])
        else:
            merged[-1][1] = max(merged[-1][1], end)
            if start <= center <= end:
                merged[-1][2] = center
    return [(start, end, center) for start, end, center in merged]


def parse_segments(path: Path, duration: float) -> list[tuple[float, float, float]]:
    segments: list[tuple[float, float, float]] = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: expected a UTF-8 segment table") from exc

    column_count = None
    for line_number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # Keep empty cells in a delimited table so missing times cannot shift columns.
        separator = "\t" if "\t" in raw else "," if "," in raw else None
        fields = [cell.strip() for cell in raw.split(separator)]
        if column_count is None:
            column_count = len(fields)
            headings = fields[1:3] if fields[0] == "index" else fields
            if headings in (["start_s", "end_s"], ["start", "end"]):
                continue
        location = f"{path}, line {line_number}"
        if len(fields) != column_count or len(fields) < 2:
            raise ValueError(f"{location}: unexpected number of columns")
        offset = 0
        if len(fields) > 2:
            if not fields[0].isdecimal():
                raise ValueError(f"{location}: expected an integer index")
            offset = 1
        try:
            start, end = map(float, fields[offset : offset + 2])
        except ValueError as exc:
            raise ValueError(f"{location}: expected numeric start and end times") from exc
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"{location}: times must be finite")
        start = max(0.0, min(start, duration))
        end = max(0.0, min(end, duration))
        if end <= start:
            raise ValueError(f"{location}: interval has no positive duration within the audio")
        center = start + (end - start) / 2
        segments.append((start, end, center))
    if not segments:
        raise ValueError(f"{path}: no intervals in segment table")
    return segments


def export_mp3(
    source: Path,
    out_path: Path,
    start: float,
    end: float,
    bitrate: str,
    normalize: bool,
) -> None:
    start_sample = round(start * 44100)
    sample_count = round(end * 44100) - start_sample
    if sample_count < 1:
        raise ValueError("Clip must span at least one output audio sample.")
    start = start_sample / 44100
    length = sample_count / 44100
    fade_in = min(0.02, length / 2)
    fade_out = min(0.04, length / 2)
    filters = [
        f"afade=t=in:st=0:d={fade_in:.6f}",
        f"afade=t=out:st={length - fade_out:.6f}:d={fade_out:.6f}",
    ]
    if normalize:
        filters.append("loudnorm=I=-18:TP=-1.5:LRA=11")

    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-abort_on",
            "empty_output",
            "-ss",
            f"{start:.6f}",
            "-t",
            f"{length:.6f}",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-af",
            ",".join(filters),
            "-b:a",
            bitrate,
            str(out_path),
        ]
    )


def write_manifest(out_dir: Path, rows: list[tuple[int, float, float, float, str]]) -> None:
    def seconds(value: float) -> str:
        integer, fraction = f"{value:.9f}".split(".")
        return f"{integer}.{fraction[:3]}{fraction[3:].rstrip('0')}"

    with (out_dir / "segments.txt").open("w", encoding="utf-8") as table:
        table.write("index\tstart_s\tend_s\tduration_s\tfile\n")
        for index, start, end, length, name in rows:
            times = "\t".join(seconds(value) for value in (start, end, length))
            table.write(f"{index:02d}\t{times}\t{name}\n")


def create_spectrogram(source: Path, out_dir: Path, duration: float, segments: list[tuple[float, float, float]]) -> Path:
    raw_path = out_dir / "spectrogram.png"
    marked_path = out_dir / "spectrogram_marked.png"
    run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-lavfi",
            "showspectrumpic=s=2400x900:legend=disabled:scale=log",
            "-frames:v",
            "1",
            "-update",
            "1",
            str(raw_path),
        ]
    )
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return raw_path

    image = Image.open(raw_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for index, (start, end, center) in enumerate(segments, 1):
        x1 = int(round(start / duration * (width - 1)))
        x2 = int(round(end / duration * (width - 1)))
        xc = int(round(center / duration * (width - 1)))
        color = (0, 255, 90)
        draw.rectangle([(x1, 0), (x2, height - 1)], outline=color, width=2)
        draw.line([(xc, 0), (xc, height - 1)], fill=(0, 220, 255), width=1)
        draw.rectangle([(x1 + 2, 2), (x1 + 42, 20)], fill=(0, 0, 0))
        draw.text((x1 + 4, 4), str(index), fill=(255, 255, 255))
    image.save(marked_path)
    return marked_path


def mp3_bitrate(value: str) -> str:
    scale = {"k": 1000, "K": 1000, "M": 1000000}.get(value[-1:], 1)
    bits = float(value[:-1] if scale != 1 else value) * scale
    rates = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
    if bits / 1000 not in rates:
        raise argparse.ArgumentTypeError("use an MP3 bitrate supported at 44100 Hz, such as 192k")
    return str(int(bits))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Video or audio file to process.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory.")
    parser.add_argument("--segments", type=Path, help="Optional manifest with start/end seconds.")
    parser.add_argument("--threshold", type=float, default=0.9, help="Detection threshold; lower keeps weaker calls.")
    parser.add_argument("--pad", type=float, default=0.25, help="Seconds of padding on both sides.")
    parser.add_argument("--join-gap", type=float, default=0.35, help="Merge detections separated by this gap.")
    parser.add_argument("--min-duration", type=float, default=0.35, help="Drop shorter detected intervals.")
    parser.add_argument("--low-hz", type=float, default=100.0, help="Low frequency bound for detection.")
    parser.add_argument("--high-hz", type=float, default=5000.0, help="High frequency bound for detection.")
    parser.add_argument("--bitrate", type=mp3_bitrate, default="192k", help="MP3 bitrate, e.g. 128k.")
    parser.add_argument("--sample-rate", type=int, default=44100, help="Temporary analysis sample rate.")
    parser.add_argument("--normalize", action="store_true", help="Apply one-pass loudness normalization.")
    parser.add_argument("--no-spectrogram", action="store_true", help="Skip spectrogram image generation.")
    args = parser.parse_args()
    for name in ("threshold", "pad", "join_gap", "min_duration", "low_hz", "high_hz"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not 0 < args.sample_rate <= 2147483647:
        parser.error("--sample-rate must be a positive 32-bit integer")
    if args.low_hz >= min(args.high_hz, args.sample_rate / 2):
        parser.error("--low-hz must be below --high-hz and half the analysis sample rate")
    return args


def main() -> int:
    args = parse_args()
    source = local_path(args.input)
    if not source.is_file():
        raise ValueError(f"Input is missing or is not a regular file: {source}")

    require_tool("ffmpeg")
    out_dir = local_path(args.out)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"Output directory must be new or empty: {out_dir}")

    manifest = local_path(args.segments) if args.segments else None
    if manifest is not None and not manifest.is_file():
        raise ValueError(f"Segment table is missing or is not a regular file: {manifest}")

    # Keep incomplete exports private until the entire batch can be published.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
        wav_path = Path(tmp) / "audio.wav"
        extract_wav(source, wav_path, 44100)
        duration = media_duration(wav_path)
        if manifest is not None:
            segments = parse_segments(manifest, duration)
        else:
            analysis_path = wav_path
            if args.sample_rate != 44100:
                analysis_path = Path(tmp) / "analysis.wav"
                extract_wav(source, analysis_path, args.sample_rate)
            sr, audio = read_audio(analysis_path)
            segments = detect_segments(
                audio,
                sr,
                threshold=args.threshold,
                pad=args.pad,
                join_gap=args.join_gap,
                min_duration=args.min_duration,
                low_hz=args.low_hz,
                high_hz=args.high_hz,
            )

        if not segments:
            raise ValueError("No segments found. Try lowering --threshold or provide --segments.")

        stage = Path(tmp) / "clips"
        stage.mkdir()
        rows: list[tuple[int, float, float, float, str]] = []
        digits = max(2, len(str(len(segments))))
        for index, (start, end, _center) in enumerate(segments, 1):
            end = min(end, duration)
            name = f"cat_meow_{index:0{digits}d}_{start:06.2f}-{end:06.2f}s.mp3"
            export_mp3(wav_path, stage / name, start, end, args.bitrate, args.normalize)
            rows.append((index, start, end, end - start, name))

        write_manifest(stage, rows)
        preview = None
        if not args.no_spectrogram:
            preview = create_spectrogram(wav_path, stage, duration, segments)
        if os.name == "nt" and out_dir.is_dir():
            # Windows cannot replace even an empty directory in one rename.
            out_dir.rmdir()
        stage.replace(out_dir)

    print(f"Wrote {len(rows)} MP3 files to {out_dir}")
    print(f"Manifest: {out_dir / 'segments.txt'}")
    if preview is not None:
        print(f"Spectrogram: {out_dir / preview.name}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")
