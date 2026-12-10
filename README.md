# Cat Meow Extractor

English · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md)

I use this script to find possible meows in a recording and save each one as a mono MP3. It detects changes in the sound and adds a little time before and after each candidate. I listen to the clips and adjust their start and end times when needed.

## Requirements

I tested the script with Python 3.9, NumPy, SciPy and FFmpeg 8.1.1. I keep `ffmpeg` with MP3 encoding support on my PATH and use `ffprobe` for the tests. Automatic detection uses NumPy and SciPy. Pillow is optional. It adds numbered clip boundaries to the spectrogram.

## Try it on a short tone

I run these commands in order from the repository directory, in a shell where `python3` has the packages above. The first command makes a three-second WAV with a tone from 1.0 to 1.4 seconds.

```sh
ffmpeg -hide_banner -loglevel error -f lavfi -i "sine=frequency=700:duration=0.4" -af "adelay=1000,apad=whole_dur=3" example.wav
python3 scripts/extract_cat_meows.py example.wav --out clips
```

I find the clip in `clips/` and its times in `clips/segments.txt`. The folder also contains `spectrogram.png` and, with Pillow, `spectrogram_marked.png`. I use `--no-spectrogram` to skip both images.

To cut the same recording by hand, I write the start and end in seconds, one interval per line. This example keeps some silence on either side of the tone.

```sh
printf '0.90\t1.45\n' > corrected.tsv
python3 scripts/extract_cat_meows.py example.wav --segments corrected.tsv --out corrected-clips
```

For my own recordings I replace `example.wav` with a local audio or video file. I choose a new or empty output directory each time. I measure times from the beginning of the first audio track. I can also edit the `start_s` and `end_s` columns in a UTF-8 copy of the generated table and pass it to `--segments`. Manual intervals may overlap. The script clips them to the recording and reports a bad row before publishing any clips.

## Detection limits

At the default settings the script looks for changes between 100 and 5000 Hz. It can pick up speech or music, miss quiet calls or join nearby calls. I use `--threshold` to adjust sensitivity and `--pad` to adjust the extra time at each end. I have no measured accuracy on labeled cat recordings.

I leave temporary disk space beside the output directory for the decoded audio. Each temporary WAV must fit in less than 4 GiB, about 13.5 hours at the default sample rate. The detector also holds its spectrogram in memory. I treat the table times as cut positions. MP3 playback can include a little encoder padding on very short clips.

## Offline checks

```sh
python3 scripts/extract_cat_meows.py --help
python3 -m unittest discover -s tests -v
```

The tests make their own audio and check the exported clips. I keep the Codex skill instructions in `SKILL.md` and its display settings in `agents/openai.yaml`.
