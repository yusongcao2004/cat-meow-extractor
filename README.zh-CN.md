# Cat Meow Extractor

[English](README.md) · 简体中文 · [Deutsch](README.de.md)

我用这个脚本在录音里找出可能的猫叫，并把每一段保存为单声道 MP3。它检测声音中的变化，并在每个候选片段前后各多留一点时间。我会听一遍这些片段，需要时调整它们的起止时间。

## 环境要求

我用 Python 3.9、NumPy、SciPy 和 FFmpeg 8.1.1 测试过这个脚本。我的 PATH 里有支持 MP3 编码的 `ffmpeg`，测试时用 `ffprobe`。自动检测需要 NumPy 和 SciPy。Pillow 是可选的，它会在频谱图上标出带编号的片段边界。

## 用一段短音试一试

我在仓库目录里按顺序运行这些命令，所用的 shell 里 `python3` 装好了上面的包。第一条命令生成一个三秒的 WAV，其中 1.0 到 1.4 秒有一段单音。

```sh
ffmpeg -hide_banner -loglevel error -f lavfi -i "sine=frequency=700:duration=0.4" -af "adelay=1000,apad=whole_dur=3" example.wav
python3 scripts/extract_cat_meows.py example.wav --out clips
```

片段在 `clips/` 里，时间在 `clips/segments.txt` 里。这个文件夹里还有 `spectrogram.png`，装了 Pillow 时还有 `spectrogram_marked.png`。用 `--no-spectrogram` 可以不生成这两张图。

要手动切同一段录音，我把起止时间按秒写下来，每行一个区间。这个例子在单音两侧都留了一些静音。

```sh
printf '0.90\t1.45\n' > corrected.tsv
python3 scripts/extract_cat_meows.py example.wav --segments corrected.tsv --out corrected-clips
```

处理我自己的录音时，我把 `example.wav` 换成本地的音频或视频文件。每次我都选一个新的或空的输出目录。时间从第一条音轨的开头算起。我也可以在生成的表格的 UTF-8 副本里修改 `start_s` 和 `end_s` 两列，再把它传给 `--segments`。手动区间可以重叠。脚本会把它们裁到录音范围内，并在输出任何片段之前报告有问题的行。

## 检测的局限

在默认设置下，脚本在 100 到 5000 Hz 之间查找变化。它可能把说话或音乐当成猫叫，漏掉轻声的叫声，或者把相邻的叫声合并在一起。我用 `--threshold` 调整灵敏度，用 `--pad` 调整两端额外留的时间。我没有在标注过的猫叫录音上测过准确率。

我会在输出目录旁边留出临时磁盘空间，用来存放解码后的音频。每个临时 WAV 必须小于 4 GiB，在默认采样率下约为 13.5 小时。检测器还会把频谱图放在内存里。我把表格里的时间当作切割位置。对于非常短的片段，MP3 播放时可能带一点编码器的填充。

## 离线检查

```sh
python3 scripts/extract_cat_meows.py --help
python3 -m unittest discover -s tests -v
```

测试会自己生成音频并检查导出的片段。Codex skill 的说明我放在 `SKILL.md` 里，它的显示设置放在 `agents/openai.yaml` 里。
