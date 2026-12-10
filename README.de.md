# Cat Meow Extractor

[English](README.md) · [简体中文](README.zh-CN.md) · Deutsch

Ich nutze dieses Skript, um mögliche Miauer in einer Aufnahme zu finden und jeden als Mono-MP3 zu speichern. Es erkennt Veränderungen im Klang und gibt vor und nach jedem Kandidaten etwas Zeit dazu. Ich höre mir die Clips an und passe bei Bedarf ihre Start- und Endzeiten an.

## Voraussetzungen

Ich habe das Skript mit Python 3.9, NumPy, SciPy und FFmpeg 8.1.1 getestet. In meinem PATH liegt `ffmpeg` mit Unterstützung für MP3-Kodierung, und für die Tests verwende ich `ffprobe`. Die automatische Erkennung nutzt NumPy und SciPy. Pillow ist optional. Es fügt dem Spektrogramm nummerierte Clip-Grenzen hinzu.

## Mit einem kurzen Ton ausprobieren

Ich führe diese Befehle der Reihe nach im Verzeichnis des Repositorys aus, in einer Shell, in der `python3` die oben genannten Pakete hat. Der erste Befehl erzeugt eine drei Sekunden lange WAV-Datei mit einem Ton von 1.0 bis 1.4 Sekunden.

```sh
ffmpeg -hide_banner -loglevel error -f lavfi -i "sine=frequency=700:duration=0.4" -af "adelay=1000,apad=whole_dur=3" example.wav
python3 scripts/extract_cat_meows.py example.wav --out clips
```

Den Clip finde ich in `clips/` und seine Zeiten in `clips/segments.txt`. Der Ordner enthält außerdem `spectrogram.png` und, mit Pillow, `spectrogram_marked.png`. Mit `--no-spectrogram` lasse ich beide Bilder weg.

Um dieselbe Aufnahme von Hand zu schneiden, schreibe ich Start und Ende in Sekunden auf, ein Intervall pro Zeile. Dieses Beispiel behält auf beiden Seiten des Tons etwas Stille.

```sh
printf '0.90\t1.45\n' > corrected.tsv
python3 scripts/extract_cat_meows.py example.wav --segments corrected.tsv --out corrected-clips
```

Für meine eigenen Aufnahmen ersetze ich `example.wav` durch eine lokale Audio- oder Videodatei. Ich wähle jedes Mal ein neues oder leeres Ausgabeverzeichnis. Die Zeiten messe ich ab dem Anfang der ersten Audiospur. Ich kann auch die Spalten `start_s` und `end_s` in einer UTF-8-Kopie der erzeugten Tabelle bearbeiten und sie an `--segments` übergeben. Manuelle Intervalle dürfen sich überlappen. Das Skript beschneidet sie auf die Länge der Aufnahme und meldet eine fehlerhafte Zeile, bevor es Clips ausgibt.

## Grenzen der Erkennung

Mit den Standardeinstellungen sucht das Skript nach Veränderungen zwischen 100 und 5000 Hz. Es kann Sprache oder Musik aufgreifen, leise Rufe verpassen oder nah beieinanderliegende Rufe zusammenfassen. Mit `--threshold` passe ich die Empfindlichkeit an und mit `--pad` die zusätzliche Zeit an beiden Enden. Ich habe keine gemessene Genauigkeit auf gelabelten Katzenaufnahmen.

Neben dem Ausgabeverzeichnis lasse ich temporären Speicherplatz für das dekodierte Audio frei. Jede temporäre WAV-Datei muss kleiner als 4 GiB sein, das sind bei der Standard-Abtastrate etwa 13.5 Stunden. Der Detektor hält außerdem sein Spektrogramm im Speicher. Die Zeiten in der Tabelle verstehe ich als Schnittpositionen. Bei sehr kurzen Clips kann die MP3-Wiedergabe etwas Encoder-Padding enthalten.

## Offline-Prüfungen

```sh
python3 scripts/extract_cat_meows.py --help
python3 -m unittest discover -s tests -v
```

Die Tests erzeugen ihr eigenes Audio und prüfen die exportierten Clips. Die Anweisungen für den Codex-Skill liegen in `SKILL.md`, seine Anzeigeeinstellungen in `agents/openai.yaml`.
