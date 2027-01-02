# VibeBrass

Brass instruments computed, not sampled: lips, mouthpiece, tube and bell, simulated sample by sample.

This is the reference engine, in Python with Numba. **So far it plays a trumpet in B flat, a tenor trombone and a bass
trombone, with the glissando of their slide, a double horn, open or stopped by hand,
and a contrabass tuba in B flat, with their mutes: straight, cup, harmon and plunger. Notes can be scooped, ripped,
fall or rise at their end, and flutter. Any number of these players make an ensemble, in a line, a square, an arc or two rows.** There are four different horns, three trumpets and two tenor trombones for them. An editor shows and changes all of it, and plays it live. MusicXML scores are played by as many musicians as they have lines, to WAV files.

**[The plug-in](docs/PLUGIN.md)**, for Windows (VST3, CLAP, standalone), plays up to eight of these musicians live in a room, from exported instruments. Its engine is in C++; the Python program does not use it.

![The instrument editor, with the bore of a trumpet, its resonances and its intonation](docs/images/editor_instrument.png)

| | |
|---|---|
| ![The ensemble editor, with a brass quintet](docs/images/editor_ensemble.png) | ![The Play tab, with its controls, articulations and mutes](docs/images/editor_play.png) |

## Get started

Python 3.10 or newer.

| | Install | Start |
|---|---|---|
| Windows | `install.bat` | `launch.bat` |
| Linux | `./install.sh` | `./launch.sh` |

Launching installs first if needed. The first start compiles the engine, which takes a little longer. [How to use the editor](docs/EDITOR.md).

### Compile the plug-in

The [releases](https://github.com/pemaceelectro-cmd/vibebrass/releases) have an installer for Windows, so this is only for those who change the C++ code.

**First put iPlug2 in the folder `dependencies`**, with the ASIO SDK beside it: they are not in this repository. [What to put there, and how](dependencies/README.md). Then [compile](docs/PLUGIN.md#build).

### Without the editor

```
python -m venv .venv
.venv\Scripts\activate            (Windows; on Linux: . .venv/bin/activate)
pip install -e "python[dev,gui]"
python python/tools/render_samples.py out
```

The last line writes 59 WAV files, 48 kHz and 24 bits, in the folder `out`. The first run compiles the engine, which takes a little longer.

```python
from vibebrass import wav
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file

_, trumpet, calibration = instrument_file.read(container.FOLDER / "trumpet_bb.vbinst")
player = Player(trumpet, calibration, Style(vibrato_cents=12, automatic_vibrato=True))
sound, refused = player.render([Note(0.0, 0.5, 65, 2, "accent"), Note(0.5, 2.0, 70, 3)])       # start, duration, MIDI note, 0 pp to 5 fff
wav.write("two_notes.wav", wav.to_file_rate(sound))
wah, _ = player.render([Note(0.0, 0.5, 65, mute="plunger", opening=0.0), Note(0.5, 1.5, 70, mute="plunger", opening=(0.0, 1.0))])       # closed, then a "wah"
jazz, _ = player.render([Note(0.0, 0.8, 67, 3, approach=-2), Note(0.8, 1.2, 74, 3, leave=-9), Note(2.0, 1.0, 70, 3, flutter=1.0)])       # a scoop, a fall, a flutter tongue
```

An ensemble: each musician listens to one MIDI channel, and those who share one play in unison.

```python
from vibebrass.acoustics.scene import ROOMS
from vibebrass.performance.ensemble import Ensemble, Musician
from vibebrass.presets.library import Library

horn = instrument_file.read(container.FOLDER / "horn_double.vbinst")[1:]
horns = Ensemble([Musician(*horn, channel=c) for c in (1, 2, 3, 3)], layout="square")      # or line, arc, two_rows
played = horns.play({1: [Note(0, 2, 65)], 2: [Note(0, 2, 60)], 3: [Note(0, 2, 53)]})        # played.refused: the notes that were not
room, library = ROOMS["chamber_hall"], Library()
microphones = library.build(library.load("microphones", "chamber_ortf"))
wav.write("horns.wav", played.in_room(room, microphones, (room.width / 2, 0.3 * room.length)))       # only=0: the first musician alone
```

`Ensemble(..., unison=True)` makes everyone play the same part, whatever their channel.
`human` sets how freely they play: `Ensemble(..., human=0)` is exactly together, 1 as usual, 3 the most, in unison or not.

A score: `python python/tools/play_musicxml.py scores/quintet_fanfare.musicxml fanfare.wav --tracks`, or the "Score" tab of the editor.

## Tools

| `python python/tools/…` | |
|---|---|
| `render_samples.py [folder] [--only trombone]` | The listening samples |
| `export_instrument.py trumpet_bb` | Calibrates every note of a preset, and writes `instruments/*.vbinst`. Run it after a change of the preset or of the engine. From two minutes for the trumpet to ten or more for a trombone. `--keep` calibrates the mutes only |
| `build_presets.py` | Writes the presets of the instruments and of the ensembles from their definitions |
| `tune_bore.py trumpet_bb` | Fits the bore to a harmonic series |
| `play_musicxml.py score.mxl [out.wav --tracks]` | Lists the lines of a score, or plays them: the mix, and one file per musician |
| `measure_load.py` | Load of the engine |

Tests: `python -m pytest tests`; those of the editor need a display (`xvfb-run` without one).

## Documentation

- [The editor](docs/EDITOR.md)
- [The plug-in](docs/PLUGIN.md)
- [How it works, what was measured, what is missing](docs/ALGORITHMS.md)
- [Instrument file](docs/INSTRUMENT_FILE.md)

The room, the microphones, the presets and the instrument file come from VibeStrings and VibeReverb, by the same author.

License: GPL v3 only, see [LICENSE](LICENSE).
