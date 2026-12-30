# VibeBrass

Brass instruments computed, not sampled: lips, mouthpiece, tube and bell, simulated sample by sample.

This is the reference engine, in Python with Numba. **So far it plays a trumpet in B flat, a tenor trombone and a bass
trombone, with the glissando of their slide, a double horn, open or stopped by hand,
and a contrabass tuba in B flat, with their mutes: straight, cup, harmon and plunger. Notes can be scooped, ripped,
fall or rise at their end, and flutter.** Ensembles, scores, the editor and the plug-in come next.

## Get started

Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate            (Windows; on Linux: . .venv/bin/activate)
pip install -e "python[dev]"
python python/tools/render_samples.py out
```

The last line writes 50 WAV files, 48 kHz and 24 bits, in the folder `out`. The first run compiles the engine, which takes a little longer.

```python
from vibebrass import wav
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file

_, trumpet, calibration = instrument_file.read(container.FOLDER / "trumpet_bb.vbinst")
player = Player(trumpet, calibration, Style(vibrato_cents=12, automatic_vibrato=True))
sound, refused = player.render([Note(0.0, 0.5, 65, 2, "accent"), Note(0.5, 2.0, 70, 3)])       # start, duration, MIDI note, 0 pp to 4 ff
wav.write("two_notes.wav", wav.to_file_rate(sound))
wah, _ = player.render([Note(0.0, 0.5, 65, mute="plunger", opening=0.0), Note(0.5, 1.5, 70, mute="plunger", opening=(0.0, 1.0))])       # closed, then a "wah"
jazz, _ = player.render([Note(0.0, 0.8, 67, 3, approach=-2), Note(0.8, 1.2, 74, 3, leave=-9), Note(2.0, 1.0, 70, 3, flutter=1.0)])       # a scoop, a fall, a flutter tongue
```

## Tools

| `python python/tools/…` | |
|---|---|
| `render_samples.py [folder] [--only trombone]` | The listening samples |
| `export_instrument.py trumpet_bb` | Calibrates every note of a preset, and writes `instruments/*.vbinst`. Run it after a change of the preset or of the engine. From two minutes for the trumpet to ten or more for a trombone. `--keep` calibrates the mutes only |
| `build_presets.py` | Writes the instrument presets from their definitions |
| `tune_bore.py trumpet_bb` | Fits the bore to a harmonic series |
| `measure_load.py` | Load of the engine |

Tests: `python -m pytest tests`.

## Documentation

- [How it works, what was measured, what is missing](docs/ALGORITHMS.md)
- [Instrument file](docs/INSTRUMENT_FILE.md)

The room, the microphones, the presets and the instrument file come from VibeStrings and VibeReverb, by the same author.

License: GPL v3 only, see [LICENSE](LICENSE).
