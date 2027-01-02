# The instrument file

`*.vbinst`: one instrument, calibrated. A player needs nothing else, and computes nothing before playing.

| | |
|---|---|
| Written by | `python python/tools/export_instrument.py trumpet_bb`, in `instruments/`. The files are committed: export again after a change that they depend on |
| Layout | `python/vibebrass/plugin/container.py`, that of VibeStrings with another signature |
| Meaning | `python/vibebrass/plugin/instrument_file.py` |

## Layout

Little-endian; numbers are IEEE doubles or 64-bit integers, arrays are in C order.

| Part | Content |
|---|---|
| Header, 64 bytes | `VibeBrs\x1a`, version u32, number of entries u32, size of the file u64, CRC-32 (that of zlib) of all that follows the header u32, zeros |
| Table, 128 bytes per entry, sorted by name | Name (64 bytes, ends with a zero), type u32 (1 double, 2 integer, 3 UTF-8 text), dimensions u32, shape 4 × u64, offset u64, bytes u64, zeros |
| Data | Each array on a multiple of 64 bytes; equal arrays are stored once |

A reader refuses a version that it does not know, and a file that is cut or damaged.

## Entries

SI units. "Valves": index 0 to 6, the semitones that the valves add; with a slide, 5 places of the slide for each combination
of thumb valves; on a horn, 7 for the B flat side, 7 for the F side, and these 7 again with the bell stopped; on a tuba, 0 to 8. The whole series comes again for each mute, and for each of the 5 places of the plunger, in the order straight, cup, harmon, plunger. "Note": the notes from the lowest; with a slide, rows for the other ways to play them follow; on a horn, those of the stopped notes. All these rows, but the stopped ones, come again for each mute in the same way. "Layer": pp, p, mf, f, ff, fff. Files of before fff stop at ff: the plug-in plays them so, and Python asks for a new export.

| Name | Meaning |
|---|---|
| `id`, `name`, `program`, `kind` | Preset, version of VibeBrass, `valved`, `slide`, `horn` or `tuba` |
| `preset` | JSON of the preset, from which the instrument is made again |
| `fs`, `hop`, `segments` | Rate of the engine, samples between two controls, parts of the outward tube |
| `lowest`, `highest` | MIDI notes |
| `air/constants` [9] | Cup compliance, throat inertance, impedance of the first cell, two places left to the player (lip width, steepening), delay of a segment in samples, density, area of the throat, number of "valves" from one place of the plunger to the next |
| `air/scatter` [cell] | Reflection between a cell of the mouthpipe and the next |
| `air/bells` [valves, tap], `air/horn` [state, tap], `air/states` [valves] | What comes back from the bell, with the losses of the whole way; pressure at 1 m on the axis, for a bell as it is, on a horn stopped, and with each mute; which of them goes with the valves |
| `air/reach` [state, 2] | Taps in use of `air/bells` and `air/horn`: the rest of the row is zero |
| `air/delays` [valves] | Homeward delay, samples |
| `air/length` | m, way on which the wave gets steeper |
| `notes/pressure`, `notes/trim` [note, layer] | Pa in the mouth; cents, positive for a shorter tube |
| `notes/lift` [note] | Added to the frequency of the lips, as a share of the note |
| `notes/sink` [note] | Taken from that share at fff, in proportion from ff on |
| `notes/error_cents`, `error_db`, `centroid`, `rise` [note, layer] | What the calibration measured, and for `error_db` with a plunger what it takes from the level; `rise` in s also sets the help given to the attack |
| `notes/note` [note], `notes/mute` [note], `notes/opening` [note] | MIDI note of the row; 0 without a mute, 1 straight, 2 cup, 3 harmon, 4 plunger; opening of the plunger, 0 to 1. A row whose pressure is 0 does not speak |
| `notes/slide` [note], `notes/beyond` [note], `air/valves` [valves, 2] | Only with a slide: m of tube given by the slide; what of it the delay of its "valves" does not hold; which thumb valves are down |
| `notes/stopped` [note] | Only on a horn: 1 if the hand stops the note |
| `notes/fingering` [note, 2], `notes/frequency` [note, 2] | Harmonic and valves; Hz, natural and equal temperament |
| `play/…` | What the plug-in, which does not read the preset, needs besides. Python does not read it |
| `play/lips` [8] | Share of the note at which the lips resonate, soft and loud; mass by area; tension; quality; width; slope of the mass; roundness, m. Files of before the round lips have 7, and a roundness of 0 |
| `play/brassiness`, `play/breath_noise`, `play/valve_noise_db`, `play/slide_noise_db` | As in the preset |
| `play/loudest_db`, `play/unaided` | dB at 1 m, ff; share of the rise that is left once the tongue helps |
| `play/routes` ["valves"], `play/pressed` ["valves"], `play/side`, `play/slide_length` | m of tube added; valves that are down, one bit each; how many "valves" on one side of a horn; m of the whole slide |
| `play/radius` [mute] | m, of what the sound comes out of |
