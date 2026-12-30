"""Writes the listening samples of the trumpet: python python/tools/render_samples.py [folder]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vibebrass import wav
from vibebrass.acoustics.scene import ROOMS
from vibebrass.performance.player import Note, Player, Style
from vibebrass.performance.stage import in_room
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.library import Library

ROOT = Path(__file__).resolve().parents[2]
_, TRUMPET, CALIBRATION = instrument_file.read(container.FOLDER / "trumpet_bb.vbinst")


def tune(text, beat, layer=2.0, articulation="normal", start=0.0):
    """Notes from "pitch:beats[:articulation[:layer]]", a pitch of 0 being a silence. Returns (notes, end)."""
    out, t = [], start
    for item in text.split():
        pitch, beats, *more = item.split(":")
        if int(pitch):
            out.append(Note(t, float(beats) * beat, int(pitch), float(more[1]) if len(more) > 1 else layer, more[0] if more else articulation))
        t += float(beats) * beat
    return out, t


def play(notes, style=Style(), **kw):
    out, refused = Player(TRUMPET, CALIBRATION, style).render(notes, **kw)
    assert not refused
    return wav.to_file_rate(out)


def hall(x, room="chamber_hall"):
    space = ROOMS[room]
    return in_room(space, Library().build(Library().load("microphones", "chamber_ortf" if room == "chamber_hall" else "hall_ortf")),
                   (space.width / 2, 0.3 * space.length), [(x, TRUMPET.bore.bell_radius, (0.0, -1.5))])


def chromatic():
    return play([Note(0.45 * k, 0.45, p) for k, p in enumerate(TRUMPET.notes)])


def dynamics():
    parts = [play([Note(0.1, 6.0, p, articulation="tenuto")], breath=([0.1, 3.0, 6.0], [0.0, 4.0, 0.0])) for p in (58, 65, 70, 77)]
    return np.concatenate(parts)


MOTIF = "70:1 72:1 74:1 77:1 75:1 74:1 72:1 70:2 0:1"


def articulations():
    notes, t = [], 0.0
    for name in ("normal", "legato", "accent", "staccato", "staccatissimo"):
        more, t = tune(MOTIF, 0.3, articulation=name, start=t)
        notes += more
    return play(notes)


def taps():
    """"Taps", bugle call, 1862: natural harmonics only."""
    text = ("65:1.5:tenuto:1.5 65:.5:tenuto 70:4:tenuto:2 65:1.5:tenuto 70:.5:tenuto 74:4:tenuto:2.3 65:1:tenuto 70:1:tenuto 74:1.5:tenuto 65:.5:tenuto 70:1:tenuto 74:1.5:tenuto "
            "65:.5:tenuto 70:1:tenuto 74:3:tenuto:2.6 70:1.5:tenuto:2.8 74:.5:tenuto:3 77:3:tenuto:3.2 74:1:tenuto:2.6 70:1:tenuto:2.2 65:4:tenuto:1.8 65:1.5:tenuto:1.3 65:.5:tenuto:1.2 70:5:tenuto:1")
    return hall(play(tune(text, 0.62)[0], Style(vibrato_cents=12, automatic_vibrato=True)))


def ode():
    """Beethoven, theme of the Ode to Joy."""
    a = "74:1 74:1 75:1 77:1 77:1 75:1 74:1 72:1 70:1 70:1 72:1 74:1 "
    text = a + "74:1.5 72:.5 72:2 " + a + "72:1.5 70:.5 70:2 72:1 72:1 74:1 70:1 72:1 74:.5:legato 75:.5 74:1 70:1 72:1 74:.5:legato 75:.5 74:1 72:1 70:1 72:1 65:2 " + a + "72:1.5 70:.5 70:3"
    return hall(play(tune(text, 0.44, 2.6)[0], Style(vibrato_cents=10, automatic_vibrato=True)), "concert_hall")


JAZZ = ("65:.67:legato:2 68:.33:legato:2 70:.67:legato:2.2 71:.33:legato:2.2 72:.67:legato:2.4 75:.33:legato:2.5 72:1:legato:2.4 70:.67:legato:2.2 68:.33:legato:2 "
        "70:2.6:legato:2.2 0:.4 77:.67:legato:2.6 75:.33:legato:2.5 72:.67:legato:2.3 70:.33:legato:2.2 71:.33:legato:2.1 70:.33:legato:2 68:.34:legato:2 65:1:legato:2 "
        "63:.67:legato:2 65:.33:legato:2 58:3:legato:2")


def jazz(brightness=0.0):
    """An original phrase, swung: one slur up to the breath, and one after."""
    return play(tune(JAZZ, 0.5)[0], Style(vibrato_cents=22, vibrato_hz=5.6, automatic_vibrato=True, brightness=brightness))


def brightness():
    return np.concatenate([jazz(b) for b in (-1.0, 0.0, 1.0)])


def slurs():
    """Over the harmonics, then a scale over two octaves."""
    up = [58, 65, 70, 74, 77, 82]
    scale = [58, 60, 62, 63, 65, 67, 69, 70, 72, 74, 75, 77, 79, 81, 82]
    notes = [Note(0.25 * k, 0.25 if k < 10 else 0.8, p, articulation="legato") for k, p in enumerate(up + up[-2::-1])]
    begin = 3.9
    return play(notes + [Note(begin + 0.14 * k, 0.14 if k < 28 else 1.0, p, articulation="legato") for k, p in enumerate(scale + scale[-2::-1])])


def intonation():
    """The same chord notes, with the pitch of the instrument, then in equal temperament."""
    chord = tune("70:1 74:1 77:1 82:1 77:1 74:1 70:2 0:1 62:1 60:1 52:2 0:1", 0.4)[0]
    return np.concatenate([play(chord, Style(equal=e)) for e in (0.0, 1.0)])


SAMPLES = {"01_chromatic_scale": chromatic, "02_crescendo_decrescendo": dynamics, "03_articulations": articulations, "04_slurs": slurs,
           "05_taps_chamber_hall": taps, "06_ode_to_joy_concert_hall": ode, "07_jazz_phrase_dark_medium_bright": brightness,
           "08_natural_then_equal_temperament": intonation}

if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "samples"
    folder.mkdir(parents=True, exist_ok=True)

    def one(item):
        name, make = item
        x = make()
        gain = wav.write(folder / f"trumpet_{name}.wav", x)
        return f"{name}: {x.shape[-1] / wav.RATE:.1f} s, peak {20 * np.log10(wav.PEAK / gain / 2e-5):.0f} dB SPL"

    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(one, SAMPLES.items()):
            print(line)
