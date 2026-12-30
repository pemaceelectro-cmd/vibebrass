"""Writes the listening samples: python python/tools/render_samples.py [folder] [--only trombone]"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from vibebrass import wav
from vibebrass.acoustics.scene import ROOMS
from vibebrass.performance.ensemble import Ensemble, Musician
from vibebrass.performance.player import Note, Player, Style
from vibebrass.performance.stage import in_room
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.library import Library

ROOT = Path(__file__).resolve().parents[2]
TRUMPET, TENOR, BASS, HORN, TUBA = (instrument_file.read(container.FOLDER / f"{n}.vbinst")[1:]
                                    for n in ("trumpet_bb", "trombone_tenor", "trombone_bass", "horn_double", "tuba_bb"))


def tune(text, beat, layer=2.0, articulation="normal", start=0.0):
    """Notes from "pitch:beats[:articulation[:layer]]", a pitch of 0 being a silence. Returns (notes, end)."""
    out, t = [], start
    for item in text.split():
        pitch, beats, *more = item.split(":")
        if int(pitch):
            out.append(Note(t, float(beats) * beat, int(pitch), float(more[1]) if len(more) > 1 else layer, more[0] if more else articulation))
        t += float(beats) * beat
    return out, t


def play(notes, style=Style(), on=TRUMPET, **kw):
    player = Player(*on, style)
    out, refused = player.render(notes, **kw)
    assert not refused and not player.broken_glissandos(notes)
    return wav.to_file_rate(out)


def place(room):
    """(room, microphones, conductor)."""
    space = ROOMS[room]
    return space, Library().build(Library().load("microphones", "chamber_ortf" if room == "chamber_hall" else "hall_ortf")), (space.width / 2, 0.3 * space.length)


def hall(x, room="chamber_hall", on=TRUMPET, mute=""):
    return in_room(*place(room), [(x, on[0].source_radius(mute), (0.0, -1.5))], backward=on is HORN)


def chromatic(on=TRUMPET):
    return play([Note(0.45 * k, 0.45, p) for k, p in enumerate(on[0].notes)], on=on)


def dynamics(on=TRUMPET, pitches=(58, 65, 70, 77)):
    parts = [play([Note(0.1, 6.0, p, articulation="tenuto")], breath=([0.1, 3.0, 6.0], [0.0, 4.0, 0.0]), on=on) for p in pitches]
    return np.concatenate(parts)


MOTIF = "70:1 72:1 74:1 77:1 75:1 74:1 72:1 70:2 0:1"


def articulations(on=TRUMPET, lower=0):
    notes, t = [], 0.0
    for name in ("normal", "legato", "accent", "staccato", "staccatissimo"):
        more, t = tune(MOTIF, 0.3, articulation=name, start=t)
        notes += [replace(n, pitch=n.pitch - lower) for n in more]
    return play(notes, on=on)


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


def slurs(on=TRUMPET, lower=0):
    """Over the harmonics, then a scale over two octaves."""
    up = [58, 65, 70, 74, 77, 82]
    scale = [58, 60, 62, 63, 65, 67, 69, 70, 72, 74, 75, 77, 79, 81, 82]
    notes = [Note(0.25 * k, 0.25 if k < 10 else 0.8, p - lower, articulation="legato") for k, p in enumerate(up + up[-2::-1])]
    begin = 3.9
    return play(notes + [Note(begin + 0.14 * k, 0.14 if k < 28 else 1.0, p - lower, articulation="legato") for k, p in enumerate(scale + scale[-2::-1])], on=on)


def intonation():
    """The same chord notes, with the pitch of the instrument, then in equal temperament."""
    chord = tune("70:1 74:1 77:1 82:1 77:1 74:1 70:2 0:1 62:1 60:1 52:2 0:1", 0.4)[0]
    return np.concatenate([play(chord, Style(equal=e)) for e in (0.0, 1.0)])


SAMPLES = {"01_chromatic_scale": chromatic, "02_crescendo_decrescendo": dynamics, "03_articulations": articulations, "04_slurs": slurs,
           "05_taps_chamber_hall": taps, "06_ode_to_joy_concert_hall": ode, "07_jazz_phrase_dark_medium_bright": brightness,
           "08_natural_then_equal_temperament": intonation}


def glissandos():
    """The whole slide on four harmonics, up and down, then shorter ones, then a chain of three notes."""
    text = ("40:1.5:glissando 46:1.5:tenuto 0:.5 47:1.5:glissando 53:1.5:tenuto 0:.5 58:1.5:glissando 52:1.5:tenuto 0:.5 59:1.5:glissando 65:1.5:tenuto 0:.5 "
            "53:1:glissando 51:1:tenuto 0:.5 57:1:glissando 58:1:tenuto 0:.5 65:1:glissando 62:1:glissando 65:2:tenuto")
    return play(tune(text, 0.6, 2.5)[0], on=TENOR)


def grace(on=TENOR, lower=0):
    """"Amazing Grace", tune "New Britain", 1829: all slurred, with a breath after each line."""
    text = ("53:1 58:2 62:.5 58:.5 62:2 60:1 58:2 55:1 53:1.8 0:.2 53:1 58:2 62:.5 58:.5 62:2 60:1 65:4.6 0:.4 "
            "62:1 65:2 62:.5 58:.5 62:2 60:1 58:2 55:1 53:1.8 0:.2 53:1 58:2 62:.5 58:.5 62:2 60:1 58:4")
    style = Style(vibrato_cents=12, vibrato_hz=4.8, automatic_vibrato=True)
    notes = [replace(n, pitch=n.pitch - lower) for n in tune(text, 0.75, 1.8, "legato")[0]]
    return hall(play(notes, style, on=on), "concert_hall", on)


def saints():
    """"When the Saints Go Marching In", traditional, with the smears of New Orleans."""
    text = ("58:1 62:1 63:1:glissando 65:4:tenuto 0:1 58:1 62:1 63:1:glissando 65:4:tenuto 0:1 58:1 62:1 63:1 65:2:accent 62:2 58:2 62:2:glissando 60:3:tenuto 0:1 "
            "62:1 62:1 60:1 58:3:tenuto 58:1 62:2 65:1:accent 65:1 65:1 63:3:tenuto 0:1 62:1 63:1:glissando 65:2:tenuto 62:2 58:2 60:2 58:4:tenuto")
    return hall(play(tune(text, 0.3, 2.8)[0], Style(vibrato_cents=18, automatic_vibrato=True, brightness=0.3), on=TENOR), on=TENOR)


def mountain_king():
    """Grieg, "In the Hall of the Mountain King", 1875: the theme, soft, then loud."""
    theme = "35:1 37:1 38:1 40:1 42:1 38:1 42:2 41:1 37:1 41:2 40:1 36:1 40:2 35:1 37:1 38:1 40:1 42:1 38:1 42:1 47:1 45:1 42:1 38:1 42:1 45:4:tenuto "
    first, end = tune(theme, 0.25, 1.0, "staccato")
    return hall(play(first + tune(theme, 0.2, 3.5, "accent", end)[0], on=BASS), on=BASS)


def bass_glissandos():
    text = "46:2:glissando 40:2:tenuto 0:.5 41:2:glissando 37:2:tenuto 0:.5 34:1.5:glissando 38:2:tenuto 0:.5 53:1.5:glissando 47:3:tenuto"
    return play(tune(text, 0.6, 3.0)[0], on=BASS)


TROMBONES = {"tenor_01_chromatic_scale": lambda: chromatic(TENOR), "tenor_02_crescendo_decrescendo": lambda: dynamics(TENOR, (41, 46, 53, 58, 65)),
             "tenor_03_articulations": lambda: articulations(TENOR, 12), "tenor_04_slurs": lambda: slurs(TENOR, 12), "tenor_05_glissandos": glissandos,
             "tenor_06_amazing_grace_concert_hall": grace, "tenor_07_saints_chamber_hall": saints,
             "bass_01_chromatic_scale": lambda: chromatic(BASS), "bass_02_mountain_king_chamber_hall": mountain_king, "bass_03_glissandos": bass_glissandos}


def hand():
    """Open, then stopped, with the articulations; then notes that go from one to the other."""
    notes, t = [], 0.0
    for name in ("tenuto", "staccato", "legato"):
        for stopped in (False, True):
            more, t = tune("58:1 60:1 62:1 65:1 63:1 62:1 60:1 58:2 0:1", 0.36, 2.5, name, t)
            notes += [replace(n, stopped=stopped) for n in more]
    more, t = tune("65:1 65:1 65:1 65:1 60:1 60:1 60:1 60:2 0:1", 0.4, 2.5, "tenuto", t)
    return play(notes + [replace(n, stopped=k % 2 == 1) for k, n in enumerate(more)], on=HORN)


def largo():
    """Dvořák, theme of the Largo of the ninth symphony, 1893: slurred, soft."""
    a = "65:.75 68:.25:tenuto 68:1 65:.75 63:.25 61:1 "
    text = a + "63:.5 65:.5 68:.5 65:.5 63:1.8 0:.2 " + a + "63:.5 65:.5 63:.75 61:.25:tenuto 61:1.8 0:.2 " + \
        "70:.5 73:.5:tenuto 73:1 72:.5 68:.5 70:1 70:.5 73:.5 72:.5 68:.5 70:1.8 0:.2 " + a + "63:.5 65:.5 63:.75 61:.25:tenuto 61:3"
    return hall(play(tune(text, 1.05, 1.5, "legato")[0], on=HORN), "concert_hall", HORN)


def hunt():
    """An original call on the harmonics of the F side, loud, each line answered by its echo, stopped by the hand."""
    lines = ("53:2 53:1 57:2 57:1 60:2 57:1 60:3 0:1", "60:2 60:1 65:2 60:1 57:1 60:1 57:1 53:3 0:1", "65:1 65:1 65:1 69:2 65:1 67:2 60:1 65:4 0:2")
    notes, t = [], 0.0
    for line in lines:
        more, t = tune(line, 0.2, 3.6, "normal", t)
        echo, t = tune(line, 0.2, 3.0, "normal", t)
        notes += more + [replace(n, stopped=True) for n in echo]
    return hall(play(notes, on=HORN), on=HORN)


HORNS = {"01_chromatic_scale": lambda: chromatic(HORN), "02_crescendo_decrescendo": lambda: dynamics(HORN, (41, 48, 57, 65, 72)),
         "03_articulations": lambda: articulations(HORN, 7), "04_slurs": lambda: slurs(HORN, 10), "05_open_and_stopped": hand,
         "06_largo_concert_hall": largo, "07_hunting_call_with_stopped_echo_chamber_hall": hunt}


def dies_irae():
    """"Dies irae", chant of the 13th century, in the low octave of the tuba, loud, as Berlioz gives it to the low brass in his Symphonie fantastique."""
    text = "39:1 38:1 39:1 36:1 38:1 34:1 36:1 36:2 0:.5 39:1 39:1 41:1 39:1 38:1 36:1 34:1 38:1 39:1 38:1 36:3"
    return hall(play(tune(text, 0.8, 3.2, "tenuto")[0], on=TUBA), "concert_hall", TUBA)


def street_bass():
    """An original bass line for a street band: two beats in a bar, short notes, then a walk."""
    text = ("34:1 0:1 29:1 0:1 34:1 0:1 29:1 0:1 39:1 0:1 34:1 0:1 39:1 40:1 41:1 0:1 41:1 0:1 36:1 0:1 41:1 0:1 36:1 0:1 34:1 0:1 29:1 31:1 33:1 34:1 0:2 "
            "34:1:normal 36:1:normal 38:1:normal 41:1:normal 43:1:normal 41:1:normal 40:1:normal 38:1:normal 39:1:normal 41:1:normal 43:1:normal 46:1:normal 45:1:normal "
            "43:1:normal 41:1:normal 33:1:normal 34:2:accent 29:1:accent 0:1 34:3:accent")
    return hall(play(tune(text, 0.27, 2.8, "staccato")[0], on=TUBA), on=TUBA)


TUBAS = {"01_chromatic_scale": lambda: chromatic(TUBA), "02_crescendo_decrescendo": lambda: dynamics(TUBA, (29, 34, 41, 46, 53)),
         "03_articulations": lambda: articulations(TUBA, 29), "04_slurs": lambda: slurs(TUBA, 24), "05_street_bass_chamber_hall": street_bass,
         "06_amazing_grace_concert_hall": lambda: grace(TUBA, 12), "07_dies_irae_concert_hall": dies_irae}


def with_mutes(on, lower=0, layer=2.5):
    """The same bars without a mute, then with each one, brought to the same loudness to compare the colours. The plunger is closed, then opens on each long note."""
    bars = tune("70:1:legato 74:1 77:1:staccato 77:1:staccato 82:2:accent 77:1:legato 74:1:legato 72:1:legato 70:3:tenuto 0:2", 0.3, layer)[0]
    parts = [play([replace(n, pitch=n.pitch - lower, mute=mute, opening=(0.0, 0.0, 1.0) if n.duration > 0.5 else 0.0) for n in bars], on=on) for mute in ("", *on[0].mutes)]
    return np.concatenate([x * np.sqrt(np.mean(parts[0] ** 2) / np.mean(x ** 2)) for x in parts])


def fanfare():
    """An original fanfare with the straight mute."""
    text = ("65:.5:staccato 65:.5:staccato 70:1:accent 65:.5:staccato 70:.5:staccato 74:1:accent 70:.5:staccato 74:.5:staccato 77:2:accent 75:.33:staccato 74:.33:staccato 72:.34:staccato 74:1 "
            "70:1 0:1 77:.5:staccato 77:.5:staccato 82:1:accent 81:.5:legato 79:.5 77:1 75:.5:staccato 74:.5:staccato 72:1 65:1 70:3:accent")
    return hall(play([replace(n, mute="straight") for n in tune(text, 0.42, 3.2)[0]]), mute="straight")


def ballad(mute, layer, brightness=0.0):
    """An original slow phrase, slurred."""
    text = ("77:1.5:legato 75:.5:legato 74:1:legato 70:1:legato 72:3:legato 0:1 75:1.5:legato 74:.5:legato 72:1:legato 67:1:legato 70:3:legato 0:1 "
            "70:.67:legato 72:.33:legato 74:.67:legato 77:.33:legato 82:2:legato 81:1:legato 79:.5:legato 77:.5:legato 74:1:legato 75:.67:legato 74:.33:legato 72:1:legato 70:4:legato")
    style = Style(vibrato_cents=16, vibrato_hz=5.0, automatic_vibrato=True, brightness=brightness)
    return hall(play([replace(n, mute=mute) for n in tune(text, 0.72, layer)[0]], style), mute=mute)


WAH, CLOSED, OPEN = (0.0, 1.0), 0.0, 1.0


def plunger(on, lower=0, slide=False):
    """An original blues riff: closed and open notes, then long ones that open, and that open and close."""
    hands = [CLOSED, OPEN, CLOSED, OPEN, WAH, CLOSED, CLOSED, OPEN, (0.0, 1.0, 0.0), CLOSED, OPEN, CLOSED, OPEN, (0.0, 1.0, 0.0, 1.0, 0.0), CLOSED, OPEN, (0.0, 1.0, 0.0)]
    text = ("70:.67 70:.33:staccato 73:.67 70:.33:staccato 75:2:tenuto 0:1 73:.67 70:.33:staccato 68:1 70:2:tenuto 0:1 "
            "70:.67 70:.33:staccato 73:.67 75:.33:staccato 77:4:tenuto 0:1 75:.67 73:.33:staccato 70:3:tenuto")
    notes = [replace(n, pitch=n.pitch - lower, mute="plunger", opening=o) for n, o in zip(tune(text, 0.5, 2.8)[0], hands, strict=True)]
    if slide:
        smear, _ = tune("60:1:glissando 63:2:tenuto 0:.5 58:1:glissando 53:2:tenuto", 0.6, 2.8, start=notes[-1].start + notes[-1].duration + 0.4)
        notes += [replace(n, mute="plunger", opening=o) for n, o in zip(smear, (CLOSED, WAH, OPEN, (1.0, 0.0)), strict=True)]
    return hall(play(notes, Style(vibrato_cents=18, automatic_vibrato=True), on=on), on=on, mute="plunger")


def muted_line(on, lower=0):
    """An original line, open, then with the straight mute."""
    notes, t = [], 0.0
    for mute in ("", "straight"):
        more, t = tune("65:1:tenuto 70:1.5:tenuto 72:.5 74:1:legato 75:1:legato 77:2:tenuto 74:1:staccato 72:1:staccato 70:1:accent 65:2:tenuto 0:2", 0.42, 2.4, "normal", t)
        notes += [replace(n, pitch=n.pitch - lower, mute=mute) for n in more]
    return play(notes, on=on)


MUTED = {"trumpet_09_open_straight_cup_harmon_plunger": lambda: with_mutes(TRUMPET), "trumpet_10_straight_fanfare_chamber_hall": fanfare,
         "trumpet_11_cup_ballad_chamber_hall": lambda: ballad("cup", 2.0), "trumpet_12_harmon_ballad_chamber_hall": lambda: ballad("harmon", 2.4),
         "trumpet_13_plunger_blues_chamber_hall": lambda: plunger(TRUMPET),
         "trombone_tenor_08_open_straight_cup_harmon_plunger": lambda: with_mutes(TENOR, 12), "trombone_tenor_09_plunger_blues_chamber_hall": lambda: plunger(TENOR, 12, True),
         "trombone_bass_04_open_straight_cup_harmon_plunger": lambda: with_mutes(BASS, 19), "horn_08_open_and_straight": lambda: muted_line(HORN, 7),
         "tuba_08_open_and_straight": lambda: muted_line(TUBA, 24)}


SCOOP, RIP, PLOP = dict(approach=-2.0), dict(approach=-12.0), dict(approach=5.0)
SHORT_FALL, LONG_FALL, DOIT, FLUTTER = dict(leave=-5.0), dict(leave=-12.0), dict(leave=5.0), dict(flutter=1.0)


def effects(on, pitches):
    """Each effect after the plain note, on two notes: scoop, rip, plop, short fall, long fall, doit, flutter tonguing."""
    notes, t = [], 0.0
    for effect in (SCOOP, RIP, PLOP, SHORT_FALL, LONG_FALL, DOIT, FLUTTER):
        for pitch in pitches:
            notes += [Note(t, 0.55, pitch, 2.8), Note(t + 0.65, 1.0, pitch, 2.8, **effect)]
            t += 2.0
        t += 0.4
    return play(notes, on=on)


def big_band(on=TRUMPET, lower=0, brightness=0.4):
    """An original riff, loud and swung, that uses them all."""
    text = ("70:.67 72:.33:staccato 74:1:accent 0:.67 77:.33:staccato 77:2:accent 0:1 75:.67 74:.33:staccato 72:.67 70:.33:staccato 73:1:tenuto 70:2:accent 0:1 "
            "70:.67 72:.33:staccato 74:1:accent 0:.67 77:.33:staccato 82:2:accent 0:1 80:3:tenuto 77:.67 75:.33:staccato 73:1:tenuto 70:3:accent")
    how = [{}, {}, SCOOP, {}, dict(leave=-9.0), {}, {}, {}, {}, SCOOP, SHORT_FALL, {}, {}, SCOOP, {}, DOIT, FLUTTER, {}, {}, SCOOP, RIP | LONG_FALL]
    notes = [replace(n, pitch=n.pitch - lower, **h) for n, h in zip(tune(text, 0.42, 3.2)[0], how, strict=True)]
    return hall(play(notes, Style(vibrato_cents=18, vibrato_hz=5.6, automatic_vibrato=True, brightness=brightness), on=on), on=on)


def horn_rips():
    """An original call: each phrase starts with a rip over the harmonics; then its echo, stopped and fluttered."""
    text = "65:3:accent 63:1 65:1 60:3:tenuto 0:1 69:3:accent 67:1 65:1 72:4:accent 0:1"
    how = [RIP, {}, {}, {}, dict(approach=-9.0), {}, {}, RIP]
    notes, t = tune(text, 0.3, 3.4)
    notes = [replace(n, **h) for n, h in zip(notes, how, strict=True)]
    echo = tune("65:3:tenuto 63:1 65:1 60:4:tenuto", 0.3, 2.6, start=t)[0]
    return hall(play(notes + [replace(n, stopped=True, **(FLUTTER if n.duration > 0.5 else {})) for n in echo], on=HORN), on=HORN)


EFFECTS = {"trumpet_14_effects": lambda: effects(TRUMPET, (67, 74)), "trumpet_15_big_band_effects_chamber_hall": big_band,
           "trombone_tenor_10_effects": lambda: effects(TENOR, (53, 62)), "trombone_tenor_11_big_band_effects_chamber_hall": lambda: big_band(TENOR, 12, 0.2),
           "trombone_bass_05_effects": lambda: effects(BASS, (48, 55)), "horn_09_effects": lambda: effects(HORN, (60, 67)),
           "horn_10_rips_chamber_hall": horn_rips, "tuba_09_effects": lambda: effects(TUBA, (41, 48))}


def group(players, voices, beat, layer=2.0, articulation="normal", layout="arc", room="chamber_hall", style=Style(equal=0.5), unison=False, human=1.0):
    """players: [(instrument, channel)]. voices: channel -> text of `tune`, or notes."""
    parts = {c: tune(v, beat, layer, articulation)[0] if isinstance(v, str) else v for c, v in voices.items()}
    played = Ensemble([Musician(*on, channel, style) for on, channel in players], layout, human=human, unison=unison).play(parts)
    assert not played.refused and not played.broken and (unison or not played.unheard)
    return played.in_room(*place(room))


PHRASE = "65:1:legato 70:1.5:legato 72:.5:legato 74:2:tenuto 77:1:staccato 75:1:staccato 74:1 72:1 70:1:accent 74:1:legato 72:3:tenuto 0:1"


def unison():
    """The same phrase by one, two, then four trumpets on one channel."""
    style = Style(equal=0.5, vibrato_cents=10, automatic_vibrato=True)
    return np.concatenate([group([(TRUMPET, 1)] * n, {1: PHRASE}, 0.45, 2.4, style=style) for n in (1, 2, 4)], axis=1)


# "Old Hundredth", Geneva, 1551, harmonised here for four voices, in B flat: four lines of eight notes.
HYMN = {1: ((70, 70, 69, 67, 65, 70, 72, 74), (74, 74, 74, 72, 70, 75, 74, 72), (70, 72, 74, 72, 70, 67, 69, 70), (77, 74, 70, 72, 75, 74, 72, 70)),
        2: ((65, 65, 65, 62, 62, 62, 65, 65), (65, 65, 62, 65, 62, 67, 65, 65), (65, 65, 65, 65, 62, 63, 65, 65), (70, 70, 67, 65, 67, 65, 63, 62)),
        3: ((62, 62, 60, 58, 58, 58, 57, 58), (58, 58, 58, 57, 58, 63, 58, 57), (62, 60, 62, 57, 58, 60, 60, 62), (65, 65, 62, 60, 63, 58, 57, 58)),
        4: ((46, 46, 53, 55, 50, 55, 53, 46), (46, 46, 55, 53, 55, 48, 50, 53), (46, 45, 46, 53, 55, 48, 53, 46), (50, 46, 55, 53, 48, 53, 53, 46))}


def hymn(voice, lines=range(4), lower=0):
    """Long first and last notes, and a breath after each line."""
    beats = (2, 1, 1, 1, 1, 1, 1, 2.6)
    return " ".join(" ".join(f"{p - lower}:{b}" for p, b in zip(HYMN[voice][k], beats)) + " 0:.4" for k in lines)


def horn_layouts():
    """The last line of the hymn by four horns: in a line, in a square, in an arc, in two rows."""
    return np.concatenate([group([(HORN, c) for c in HYMN], {c: hymn(c, [3], 5) for c in HYMN}, 0.75, 2.2, "tenuto", layout) for layout in ("line", "square", "arc", "two_rows")], axis=1)


def horn_quartet():
    return group([(HORN, c) for c in HYMN], {c: hymn(c, lower=5) for c in HYMN}, 0.8, 2.0, "tenuto", "square", "concert_hall")


def trumpet_trio():
    """An original fanfare."""
    voices = {1: "77:1:accent 77:.5:staccato 77:.5:staccato 77:1:accent 77:1 77:2:tenuto 0:1 79:1:accent 79:.5:staccato 79:.5:staccato 77:1:accent 77:1 77:2:tenuto 0:2 77:.5:staccato 79:.5:staccato 81:1 79:1:accent 81:1:accent 82:4:accent",
              2: "74:1:accent 74:.5:staccato 74:.5:staccato 74:1:accent 72:1 74:2:tenuto 0:1 75:1:accent 75:.5:staccato 75:.5:staccato 72:1:accent 72:1 74:2:tenuto 0:1 70:.5:staccato 72:.5:staccato 74:1 77:1 75:1:accent 77:1:accent 77:4:accent",
              3: "70:1:accent 70:.5:staccato 70:.5:staccato 70:1:accent 69:1 70:2:tenuto 0:1 70:1:accent 70:.5:staccato 70:.5:staccato 69:1:accent 69:1 70:2:tenuto 62:.5:staccato 63:.5:staccato 65:2 72:1 72:1:accent 72:1:accent 74:4:accent"}
    return group([(TRUMPET, c) for c in voices], voices, 0.42, 3.0, layout="line")


def trombone_duet():
    """An original slow duet."""
    voices = {1: "62:1.5 63:.5 65:2 67:1 65:1 63:1 62:1 60:3:tenuto 0:1 63:1.5 62:.5 60:2 62:1 60:1 58:1 57:1 58:4:tenuto",
              2: "58:1.5 60:.5 62:2 63:1 62:1 60:1 58:1 57:3:tenuto 0:1 60:1.5 58:.5 57:2 58:1 57:1 53:1 51:1 50:4:tenuto"}
    return group([(TENOR, c) for c in voices], voices, 0.7, 2.0, "legato", "line", "concert_hall", Style(equal=0.5, vibrato_cents=8, vibrato_hz=4.8, automatic_vibrato=True))


def quintet():
    """"When the Saints Go Marching In", traditional, arranged here for two trumpets, horn, trombone and tuba."""
    tune_ = ("0:1 70:1 74:1 75:1 77:4:tenuto 0:1 70:1 74:1 75:1 77:4:tenuto 0:1 70:1 74:1 75:1 77:2:accent 74:2 70:2 74:2 72:4:tenuto 0:1 74:1 74:1 72:1 "
             "70:3:tenuto 70:1 74:2 77:1 77:1 75:4:tenuto 0:2 74:1 75:1 77:2:accent 74:2 70:2 72:2 70:4:tenuto 70:3:accent")
    below = {"70": "65", "72": "69", "74": "70", "75": "72", "77": "74", "0": "0"}
    second = " ".join(":".join((below[p], rest)) for p, rest in (item.split(":", 1) for item in tune_.split()))
    horn = "0:4 " + " ".join(f"{p}:4:tenuto:2" for p in (62, 62, 65, 65, 62, 62, 63, 63, 62, 68, 67, 67, 65, 63, 62)) + " 62:3:accent"
    trombone = ("0:4 0:1 53:1 55:1 57:1:glissando 58:4:tenuto 0:1 53:1 55:1 57:1:glissando 58:2 56:2 53:2 58:2 62:2 58:2 57:2 55:1 53:1 51:4:tenuto 50:2 53:2 56:4:tenuto "
                "55:2 58:2 60:1 58:1 55:2 53:2 58:2 57:1 55:1 53:1 51:1 50:1 53:1 57:1:glissando 58:1:tenuto 58:3:accent")
    one, five, four = "34:1 0:1 29:1 0:1 ", "29:1 0:1 36:1 0:1 ", "39:1 0:1 34:1 0:1 "
    tuba = "0:4 " + one * 6 + five * 2 + one * 2 + four * 2 + one + five + "34:1 0:1 29:1 33:1 34:3:accent"
    voices = {1: tune_, 2: second, 3: horn, 4: trombone, 5: tuba}
    return group([(on, c) for c, on in enumerate((TRUMPET, TRUMPET, HORN, TENOR, TUBA), 1)], voices, 0.3, 2.8,
                 style=Style(equal=0.5, vibrato_cents=12, automatic_vibrato=True))


def octet():
    """The whole hymn by eight players: two trumpets, trumpet and horn, horn and trombone in unison, then bass trombone, and tuba an octave lower."""
    voices = {c: hymn(c) for c in HYMN} | {5: hymn(4, lower=12)}
    return group([(TRUMPET, 1), (TRUMPET, 1), (TRUMPET, 2), (HORN, 2), (HORN, 3), (TENOR, 3), (BASS, 4), (TUBA, 5)], voices, 0.72, 2.9, "tenuto", "two_rows", "concert_hall")


def all_in_unison():
    """The last two lines of the hymn: in four parts, then with the option that puts everyone in unison, for four horns, then for eight players, in octaves."""
    horns = [group([(HORN, c) for c in HYMN], {c: hymn(c, [2, 3], 5) for c in HYMN}, 0.72, 2.3, "tenuto", "square", unison=u) for u in (False, True)]
    eight = [(TRUMPET, 1), (TRUMPET, 1), (TRUMPET, 2), (HORN, 2), (HORN, 3), (TENOR, 3), (BASS, 4), (TUBA, 4)]
    low = {c: hymn(c, [2, 3]) for c in HYMN}
    tutti = group(eight, low, 0.72, 2.9, "tenuto", "two_rows", unison=True)
    return np.concatenate([*horns, tutti], axis=1)


def humanisation():
    """The same phrase by four trumpets in unison: exactly together, as usual, twice as free, three times."""
    style = Style(equal=0.5, vibrato_cents=10, automatic_vibrato=True)
    return np.concatenate([group([(TRUMPET, 1)] * 4, {1: PHRASE}, 0.45, 2.4, style=style, human=h) for h in (0.0, 1.0, 2.0, 3.0)], axis=1)


ENSEMBLES = {"01_unison_of_one_two_four_trumpets": unison, "02_four_horns_line_square_arc_two_rows": horn_layouts, "03_four_horns_in_a_square_concert_hall": horn_quartet,
             "04_three_trumpets_in_a_line": trumpet_trio, "05_two_trombones_concert_hall": trombone_duet, "06_quintet_in_an_arc": quintet,
             "07_eight_players_in_two_rows_concert_hall": octet, "08_the_whole_ensemble_in_unison": all_in_unison, "09_humanisation_0_1_2_3": humanisation}
ALL = {f"trumpet_{n}": f for n, f in SAMPLES.items()} | {f"trombone_{n}": f for n, f in TROMBONES.items()} | \
    {f"horn_{n}": f for n, f in HORNS.items()} | {f"tuba_{n}": f for n, f in TUBAS.items()} | MUTED | EFFECTS | {f"ensemble_{n}": f for n, f in ENSEMBLES.items()}

if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("folder", nargs="?", default=ROOT / "samples", type=Path)
    ask.add_argument("--only", default="", help="start of the names")
    chosen = ask.parse_args()
    folder = chosen.folder
    folder.mkdir(parents=True, exist_ok=True)

    def one(item):
        name, make = item
        x = make()
        gain = wav.write(folder / f"{name}.wav", x)
        return f"{name}: {x.shape[-1] / wav.RATE:.1f} s, peak {20 * np.log10(wav.PEAK / gain / 2e-5):.0f} dB SPL"

    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(one, [item for item in ALL.items() if item[0].startswith(chosen.only)]):
            print(line)
