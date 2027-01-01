"""The mutes: what they let through, every note in tune with each of them, and the plunger that moves."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.dsp import brass_kernel as kernel
from vibebrass.dsp.air_column import FS
from vibebrass.dsp.voice import Voice
from vibebrass.model.bore import bell_waves, input_impedance, resonances
from vibebrass.performance.player import Note, Player, Style, segments
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.fields import PresetError
from vibebrass.presets.library import Library

NAMES = ("trumpet_bb", "trombone_tenor", "trombone_bass", "horn_double", "tuba_bb")
OTHERS = ("trumpet_bb_2", "trumpet_bb_3", "trombone_tenor_2", "horn_double_2", "horn_double_3", "horn_double_4")
FILES = {name: instrument_file.read(container.FOLDER / f"{name}.vbinst") for name in (*NAMES, *OTHERS)}
TRUMPET, TENOR = FILES["trumpet_bb"][1], FILES["trombone_tenor"][1]
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)
PLAYERS = {name: Player(*file[1:], CALM) for name, file in FILES.items()}
ALL = [(name, mute) for name in FILES for mute in FILES[name][1].mutes]


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return np.array(list(pool.map(function, items)))


def lets_through(mute, low, high, opening=0.0, instrument=TRUMPET):
    """dB against the open bell, mean power over a band."""
    f = np.linspace(low, high, 60)
    muted, bare = (bell_waves(instrument.bore, f, **kw)[1] for kw in (dict(mute=instrument.mutes[mute], opening=opening), {}))
    return 10 * np.log10(np.mean(np.abs(muted / bare) ** 2))


def test_which_instrument_has_which_mute():
    assert set(TRUMPET.mutes) == set(TENOR.mutes) == set(FILES["trombone_bass"][1].mutes) == {"straight", "cup", "harmon", "plunger"}
    assert set(FILES["horn_double"][1].mutes) == set(FILES["tuba_bb"][1].mutes) == {"straight"}


def test_the_mutes_let_through_the_bands_of_real_ones():
    """Trumpet: above 1.8 kHz for a straight mute, 0.8 to 1.2 kHz for a cup, 1.5 kHz and more for a harmon without its stem."""
    assert lets_through("straight", 1800, 6000) > lets_through("straight", 300, 1000) + 5
    cup = lets_through("cup", 800, 1200)
    assert cup > lets_through("cup", 300, 700) + 8 and cup > lets_through("cup", 2000, 6000) + 8
    assert lets_through("harmon", 1500, 3500) > lets_through("harmon", 700, 1200) + 5
    assert abs(lets_through("plunger", 200, 3000, 1.0)) < 2
    dull = [lets_through("plunger", 1500, 5000, x) - lets_through("plunger", 200, 600, x) for x in (0.0, 0.25, 0.5, 1.0)]
    assert dull[0] < -12 and np.all(np.diff(dull) > 2)


def test_a_straight_mute_adds_a_resonance_below_the_notes():
    """The "parasitic" one of Sluchin and Causse, near 77 Hz on a tenor trombone."""
    f = np.arange(20.0, 130.0, 0.25)
    bare = resonances(f, input_impedance(TENOR.bore, f))[0]
    muted = resonances(f, input_impedance(TENOR.bore, f, reflectance=bell_waves(TENOR.bore, f, mute=TENOR.mutes["straight"])[0]))[0]
    assert len(bare) == 2 and len(muted) == 3 and 55 < muted[1] < 85


@pytest.mark.parametrize("mute, opening", [("straight", 0.0), ("cup", 0.0), ("harmon", 0.0), ("plunger", 0.0)])
def test_the_loop_has_the_impedance_of_the_muted_bore(mute, opening):
    air, n = TRUMPET.air, FS
    route = TRUMPET.ways[TRUMPET.muted_row(70 - TRUMPET.lowest, mute, opening)][2]
    voice = Voice(air, 0.012, 0.0)
    voice.state[1][4], voice.state[1][kernel.Y] = 1.0, -1e-3
    controls = np.zeros((kernel.CONTROLS, n // kernel.HOP + 1))
    controls[kernel.LIP_FREQUENCY], controls[kernel.LIP_MASS], controls[kernel.LIP_Q], controls[kernel.LIP_OPENING] = 100, 1, 5, -1e-3
    controls[kernel.DELAY_A] = air.delays[route]
    cup = voice.render(controls, np.full((2, controls.shape[1]), route, np.int64))[1]
    f = np.fft.rfftfreq(n, 1 / FS)[200:1200]
    measured = np.abs(np.fft.rfft(cup)[200:1200]) / FS / TRUMPET.bore.compliance
    expected = np.abs(input_impedance(TRUMPET.bore, f, TRUMPET.routes[route], reflectance=bell_waves(TRUMPET.bore, f, mute=TRUMPET.mutes[mute], opening=opening)[0]))
    (a, _), (b, _) = resonances(f, measured), resonances(f, expected)
    assert len(a) == len(b) and np.max(np.abs(1200 * np.log2(a / b))) < 15


@pytest.mark.parametrize("name, mute", ALL)
def test_every_note_speaks_in_tune(name, mute):
    player, instrument = PLAYERS[name], FILES[name][1]

    def one(item):
        note = Note(0, 1.3, item[0], item[1], mute=mute, opening=item[2])
        x = player.render([note])[0]
        held = x[int(0.9 * FS):int(1.2 * FS)]
        f = instrument.frequency(note.pitch)
        found, steady = measure.pitch(held, FS, f)
        return measure.cents(max(found, 1.0), f), steady, measure.level_db(held) - instrument.level_db(note.pitch, note.layer, player._row(note))
    first = list(FILES).index(name) % 2
    items = [(pitch, layer, opening) for k, pitch in enumerate(instrument.notes) for layer in ((0, 4), (2,))[(k + first) % 2]
             for opening in ((0.0, 0.4) if mute == "plunger" else (0.0,))]
    off, steady, level = run(one, items).T
    assert np.max(np.abs(off)) < 10 and np.min(steady) > 0.9
    assert np.max(np.abs(level)) < (16 if mute == "plunger" else 2)


def test_each_mute_has_its_colour():
    def one(item):
        pitch, mute = item
        held = PLAYERS["trumpet_bb"].render([Note(0, 1, pitch, 2, mute=mute)])[0][int(0.5 * FS):int(0.9 * FS)]
        return measure.level_db(held), measure.centroid(held, FS)
    pitches = range(68, 83, 2)
    level, bright = (np.median(run(one, [(p, m) for m in ("", "straight", "cup", "harmon", "plunger") for p in pitches])[:, k].reshape(5, -1), axis=1) for k in (0, 1))
    assert np.all(level[1:] < level[0] - 3) and np.argmin(level) == 3
    assert bright[1] > 1.2 * bright[0] and bright[3] > bright[1] and bright[4] < 0.8 * bright[0]


def test_a_wah_opens_the_sound_and_keeps_the_pitch():
    note = Note(0, 1.6, 65, 2, "tenuto", mute="plunger", opening=(0.0, 1.0))
    x = PLAYERS["trumpet_bb"].render([note])[0]
    parts = [x[int(a * FS):int((a + 0.2) * FS)] for a in (0.1, 0.5, 0.9, 1.3)]
    assert np.all(np.diff([measure.centroid(p, FS) for p in parts]) > 40)
    f = TRUMPET.frequency(65)
    assert max(abs(measure.cents(measure.pitch(p, FS, f)[0], f)) for p in parts) < 10
    by_hand = PLAYERS["trumpet_bb"].render([replace(note, opening=0.0)], hand=([0.0, note.duration], [0.0, 1.0]))[0]
    assert np.sqrt(np.mean((by_hand - x) ** 2)) < 0.1 * np.sqrt(np.mean(x ** 2))


def test_the_plunger_does_not_click():
    x = PLAYERS["trumpet_bb"].render([Note(0, 0.6, 70, 2, "legato", mute="plunger", opening=0.0), Note(0.6, 0.6, 70, 2, "legato", mute="plunger", opening=1.0),
                                      Note(1.2, 0.6, 70, 2, mute="plunger", opening=0.0)])[0]
    wave = np.abs(x)
    held = max(wave[int(0.4 * FS):int(0.55 * FS)].max(), wave[int(0.9 * FS):int(1.1 * FS)].max())
    assert wave[int(0.5 * FS):int(1.75 * FS)].max() < 1.5 * held


def test_notes_without_a_mute_do_not_hear_that_there_are_mutes():
    _, instrument, calibration = FILES["trumpet_bb"]
    notes = [Note(0, 0.4, 62), Note(0.4, 0.4, 70, 3, "legato"), Note(0.8, 0.4, 72, 3)]
    bare = replace(instrument, mutes={})
    assert len(bare.ways) == 33 and len(bare.routes) == 7
    alone, among = (Player(i, calibration, CALM).render(notes)[0] for i in (bare, instrument))
    assert np.max(np.abs(alone - among)) < 1e-6 * np.max(np.abs(alone))


def test_changing_the_mute_takes_the_tongue():
    line = [Note(0, 0.5, 65, 2, "legato"), Note(0.5, 0.5, 67, 2, "legato", mute="cup"), Note(1, 0.5, 69, 2, mute="cup")]
    assert [s.slurred for s in segments(line)] == [False, False, True]
    x, refused = PLAYERS["trumpet_bb"].render([*line, Note(1.5, 0.5, 70, mute="plunger", opening=1.0), Note(2, 0.5, 70)])
    assert not refused and np.all(np.isfinite(x))


def test_what_cannot_be_muted_is_refused():
    horn, tuba = PLAYERS["horn_double"], PLAYERS["tuba_bb"]
    for player, note in ((horn, Note(0, 0.2, 60, stopped=True, mute="straight")), (horn, Note(0, 0.2, 60, mute="cup")), (tuba, Note(0, 0.2, 40, mute="harmon"))):
        assert player.render([note])[1] == [note]


@pytest.mark.parametrize("mute, opening", [("plunger", 0.0), ("cup", 0.0)])
def test_a_muted_glissando(mute, opening):
    notes = [Note(0, 0.8, 53, 2, "glissando", mute=mute, opening=opening), Note(0.8, 0.8, 57, 2, mute=mute, opening=opening)]
    player = PLAYERS["trombone_tenor"]
    x = player.render(notes)[0]
    assert not player.broken_glissandos(notes)
    f = TENOR.frequency(57, 0, player._ways(player._line(notes)[0])[0][1])
    found, steady = measure.pitch(x[int(1.1 * FS):int(1.4 * FS)], FS, f)
    assert steady > 0.9 and abs(measure.cents(found, f)) < 10


@pytest.mark.parametrize("change, message", [({"bucket": {}}, "unknown mute"), ({"straight": {"length_m": 9.0}}, "Straight"), ([], "by name")])
def test_a_wrong_mute_is_refused(change, message):
    library = Library()
    doc = library.load("instrument", "tuba_bb")
    mutes = doc["parameters"]["mutes"]
    doc["parameters"]["mutes"] = change if isinstance(change, list) else mutes | {k: mutes.get(k, {}) | v for k, v in change.items()}
    with pytest.raises(PresetError, match=message):
        library.build(doc)
