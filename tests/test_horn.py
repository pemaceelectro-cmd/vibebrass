"""The double horn as delivered: the fingerings of both sides, every note in tune, the hand in the bell, and slurs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.dsp.air_column import FS
from vibebrass.model.bore import bell_waves, input_impedance, resonances
from vibebrass.model.instrument import THUMB
from vibebrass.performance.player import Note, Player, Style
from vibebrass.performance.stage import all_around, behind
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.fields import PresetError
from vibebrass.presets.library import Library

DOC, HORN, CALIBRATION = instrument_file.read(container.FOLDER / "horn_double.vbinst")
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)
PLAYER = Player(HORN, CALIBRATION, CALM)
STOPPED = range(HORN.stopped_lowest, HORN.stopped_highest + 1)
F_SIDE, B_FLAT_SIDE = 43.654, 58.270


def cents(x, begin, end, f, least=0.9):
    found, steady = measure.pitch(x[int(begin * FS):int(end * FS)], FS, f)
    assert steady > least
    return measure.cents(found, f)


def level(x):
    return np.sqrt(np.convolve(x * x, np.ones(1920) / 1920, "same"))


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return np.array(list(pool.map(function, items)))


def sounding(note):
    return HORN.frequency(note.pitch, 0, PLAYER._row(note))


def test_the_file_is_that_of_the_preset():
    assert DOC == Library().load("instrument", "horn_double")


def test_fingerings_are_those_of_a_double_horn():
    def fingers(note):
        harmonic, route = HORN.fingering(note)
        return harmonic, HORN.pressed(route)
    assert fingers(60) == (6, set())                    # written G4: F side, open
    assert fingers(57) == (5, set()) and fingers(58) == (6, {1})
    assert fingers(61) == (6, {THUMB, 2, 3})            # written A flat 4: the first on the B flat side
    assert fingers(65) == (6, {THUMB}) and fingers(77) == (12, {THUMB})
    assert fingers(46) == (2, {THUMB}) and fingers(47) == (3, {2}) and fingers(41) == (2, set())
    harmonic, route = HORN.ways[HORN.stopped_row(61)][1:]
    assert (harmonic, HORN.pressed(route), HORN.stopped(route)) == (6, set(), True)        # a semitone above the fingering, on the F side


def test_both_sides_make_a_harmonic_series_and_the_hand_raises_it_by_a_semitone():
    f = np.arange(35.0, 850.0, 0.5)
    bore, hand = HORN.bore, HORN.hand

    def series(extra, stopped):
        return resonances(f, input_impedance(bore, f, extra, reflectance=bell_waves(bore, f, hand, stopped)[0]))[0]

    def offsets(found, f0, numbers):
        return np.array([1200 * np.log2(found[np.argmin(abs(found - n * f0))] / (n * f0)) for n in numbers])
    short, long, closed = series(0, False), series(HORN.long_tube, False), series(HORN.long_tube, True)
    assert np.ptp(offsets(short, B_FLAT_SIDE, range(3, 11))) < 30 and np.ptp(offsets(long, F_SIDE, range(3, 11))) < 30
    up = offsets(closed, F_SIDE * 2 ** (1 / 12), (4, 5, 6, 8, 9, 10)) - offsets(long, F_SIDE, (4, 5, 6, 8, 9, 10))
    assert np.max(np.abs(up)) < 50


@pytest.mark.parametrize("stopped", [False, True])
def test_every_note_speaks_in_tune_and_soon(stopped):
    def one(item):
        note = Note(0, 1.1, *item, stopped=stopped)
        x = PLAYER.render([note])[0]
        held = x[int(0.7 * FS):int(FS)]
        return (cents(x, 0.7, 1.0, sounding(note)), measure.level_db(held) - HORN.level_db(note.pitch, note.layer, PLAYER._row(note)),
                measure.rise_time(x[:int(FS)], FS), measure.centroid(held, FS))
    found = run(one, [(p, k) for p in (STOPPED if stopped else HORN.notes) for k in (0, 2, 4)])
    assert np.max(np.abs(found[:, 0])) < 4 and np.max(np.abs(found[:, 1])) < 2 and np.max(found[:, 2]) < 0.14
    bright = found[:, 3].reshape(-1, 3)
    # On the horn of TinySOL, 1.0 to 1.3 above E4, 1.5 to 2 for most notes below.
    assert np.all(bright[:, 2] > 1.2 * bright[:, 0]) and (stopped or np.median(bright[:, 2] / bright[:, 0]) > 1.5)


def test_the_hand_makes_the_sound_softer_and_metallic():
    def one(item):
        pitch, stopped = item
        held = PLAYER.render([Note(0, 1, pitch, 3, stopped=stopped)])[0][int(0.5 * FS):int(0.9 * FS)]
        return measure.level_db(held), measure.centroid(held, FS)
    opened, closed = (run(one, [(p, s) for p in STOPPED[::3]]) for s in (False, True))
    assert np.all(closed[:, 0] < opened[:, 0] - 8) and np.all(closed[:, 1] > 1.5 * opened[:, 1])


def test_what_cannot_be_stopped_is_refused():
    wrong = [Note(0, 0.2, HORN.stopped_lowest - 1, stopped=True), Note(0.3, 0.2, HORN.highest, stopped=True), Note(0.6, 0.2, HORN.highest + 1)]
    out, refused = PLAYER.render([*wrong, Note(1, 0.2, 60)])
    assert refused == wrong and out.any()
    trumpet = Player(*instrument_file.read(container.FOLDER / "trumpet_bb.vbinst")[1:], CALM)
    note = Note(0, 0.2, 70, stopped=True)
    assert trumpet.render([note])[1] == [note]


def slur(first, second):
    """(cents, s of hole, dB of bump, dB of click) of two slurred notes."""
    x = PLAYER.render([first, second])[0]
    loud, wave, at = level(x), np.abs(x), second.start

    def peak(a, b):
        return wave[int((at + a) * FS):int((at + b) * FS)].max()
    before, after = loud[int((at - 0.08) * FS)], loud[int((at + 0.55) * FS)]
    near = loud[int((at - 0.01) * FS):int((at + 0.4) * FS)]
    return (cents(x, at + 0.4, at + 0.6, sounding(second)), np.sum(near < 0.5 * min(before, after)) / FS, 20 * np.log10(near.max() / max(before, after)),
            20 * np.log10(peak(0, 0.08) / max(peak(-0.1, -0.01), peak(0.3, 0.6))))


def test_slurs_reach_the_note_and_start_softly():
    off, holes, bumps, clicks = run(lambda i: slur(Note(0, 0.7, i[0], i[2], "legato"), Note(0.7, 0.7, i[1], i[2])),
                                    [(a, b, k) for a in HORN.notes for b in HORN.notes if 0 < abs(a - b) <= 12 for k in (1, 3)][::11]).T
    assert np.max(np.abs(off)) < 10          # a high note may still be settling
    assert np.percentile(holes, 90) < 0.07 and np.percentile(bumps, 90) < 2 and np.percentile(clicks, 90) < 3


@pytest.mark.parametrize("first, second", [(True, True), (True, False), (False, True)])
def test_slurs_with_the_hand(first, second):
    items = [(a, b, k) for a in STOPPED for b in (a - 5, a - 2, a + 1, a + 4) if b in STOPPED for k in (1, 3)][::3]
    off, _, bumps, _ = run(lambda i: slur(Note(0, 0.7, i[0], i[2], "legato", first), Note(0.7, 0.7, i[1], i[2], stopped=second)), items).T
    assert np.max(np.abs(off)) < 10 and np.max(bumps) < 6


def test_a_slurred_scale_has_no_click_and_no_hole():
    up = [50, 52, 53, 55, 57, 58, 60, 62, 64, 65, 67, 69, 70, 72]
    line = up + up[-2::-1]

    def one(seed):
        x = Player(HORN, CALIBRATION, Style(seed=seed, breath_noise=0, valve_noise_db=-200)).render(
            [Note(0.25 * k, 0.25, p, articulation="legato") for k, p in enumerate(line)])[0]
        wave = np.abs(x)

        def peak(a, b):
            return wave[int(a * FS):int(b * FS)].max()
        over = [20 * np.log10(peak(t, t + 0.07) / max(peak(t - 0.06, t - 0.005), peak(t + 0.09, t + 0.245))) for t in 0.25 * np.arange(1, len(line))]
        loud = np.sqrt(np.convolve(x * x, np.ones(960) / 960, "same"))[int(0.15 * FS):int((0.25 * len(line) - 0.05) * FS)]
        quiet = np.diff(np.r_[0, loud < 0.4 * np.median(loud), 0].astype(int))
        return max(over), max(np.flatnonzero(quiet < 0) - np.flatnonzero(quiet > 0), default=0) / FS
    clicks, holes = run(one, range(1, 7)).T
    assert max(clicks) < 3 and max(holes) < 0.06


@pytest.mark.parametrize("stopped", [False, True])
def test_short_and_accented_notes_are_as_loud_as_the_others(stopped):
    def one(item):
        x = PLAYER.render([Note(0, 0.3, *item, stopped=stopped)])[0]
        energy = np.cumsum(x * x)
        return 10 * np.log10(np.max(energy[4800:] - energy[:-4800]) / 4800)
    items = [(pitch, layer) for pitch in (STOPPED if stopped else HORN.notes)[::4] for layer in (1, 3)]
    loud = {a: run(one, [(*i, a) for i in items]) for a in ("normal", "accent", "staccato", "staccatissimo")}
    assert np.all(np.abs(loud["staccato"] - loud["normal"]) < 2.7) and np.all(np.abs(loud["staccatissimo"] - loud["normal"]) < 3.2)
    assert np.all(loud["accent"] > loud["normal"] + 0.5)


def test_a_bell_is_duller_from_behind():
    x = np.zeros(4096)
    x[2048] = 1
    ahead, around, back = (np.abs(np.fft.rfft(y))[[20, 400]] for y in (x, all_around(x, 0.155), behind(x, 0.155)))
    assert back[0] > 0.7 * ahead[0] and back[1] < around[1] < ahead[1]


def test_the_stopped_range_is_checked():
    library = Library()
    doc = library.load("instrument", "horn_double")
    doc["parameters"]["horn"]["stopped_lowest"] = 73
    with pytest.raises(PresetError, match="stopped note"):
        library.build(doc)


def test_the_stopped_notes_have_their_own_brassiness():
    """The open ones are mellow; the hand keeps the metal of the whole steepening. Without a value of its own, that of the open notes."""
    def bright(instrument, stopped):
        x = Player(instrument, PLAYER.calibration, PLAYER.style).render([Note(0, 1, 56, 2, stopped=stopped)])[0]
        return measure.centroid(x[int(0.6 * FS):int(0.9 * FS)], FS)
    same = replace(HORN, stopped_brassiness=None)
    same.__dict__["air"] = HORN.air
    assert bright(HORN, True) > 1.4 * bright(same, True) and bright(HORN, False) == bright(same, False)
    doc = Library().load("instrument", "horn_double")
    assert Library().build(doc).stopped_brassiness == 1.0
    del doc["parameters"]["horn"]["stopped_brassiness"]
    assert Library().build(doc).stopped_brassiness is None
