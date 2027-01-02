"""The trumpet as delivered: every note speaks, in tune, at every dynamic, and the player does what the notes ask."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.calibration.notes import calibrate
from vibebrass.dsp.air_column import FS
from vibebrass.model.instrument import VALVES, OutOfRange
from vibebrass.performance.player import Note, Player, Style, layer_of_controller, segments, shelf
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.library import Library

DOC, TRUMPET, CALIBRATION = instrument_file.read(container.FOLDER / "trumpet_bb.vbinst")
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)


def play(*notes, style=CALM, **kw):
    return Player(TRUMPET, CALIBRATION, style).render(notes, **kw)[0]


def cents(x, begin, end, pitch, equal=0.0, least=0.95):
    f = TRUMPET.frequency(pitch, equal)
    found, steady = measure.pitch(x[int(begin * FS):int(end * FS)], FS, f)
    assert steady > least
    return measure.cents(found, f)


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return list(pool.map(function, items))


def test_the_file_is_that_of_the_preset():
    assert DOC == Library().load("instrument", "trumpet_bb")


@pytest.mark.parametrize("equal", [0.0, 1.0])
def test_every_note_speaks_in_tune_at_every_dynamic(equal):
    """The criterion of the project: E3 to C6, p to f, within 5 cents. Here also pp, ff and fff, and the level."""
    def one(item):
        pitch, layer = item
        x = play(Note(0, 0.8, pitch, layer), style=Style(equal=equal, life=0, breath_noise=0, valve_noise_db=-200))
        return cents(x, 0.45, 0.75, pitch, equal), measure.level_db(x[int(0.45 * FS):int(0.75 * FS)]) - TRUMPET.level_db(pitch, layer)
    found = np.array(run(one, [(p, k) for p in TRUMPET.notes for k in range(6)]))
    assert np.max(np.abs(found[:, 0])) < 5 and np.max(np.abs(found[:, 1])) < 1.5


def test_slurs_reach_the_note():
    def one(item):
        a, b, layer = item
        return cents(play(Note(0, 0.35, a, layer, "legato"), Note(0.35, 0.6, b, layer)), 0.7, 0.9, b)
    some = [(a, b, layer) for a in TRUMPET.notes for b in TRUMPET.notes if 0 < abs(a - b) <= 12 for layer in (1, 3)][::7]
    assert np.max(np.abs(run(one, some))) < 8


def test_loud_is_brighter():
    def one(item):
        x = play(Note(0, 0.8, *item))
        return measure.centroid(x[int(0.45 * FS):int(0.75 * FS)], FS)
    found = np.array(run(one, [(p, k) for p in (52, 60, 70, 77) for k in range(6)])).reshape(4, 6)
    assert np.all(np.diff(found, axis=1) > 0) and np.all(found[:, 4] > 1.8 * found[:, 0])


def test_the_wave_gets_steeper_only_with_brassiness():
    from dataclasses import replace
    air = TRUMPET.air

    def bright(brassiness):
        other = replace(TRUMPET, brassiness=brassiness)
        other.__dict__["air"] = air
        x = Player(other, CALIBRATION, CALM).render([Note(0, 0.8, 58, 4)])[0]
        return measure.centroid(x[int(0.45 * FS):int(0.75 * FS)], FS)
    assert bright(1.0) > 1.3 * bright(0.0)


def test_notes_start_soon_enough():
    def one(pitch):
        return measure.rise_time(play(Note(0, 0.8, pitch))[:int(0.7 * FS)], FS)
    times = run(one, TRUMPET.notes)
    assert max(times) < 0.09 and max(times[70 - TRUMPET.lowest:]) < 0.06


def test_slurs_dip_slightly():
    """Between two notes the level, over 10 ms, goes down a little, which is wanted, without a real hole: against the softer of the two."""
    def one(item):
        a, b, layer = item
        x = play(Note(0, 0.4, a, layer, "legato"), Note(0.4, 0.5, b, layer))
        level = np.sqrt(np.convolve(x * x, np.ones(960) / 960, "same"))
        floor = min(level[int(0.33 * FS)], level[int(0.75 * FS)])
        between = level[int(0.39 * FS):int(0.65 * FS)] / floor
        return np.sum(between < 0.5) / FS, 20 * np.log10(between.min())
    some = [(a, b, layer) for a in TRUMPET.notes for b in TRUMPET.notes if 0 < abs(a - b) <= 12 for layer in (1, 3)][::7]
    holes, dips = np.array(run(one, some)).T
    assert max(holes) < 0.05 and np.percentile(holes, 90) < 0.025 and -10 < np.median(dips) < -5


def test_legato_notes_in_a_row_are_all_slurred():
    """Also when their times, added up, miss each other by a rounding error."""
    row = [Note(3.9 + 0.14 * k, 0.14, 60 + k % 12, articulation="legato") for k in range(40)]
    assert [s.slurred for s in segments(row)] == [False] + 39 * [True]
    assert not any(s.slurred for s in segments([replace(n, articulation="tenuto") for n in row]))


def test_slurs_start_softly():
    """A slurred note grows into its place: nothing at its start much louder than the louder of the two notes."""
    def one(item):
        a, b, layer = item
        x = play(Note(0, 0.4, a, layer, "legato"), Note(0.4, 0.5, b, layer))
        level = np.sqrt(np.convolve(x * x, np.ones(960) / 960, "same"))
        return 20 * np.log10(level[int(0.41 * FS):int(0.65 * FS)].max() / max(level[int(0.33 * FS)], level[int(0.8 * FS)]))
    some = [(a, b, layer) for a in TRUMPET.notes for b in TRUMPET.notes if 0 < abs(a - b) <= 12 for layer in (1, 3)][::7]
    bumps = run(one, some)
    assert max(bumps) < 4.5 and np.percentile(bumps, 90) < 2


def test_slurs_do_not_click():
    """No pulse of the wave stands out where a slurred note takes over."""
    pitches = (65, 68, 70, 71, 72, 75, 72, 70, 68, 70, 72, 70, 68, 65, 63, 65)
    x = np.abs(play(*[Note(0.3 * k, 0.3, p, articulation="legato") for k, p in enumerate(pitches)]))

    def peak(a, b):
        return x[int(a * FS):int(b * FS)].max()
    over = [20 * np.log10(peak(t, t + 0.07) / max(peak(t - 0.06, t - 0.005), peak(t + 0.09, t + 0.15))) for t in 0.3 * np.arange(1, len(pitches))]
    assert max(over) < 2


def test_slurs_are_those_of_a_real_player():
    """Measured on two of them: the lips bend the end of the note before, a valve lets less sound through, and no two slurs are alike."""
    def one(item):
        seed, (a, b) = item
        x = play(Note(0, 0.5, a, 2, "legato"), Note(0.5, 0.5, b, 2), style=Style(seed=seed, breath_noise=0, valve_noise_db=-200))
        found = [cents(x, t, t + 0.02, a, least=0.9) for t in (0.4, 0.474)]        # the note fades there
        level = np.sqrt(np.convolve(x * x, np.ones(960) / 960, "same"))
        return (found[1] - found[0]) * np.sign(b - a), 20 * np.log10(level[int(0.47 * FS):int(0.56 * FS)].min() / min(level[int(0.4 * FS)], level[int(0.8 * FS)]))
    valve, leap = ((70, 68), (75, 77), (62, 60)), ((72, 65), (70, 77), (69, 64))
    assert all(len({TRUMPET.ways[n - TRUMPET.lowest][1] for n in pair}) == 1 for pair in valve)
    found = np.array(run(one, [(seed, pair) for pair in (*valve, *leap) for seed in range(8)])).reshape(6, 8, 2)
    bends, dips = np.moveaxis(found, 2, 0)
    assert np.median(bends[3:]) > 15 and np.median(bends[[0, 2]]) > 6
    assert -10 < np.median(dips[:3]) < -4 and np.all(np.std(dips[:3], axis=1) > 0.8) and np.median(np.std(dips[3:], axis=1)) > 0.8


def test_natural_intonation_and_fingering():
    assert [TRUMPET.fingering(p) for p in (52, 58, 65, 74, 82, 84)] == [(2, 6), (2, 0), (3, 0), (5, 0), (8, 0), (9, 0)]
    assert VALVES[TRUMPET.fingering(60)[1]] == (1, 3)
    assert TRUMPET.natural_cents(74) == pytest.approx(-13.7, abs=0.1)       # 5th harmonic
    assert TRUMPET.natural_cents(65) == pytest.approx(2.0, abs=0.1)         # 3rd
    assert 5 < TRUMPET.natural_cents(60) < 20 < TRUMPET.natural_cents(52) + 5     # short valve combinations are sharp
    assert TRUMPET.frequency(74, equal=1.0) == pytest.approx(587.33, abs=0.01)


def test_notes_out_of_range_are_refused_and_reported():
    low, good, high = Note(0, 0.2, 51), Note(0.2, 0.2, 60), Note(0.4, 0.2, 85)
    x, refused = Player(TRUMPET, CALIBRATION, CALM).render([low, good, high])
    assert refused == [low, high] and x.any()
    x, refused = Player(TRUMPET, CALIBRATION, CALM).render([low])
    assert refused == [low] and not x.any()
    with pytest.raises(OutOfRange):
        TRUMPET.fingering(51)


def test_last_note_wins_and_the_one_before_comes_back():
    a, b = Note(0, 1.0, 60, articulation="legato"), Note(0.3, 0.3, 64, articulation="legato")
    line = segments([a, b])
    assert [(s.note.pitch, s.slurred) for s in line] == [(60, False), (64, True), (60, True)]
    assert [s.start for s in line] == pytest.approx([0, 0.3, 0.6])
    apart = segments([Note(0, 0.5, 60), Note(0.5, 0.5, 62)])
    assert [s.slurred for s in apart] == [False, False]
    touching = segments([Note(0, 0.5, 60, articulation="tenuto"), Note(0.5, 0.5, 62)])
    assert [s.slurred for s in touching] == [False, False]
    twice = segments([Note(0, 0.5, 60, articulation="legato"), Note(0.5, 0.5, 60)])
    assert len(twice) == 2


def test_breath_gives_the_level_and_does_not_start_notes():
    assert layer_of_controller(0) == -1 and layer_of_controller(127) == 5 and layer_of_controller(0.6 * 127) == pytest.approx(2)
    x = play(Note(0, 2.0, 70), breath=([0.0, 0.9, 1.0, 2.0], [3.0, 3.0, -1.0, -1.0]))
    assert measure.level_db(x[int(0.5 * FS):int(0.8 * FS)]) == pytest.approx(TRUMPET.level_db(70, 3), abs=1)
    assert np.max(np.abs(x[int(1.4 * FS):])) < 0.01 * np.max(np.abs(x))
    assert not play(breath=([0.0, 1.0], [3.0, 3.0]), tail=1.0).any()


def test_vibrato_follows_the_wheel():
    def spread(**kw):
        x = play(Note(0, 2.0, 70), style=Style(life=0, vibrato_cents=30, **kw.pop("style", {})), **kw)
        return np.ptp([cents(x, t, t + 0.04, 70) for t in np.arange(1.0, 1.7, 0.02)])
    assert spread(wheel=([0, 2], [0, 0])) < 5
    assert 35 < spread(wheel=([0, 2], [1, 1])) < 75
    assert 35 < spread(style={"automatic_vibrato": True}) < 75


def test_noises_are_discreet_and_can_be_removed():
    notes = [Note(0, 0.5, 60, 2), Note(0.7, 0.5, 65, 2)]
    clean = play(*notes)
    knocks = play(*notes, style=Style(life=0, breath_noise=0)) - clean
    level = 20 * np.log10(np.abs(knocks).max() / np.abs(clean).max())
    assert -60 < level < -25


def test_the_same_seed_plays_the_same():
    notes = [Note(0, 0.3, 65)]
    a, b, c = (play(*notes, style=Style(seed=s)) for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_shelf():
    n = 1 << 14
    h = np.zeros(n)
    h[0] = 1
    db = 20 * np.log10(np.abs(np.fft.rfft(shelf(h, 7.0))))
    f = np.fft.rfftfreq(n, 1 / FS)
    assert db[f < 50] == pytest.approx(0, abs=0.05)
    assert db[np.argmin(abs(f - 2000))] == pytest.approx(3.5, abs=0.2) and db[-1] == pytest.approx(7, abs=0.05)


def test_calibration_of_one_note_from_nothing():
    found = calibrate(TRUMPET, notes=[70], layers=[1, 3])
    k = 70 - TRUMPET.lowest
    assert np.allclose(found.pressure[0], CALIBRATION.pressure[k, [1, 3]], rtol=0.05)
    assert np.max(np.abs(found.error_cents)) < 1.5


def test_a_fast_slurred_scale_has_no_holes():
    """Several performances: the small wavering of the player changes how each note takes over from the one before."""
    up = [58, 60, 62, 63, 65, 67, 69, 70, 72, 74, 75, 77, 79, 81, 82]
    notes = [Note(0.14 * k, 0.14, p, articulation="legato") for k, p in enumerate(up + up[-2::-1])]

    def one(seed):
        x = play(*notes, style=Style(seed=seed))
        level = np.sqrt(np.convolve(x * x, np.ones(960) / 960, "same"))[int(0.1 * FS):int(3.9 * FS)]
        quiet = np.diff(np.r_[0, level < 0.4 * np.median(level), 0].astype(int))
        return max(np.flatnonzero(quiet < 0) - np.flatnonzero(quiet > 0), default=0) / FS
    assert max(run(one, range(1, 9))) < 0.03
