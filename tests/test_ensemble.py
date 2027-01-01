"""Ensembles: who plays what, how two players differ, where they sit and where their bells point."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import lfilter

from vibebrass.acoustics.paths import image_sources, mirrors
from vibebrass.acoustics.scene import ROOMS
from vibebrass.calibration import measure
from vibebrass.dsp.air_column import FS
from vibebrass.performance.ensemble import LATEST, Ensemble, Musician, Part
from vibebrass.performance.player import Note, Player, Style, segments
from vibebrass.performance.stage import BELLS, LAYOUTS, Bell, Placed, Seat, behind, bell_axis, on_stage, seats, share_of_axis
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.ensembles import fitted, room_values
from vibebrass.presets.library import Library
from vibebrass.wav import RATE

TRUMPET, TENOR, HORN, TUBA = (instrument_file.read(container.FOLDER / f"{n}.vbinst")[1:] for n in ("trumpet_bb", "trombone_tenor", "horn_double", "tuba_bb"))
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)
ROOM = ROOMS["chamber_hall"]
SETUP = Library().build(Library().load("microphones", "chamber_ortf"))
CONDUCTOR = (ROOM.width / 2, 0.3 * ROOM.length)


def noise(n=9600):
    return np.random.default_rng(0).standard_normal(n)


def placed(seat, bell=BELLS["valved"], x=None):
    x = noise() if x is None else x
    return Placed(x, behind(x, 0.0615), seat, bell)


def sound(players, **kw):
    return on_stage(ROOM, SETUP, CONDUCTOR, players, 0.5, **kw)


def test_each_musician_plays_its_channel():
    parts = {1: [Note(0, 0.6, 70)], 2: [Note(0, 0.6, 58)], 3: [Note(0, 0.6, 53)], 7: [Note(0, 0.6, 60)]}
    out = Ensemble([Musician(*TRUMPET, 1, CALM), Musician(*TENOR, 2, CALM), Musician(*HORN, 3, CALM), Musician(*TUBA, 4, CALM)]).play(parts)
    for (instrument, pitch), p in zip(((TRUMPET[0], 70), (TENOR[0], 58), (HORN[0], 53)), out.players):
        f = instrument.frequency(pitch)
        found, _ = measure.pitch(p.ahead[int(0.25 * RATE):int(0.5 * RATE)], RATE, f)
        assert abs(measure.cents(found, f)) < 8
    assert out.unheard == (7,) and not out.refused
    assert not out.players[3].ahead.any()               # nothing on its channel


def test_what_cannot_be_played_is_reported_as_it_was_written():
    low, slide = Note(0.5, 0.3, 30), Note(1.0, 0.4, 70, articulation="glissando")
    out = Ensemble([Musician(*TRUMPET, 1), Musician(*TUBA, 2)]).play({1: [Note(0, 0.3, 70), low, slide, Note(1.4, 0.3, 72)], 2: [Note(0, 0.3, 40)]})
    assert out.refused == {0: [low]} and out.broken == {0: [slide]}


def test_an_ensemble_is_checked():
    one = Musician(*TRUMPET, 1)
    for wrong in ([], [replace(one, channel=0)], [replace(one, channel=1000)]):
        with pytest.raises(ValueError):
            Ensemble(wrong)
    with pytest.raises(ValueError, match="layout"):
        Ensemble([one], "circle")


@pytest.mark.parametrize("count", [2, 4, 8])
def test_a_unison_is_close_but_not_the_same(count):
    e = Ensemble([Musician(*TRUMPET, 1, Style(vibrato_cents=10))] * count)
    tunings = np.sort([s.tuning for s in e.styles])
    assert 3 < tunings[-1] - tunings[0] < 16
    assert len({s.seed for s in e.styles}) == len({s.vibrato_phase for s in e.styles}) == count
    # The slurs, the order and the silences of the part are kept, at any speed.
    notes = [Note(0.05 * k, 0.05, 60 + k % 5, articulation="legato") for k in range(40)] + [Note(3, 0.5, 70), Note(3.4, 1, 72), Note(4.6, 0.2, 65)]
    written = segments(notes)
    for k in range(count):
        own = e._own(k, Part(notes, breath=([0, 1, 5], [-1, 3, -1])))
        played = segments(own.notes)
        assert [(s.note.pitch, s.slurred) for s in played] == [(s.note.pitch, s.slurred) for s in written]
        late = [a.start - b.start for a, b in zip(own.notes, notes)]
        assert 0.001 < np.max(np.abs(late)) <= LATEST + 1e-9 and own.notes[0].start >= 0
        assert own.breath[1][0] == own.breath[1][2] == -1


def test_without_human_differences_the_parts_are_exact():
    e, part = Ensemble([Musician(*TRUMPET, 1)] * 3, human=0), Part([Note(0, 1, 70)])
    assert all(s.tuning == 0 and s.brightness == 0 and s.vibrato_phase == 0 for s in e.styles)
    assert e._own(1, part) is part


def test_the_same_ensemble_plays_the_same():
    a, b = (Ensemble([Musician(*TRUMPET, 1)] * 2).play({1: [Note(0, 0.3, 70)]}).players for _ in range(2))
    assert np.array_equal(a[0].ahead, b[0].ahead) and not np.allclose(a[0].ahead[5000:10000], a[1].ahead[5000:10000], atol=0.1)


def test_tuning_moves_the_note():
    f = TRUMPET[0].frequency(70)
    for cents in (-15, 15):
        out, _ = Player(*TRUMPET, replace(CALM, tuning=cents)).render([Note(0, 0.8, 70)])
        found, _ = measure.pitch(out[len(out) // 3:len(out) // 2], 96000, f)
        assert measure.cents(found, f) == pytest.approx(cents, abs=3)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_places(layout):
    for count in range(1, 9):
        found = seats(layout, count, 1.3)
        at = np.array([(s.x, s.y) for s in found])
        assert len(found) == count and abs(at[:, 0].mean()) < (0.7 if layout == "two_rows" or layout == "square" else 1e-9)
        apart = [np.hypot(*(a - b)) for k, a in enumerate(at) for b in at[k + 1:]]
        assert min(apart, default=9) > 1.1 and at[:, 1].max() < 0      # nobody on top of another, nor behind the conductor
        for x, y in at:         # inside the hall
            assert 0.5 < CONDUCTOR[0] + x < ROOM.width - 0.5 and CONDUCTOR[1] + y > 0.5


def test_four_players_in_a_square_and_an_arc():
    at = {(round(s.x, 2), round(s.y, 2)) for s in seats("square", 4, 2.0)}
    assert at == {(-1, -1.5), (1, -1.5), (-1, -3.8), (1, -3.8)}
    for s in seats("arc", 5, 1.3):                      # everyone looks at the conductor
        r = np.hypot(s.x, s.y)
        assert bell_axis(Bell(0, 0, 1), s) == pytest.approx([-s.x / r, -s.y / r, 0], abs=1e-9)


def test_many_players_have_their_places():
    """In several arcs, closer or with the conductor further away when the room asks for it. A smaller ensemble stands as it did."""
    for space, room in ROOMS.items():
        for layout, count in (("arc", 11), *((("square", 11), ("two_rows", 11), ("line", 11), ("line", 14), ("arc", 40), ("square", 40)) if space != "small_room" else ())):
            values, spacing = fitted(space, layout, count, 1.0 if space == "small_room" else 1.3)
            x, y = values["conductor_m"]
            at = np.array([(x + s.x, y + s.y) for s in seats(layout, count, spacing)])
            assert len(at) == count and at.min() > 0.2 and (at < np.array(room.size[:2]) - 0.2).all(), (space, layout, count)
            assert min(np.hypot(*(a - b)) for k, a in enumerate(at) for b in at[k + 1:]) > 0.7 and y <= room.length / 2
    assert fitted("chamber_hall", "arc", 8, 1.3) == (room_values("chamber_hall"), 1.3)
    assert len({round(np.hypot(s.x, s.y), 6) for s in seats("arc", 8)}) == 1 and len({round(np.hypot(s.x, s.y), 6) for s in seats("arc", 9)}) == 2


def test_bells():
    ahead = Seat(0, -2)
    assert bell_axis(BELLS["valved"], ahead)[1] > 0.9 and bell_axis(BELLS["tuba"], ahead)[2] > 0.9
    assert bell_axis(BELLS["horn"], ahead)[1] < -0.8 and bell_axis(BELLS["horn"], ahead)[0] < 0      # behind, to the right of the player: to the left for the hall
    assert share_of_axis([[0, 1, 0], [0, -1, 0]], np.array([0, 1, 0])) == pytest.approx([1, 0])


def test_the_way_from_a_bell_to_an_image_is_that_of_a_mirror():
    source, ear, size = np.array([2.0, 3.0, 1.4]), np.array([6.0, 9.0, 1.8]), (12.0, 20.0, 9.0)
    images, _, order = image_sources(source, size)
    ways = (ear - images) * mirrors()
    k = int(np.flatnonzero((order == 1) & (images[:, 1] == -3.0))[0])       # the wall behind the player
    assert ways[k] == pytest.approx([4, -12, 0.4])
    k = int(np.flatnonzero((order == 1) & (images[:, 2] > 9))[0])           # the ceiling: up
    assert ways[k][2] > 0


def highs(x):
    return np.sum(np.diff(x, axis=1) ** 2)


def test_a_bell_is_brilliant_where_it_points():
    front, side, back = (highs(sound([placed(Seat(0, -1.5, yaw))])[:, :1500]) for yaw in (0, 90, 180))
    assert front > 1.5 * side > 1.5 * back


def test_left_and_right():
    for kind in ("valved", "horn"):
        for layout in LAYOUTS:
            row = seats(layout, 6)
            left, right = min(row, key=lambda s: s.x), max(row, key=lambda s: s.x)
            for seat, louder in ((left, 0), (right, 1)):
                energy = np.sum(sound([placed(seat, BELLS[kind])]) ** 2, axis=1)
                assert energy[louder] > 1.1 * energy[1 - louder], (kind, layout)


def test_players_alone_add_up_to_the_ensemble():
    players = [placed(s, x=noise(4000 + 100 * k)) for k, s in enumerate(seats("two_rows", 8))]
    together = sound(players)
    assert np.allclose(sum(sound(players, only=k) for k in range(8)), together, atol=1e-9 * np.abs(together).max())


def test_the_back_of_a_mute_that_changes():
    e = Ensemble([Musician(*TRUMPET, 1, CALM)], human=0)
    notes = [Note(0, 0.5, 70), Note(0.6, 0.5, 70, mute="harmon")]
    p = e.play({1: notes}).players[0]
    for part, radius in ((slice(5000, 20000), TRUMPET[0].source_radius()), (slice(30000, 50000), TRUMPET[0].source_radius("harmon"))):
        assert np.allclose(p.back[part], behind(p.ahead, radius)[part], atol=1e-9)


def test_the_whole_ensemble_in_unison():
    melody, other = [Note(0, 0.6, 70), Note(0.6, 0.6, 77, articulation="tenuto")], [Note(0, 1, 50)]
    musicians = [Musician(*on, c, CALM) for c, on in enumerate((TRUMPET, HORN, TENOR, TUBA), 1)]
    out = Ensemble(musicians, unison=True).play({2: melody, 3: other})
    assert out.unheard == (3,) and not out.refused
    for p, m, octaves in zip(out.players, musicians, (0, 0, 1, 2)):
        f = m.instrument.frequency(70 - 12 * octaves)
        found, _ = measure.pitch(p.ahead[int(0.25 * RATE):int(0.5 * RATE)], RATE, f)
        assert abs(measure.cents(found, f)) < 12
    tunings = [s.tuning for s in Ensemble(musicians, unison=True).styles]
    assert np.ptp(tunings) > 3                      # spread like any unison


def test_in_unison_what_no_octave_can_reach_is_reported_as_written():
    notes = [Note(0, 0.2, 30), Note(0.2, 0.2, 40), Note(0.4, 0.2, 84), Note(0.6, 0.2, 84)]
    out = Ensemble([Musician(*TRUMPET, 5)], unison=True).play({1: notes})
    assert out.refused == {0: notes[:2]}
    assert not Ensemble([Musician(*TRUMPET, 5)], unison=True).play({}).players[0].ahead.any()


def test_without_the_option_nothing_changes():
    parts = {1: [Note(0, 0.3, 70)], 2: [Note(0, 0.3, 95)]}
    out = Ensemble([Musician(*TRUMPET, 1), Musician(*TRUMPET, 2)]).play(parts)
    assert out.refused == {1: parts[2]}


def loudness(x):
    """dB, of ITU-R BS.1770 without its gate, at 48 kHz. x: [side, sample]."""
    x = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], x)
    return 10 * np.log10(np.sum(np.mean(lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], x) ** 2, axis=-1)))


def test_the_instruments_are_equally_loud():
    """At mf, in a room and without one. The room makes each note louder or softer, so many are needed for the mean; without the gains the instruments are 5 dB apart."""
    heard, dry = [], []
    for one in (TRUMPET, TENOR, HORN, TUBA):
        low, high = one[0].lowest, one[0].highest
        notes = [Note(0.45 * k, 0.38, p, 2) for k, p in enumerate(range(low + 3, high - 2, 2))]
        every = Ensemble([Musician(*one, c, CALM) for c in range(1, 4)], human=0).play({1: notes, 3: notes})
        heard.append(np.mean([loudness(every.in_room(ROOM, SETUP, CONDUCTOR, 0.0, k)) for k in (0, 2)]))
        dry.append(loudness(every.players[0].ahead[None]) + every.players[0].bell.dry_db)
    assert np.ptp(heard) < 2.2 and np.ptp(dry) < 1.6, (heard, dry)


def test_a_held_note_hardly_wavers():
    for one in (TRUMPET, TENOR, HORN, TUBA):
        pitch = (one[0].lowest + one[0].highest) // 2
        x = Player(*one).render([Note(0, 2.4, pitch, 2)])[0][int(0.4 * FS):int(2.2 * FS)]
        level = [measure.level_db(part) for part in np.array_split(x, 36)]
        assert 0.05 < np.std(level) < 0.3


def test_the_humanisation_is_adjustable():
    notes = [Note(0.5 * k, 0.4, 70) for k in range(30)]

    def late(ensemble, k):
        return np.array([a.start - b.start for a, b in zip(ensemble._own(k, Part(notes)).notes, notes)])[1:]
    one, three = (Ensemble([Musician(*TRUMPET, 1)] * 3, human=h) for h in (1, 3))
    assert np.std(late(three, 0)) == pytest.approx(3 * np.std(late(one, 0)), rel=0.05)
    assert np.ptp([s.tuning for s in three.styles]) == pytest.approx(3 * np.ptp([s.tuning for s in one.styles]))
    # Each musician is late or early on its own.
    assert abs(np.corrcoef(late(one, 0), late(one, 1))[0, 1]) < 0.5
    # The same with a voice each, and when the whole ensemble is put in unison.
    for more in (dict(), dict(unison=True)):
        voices = Ensemble([Musician(*TRUMPET, c) for c in (1, 2, 3)], human=3, **more)
        assert np.array_equal(late(voices, 1), late(three, 1)) and len({s.tuning for s in voices.styles}) == 3


def test_the_players_of_a_unison_are_not_together():
    """Neither at the beginnings, the first one included, nor at the ends; and more or less so as the humanisation asks."""
    notes = [Note(0.9 * k, 0.6, 70) for k in range(20)]
    apart = []
    for human in (0, 1, 2, 3):
        e = Ensemble([Musician(*TRUMPET, 1)] * 4, human=human)
        own = [e._own(k, Part(notes)).notes for k in range(4)]
        starts, ends = (np.ptp([[f(n) for n in o] for o in own], axis=0) for f in (lambda n: n.start, lambda n: n.start + n.duration))
        lengths = np.ptp([[n.duration for n in o] for o in own], axis=0)
        apart.append(np.median(starts))
        if human:
            assert 0.018 < apart[-1] / human < 0.045 and starts.min() > 0.002 and np.median(ends) > 0.018 and np.median(lengths) > 0.01
        else:
            assert not starts.any() and not ends.any()
    assert apart == sorted(apart)


def test_a_wrong_humanisation_is_refused():
    for wrong in (-0.1, 3.1, float("nan")):
        with pytest.raises(ValueError, match="humanisation"):
            Ensemble([Musician(*TRUMPET, 1)], human=wrong)
