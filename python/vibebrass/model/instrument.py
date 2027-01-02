"""A brass instrument, with three or four valves, a slide, or the two sides of a double horn, and the lips that play it: what to finger, which pitch to expect, how to set the lips."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..dsp import air_column
from .bore import C, Bore, Hand
from .mutes import NAMES as MUTE_NAMES

# Semitones below the open tube -> valves, by number. The usual fingerings: 1 lowers by a tone, 2 by a semitone, 3 by a tone and a half.
VALVES = ((), (2,), (1,), (1, 2), (2, 3), (1, 3), (1, 2, 3))
HARMONICS = (2, 3, 4, 5, 6, 8, 9, 10)               # the 7th is too flat to be used
LAYERS = ("pp", "p", "mf", "f", "ff", "fff")
FF = 4                                  # the rule of the lips goes up to there. Above, each note has its own


class OutOfRange(ValueError):
    """A note that the instrument does not have."""


def equal_frequency(note, a4=440.0):
    return a4 * 2 ** ((np.asarray(note, float) - 69) / 12)


@dataclass(frozen=True)
class Lips:
    """How a player sets the lips, whatever the note.

    With f the note, the lips resonate at a share of f and have a mass per area of `mass` (REFERENCE / f) ** `mass_slope`. They are opened at rest by
    `tension` times the displacement that the pressure of the mouth gives them. The share falls from pp to ff: lower lips open more, for
    a brighter sound."""
    ratio_soft: float = 0.79
    ratio_loud: float = 0.725
    mass: float = 4.0                   # kg/m2, at REFERENCE Hz
    tension: float = 0.25
    quality: float = 12.0
    width: float = 0.012                # m
    mass_slope: float = 1.0             # above 1: heavier lips for the low notes, lighter ones for the high notes
    roundness: float = 0.0              # m, for lips that resonate at REFERENCE Hz, in 1/f: an opening lower than this is also narrower. Soft notes get smoother

    REFERENCE = 233.08

    def settings(self, f, pressure, layer, lift=0.0, sink=0.0):
        """(frequency Hz, opening m, mass per area kg/m2). layer: 0 is pp, 4 is ff, 5 is fff. lift: added to the share for a note that asks for it. sink: taken from it at fff."""
        own = f * (lift - sink * np.maximum(layer - FF, 0) + self.ratio_soft + (self.ratio_loud - self.ratio_soft) * np.minimum(layer, FF) / FF)
        mass = self.mass * (self.REFERENCE / f) ** self.mass_slope
        return own, self.tension * pressure / (mass * (2 * np.pi * own) ** 2), mass


@dataclass(frozen=True)
class Instrument:
    id: str
    name: str
    bore: Bore
    lips: Lips
    open_note: float                    # MIDI note of the fundamental of the open tube, which is not played
    lowest: int
    highest: int
    a4: float = 440.0
    slide_use: float = 0.5              # share of the error of 1+3 and 1+2+3 that the player corrects with the slide of the third valve
    brassiness: float = 1.0             # 1: that of air
    levels_db: tuple = (80.0, 86.0, 92.0, 98.0, 104.0, 110.0)     # sound pressure at 1 m on the axis for each of LAYERS, in the middle of the range
    level_slope_db: float = 2.0         # per octave
    breath_noise: float = 0.02
    valve_noise_db: float = 48.0        # sound pressure at 1 m of a valve that lands
    mutes: dict = field(default_factory=dict)       # name: one of model/mutes.py
    harmonic_cents: tuple = ()          # by which the harmonics, from the 2nd on, are out of tune on this one: two instruments of a kind never are in the same way

    kind = "valved"
    settling = 0.7                      # s, for a note to reach its level by itself: how long the calibration waits
    unaided = 0.7                       # share of that rise that is left once the tongue and the lips help: a short note lasts at least that long

    @property
    def notes(self):
        return range(self.lowest, self.highest + 1)

    @cached_property
    def bare_ways(self):
        """`ways` without a mute."""
        return [(note, *self.fingering(note)) for note in self.notes]

    @property
    def bare_routes(self):
        """`routes` without a mute."""
        return self.valve_lengths

    @cached_property
    def fittings(self):
        """[(mute, opening)], what the bell can hold: nothing first, then each mute. A plunger counts once for each place where it is computed."""
        return [("", 0.0)] + [(name, opening) for name in MUTE_NAMES if name in self.mutes for opening in self.mutes[name].openings]

    @cached_property
    def _mutable(self):
        """Rows of `bare_ways` that a mute can be added to: all, but those with a hand that closes the bell."""
        return [row for row, way in enumerate(self.bare_ways) if not self.stopped(way[2])]

    @cached_property
    def ways(self):
        """[(note, harmonic, route)], every way to play that is calibrated: first the usual one of each note, in order, then the others, then
        the same again with each of the other `fittings`."""
        size = len(self.bare_routes)
        return self.bare_ways + [(note, harmonic, route + k * size) for k in range(1, len(self.fittings))
                                 for note, harmonic, route in (self.bare_ways[row] for row in self._mutable)]

    @cached_property
    def routes(self):
        """m added to the tube, for each response of the bell that is computed: those without a mute, then the same for each of the other `fittings`."""
        return np.tile(self.bare_routes, len(self.fittings))

    def bare(self, row):
        """(row of `bare_ways`, index in `fittings`)."""
        past = row - len(self.bare_ways)
        return (row, 0) if past < 0 else (self._mutable[past % len(self._mutable)], 1 + past // len(self._mutable))

    def muted_row(self, row, mute, opening=0.0):
        """Row of `ways` for a row of `bare_ways` played with a mute, at the nearest of its openings below."""
        if not mute:
            return row
        if mute not in self.mutes:
            raise OutOfRange(f"{self.name}: no {mute} mute")
        if row not in self._mutable:
            raise OutOfRange(f"{self.name}: a hand and a mute cannot share the bell")
        places = [k for k, (name, place) in enumerate(self.fittings) if name == mute and place <= opening + 1e-9]
        return len(self.bare_ways) + (places[-1] - 1) * len(self._mutable) + self._mutable.index(row)

    def fitting(self, route):
        """(mute, opening) of a route."""
        return self.fittings[route // len(self.bare_routes)]

    def source_radius(self, mute=""):
        """m, of what the sound comes out of: the smaller, the less it is sent forward."""
        return self.mutes[mute].source_radius(self.bore) if mute else self.bore.bell_radius

    def pressed(self, route):
        """Numbers of the valves that are down."""
        return self._pressed(route % len(self.bare_routes))

    def _pressed(self, route):
        return set(VALVES[route])

    def beyond(self, row):
        """m, by which the tube of a way is longer than that of its route."""
        return 0.0

    def fingering(self, note):
        """(harmonic, semitones added by the valves): the one that adds the least tube."""
        if not self.lowest <= note <= self.highest or note != int(note):
            raise OutOfRange(f"{self.name}: note {note} is outside {self.lowest} to {self.highest}")
        found = [(round(self.open_note + 12 * np.log2(n)) - note, n) for n in HARMONICS]
        found = [(drop, n) for drop, n in found if 0 <= drop < len(VALVES)]
        if not found:
            raise OutOfRange(f"{self.name}: no fingering for note {note}")
        drop, harmonic = min(found)
        return harmonic, drop

    @cached_property
    def sounding_length(self):
        """m, of the open tube as its harmonics tell it."""
        return C / (2 * float(equal_frequency(self.open_note, self.a4)))

    @cached_property
    def valve_lengths(self):
        """m, for 0 to 6 semitones. The valves 1, 2 and 2+3 are in tune; the other combinations are too short, as on any instrument."""
        exact = self.sounding_length * (2 ** (np.arange(len(VALVES)) / 12) - 1)
        slides = {2: exact[1], 1: exact[2], 3: exact[4] - exact[1]}
        own = np.array([sum(slides[v] for v in valves) for valves in VALVES])
        third = np.array([1 in valves and 3 in valves for valves in VALVES])
        return own + third * self.slide_use * (exact - own)

    def own_cents(self, harmonic):
        """What sets the pitch of this instrument apart from that of whole harmonics."""
        return self.harmonic_cents[harmonic - 2] if harmonic - 2 < len(self.harmonic_cents) else 0.0

    def natural_cents(self, note):
        """Offset from equal temperament: whole harmonics, those of this instrument, and the lengths of the valves."""
        harmonic, drop = self.fingering(note)
        f = harmonic * C / (2 * (self.sounding_length + self.valve_lengths[drop]))
        return 1200 * np.log2(f / equal_frequency(note, self.a4)) + self.own_cents(harmonic)

    def way_cents(self, row):
        """`natural_cents` of a way. A mute does not change what the player aims at."""
        return self.natural_cents(self.ways[row][0])

    def frequency(self, note, equal=0.0, row=None):
        """Hz. equal: 0, the natural pitch of the instrument; 1, equal temperament. row: of `ways`, the usual one by default."""
        cents = self.natural_cents(note) if row is None else self.way_cents(row)
        return float(equal_frequency(note, self.a4) * 2 ** ((1 - equal) * cents / 1200))

    def stopped_row(self, note):
        """Row of `bare_ways` of a note with the hand closing the bell."""
        raise OutOfRange(f"{self.name}: no note can be stopped by hand")

    def stopped(self, route):
        return False

    def level_db(self, note, layer, row=None):
        middle = 0.5 * (self.lowest + self.highest)
        level = float(np.interp(layer, range(len(LAYERS)), self.levels_db)) + self.level_slope_db * (note - middle) / 12
        name = self.fitting(self.ways[row][2])[0] if row is not None else ""
        return level + (self.mutes[name].level_db + self.mutes[name].level_slope_db * (note - middle) / 12 if name else 0.0)

    def _bells(self):
        """([what changes the bell, as options of `bell_waves`], which of them goes with each of `bare_routes`): without a mute."""
        return [{}], [0] * len(self.bare_routes)

    @cached_property
    def air(self):
        bells, states = self._bells()
        states = list(states)
        for k, (name, opening) in enumerate(self.fittings[1:]):
            states += [len(bells) + k] * len(self.bare_routes)
        bells = bells + [dict(mute=self.mutes[name], opening=opening) for name, opening in self.fittings[1:]]
        return air_column.design(self.bore, self.routes, bells, states)


SLIDE_STEPS = 5                         # places of the slide for which the bell is computed: only the losses depend on it, the length is exact
SLIDE_HARMONICS = (2, 3, 4, 5, 6, 7, 8, 9, 10)      # the 7th is of use, the slide corrects it
FARTHEST_CENTS = 16.0                   # a way that is more out of tune, with the slide all the way in, is not used
VALVE_COST = 2.0                        # a thumb valve is worth moving the slide by so many semitones less


@dataclass(frozen=True)
class SlideInstrument(Instrument):
    """A trombone. `slide_use` is here the share of the error of the harmonics that the player corrects with the slide.

    All the way in, the slide can only lower: the 5th harmonic then stays flat."""
    slide_length: float = 1.36          # m of tube, twice the travel: a little more than the seventh position
    first_valve: float = 5.0            # semitones added by the thumb valves, 0 for none
    second_valve: float = 0.0
    slide_noise_db: float = 34.0        # sound pressure at 1 m of a slide that moves fast

    kind = "slide"

    @cached_property
    def thumb(self):
        """[(valves, m)]: no valve, the first, the second, both."""
        one, two = (self.sounding_length * (2 ** (v / 12) - 1) for v in (self.first_valve, self.second_valve))
        return [((), 0.0)] + [((1,), one)] * (self.first_valve > 0) + [((2,), two), ((1, 2), one + two)] * (self.second_valve > 0)

    @cached_property
    def _found(self):
        """{note: [(cost, harmonic, valves, m of slide, cents)]}, the usual way first."""
        out = {}
        for note in self.notes:
            target, rows = float(equal_frequency(note, self.a4)), []
            for valves, (_, added) in enumerate(self.thumb):
                tube = self.sounding_length + added
                for n in SLIDE_HARMONICS:
                    shut = 1200 * np.log2(n * C / (2 * tube) / target)          # with the slide all the way in
                    error = shut - 100 * round(shut / 100)
                    cents = min((1 - self.slide_use) * error, shut)
                    slide = max(n * C / (2 * target * 2 ** (cents / 1200)) - tube, 0.0)
                    if cents > -FARTHEST_CENTS and slide <= self.slide_length:
                        rows.append((max(shut, 0) / 100 + VALVE_COST * len(self.thumb[valves][0]), n, valves, slide, cents))
            out[note] = sorted(rows)
        return out

    @cached_property
    def _rows(self):
        """As `bare_ways`, whole. The others have one valve down at most."""
        for note, found in self._found.items():
            if not found:
                raise OutOfRange(f"{self.name}: no position for note {note}")
        first = [(note, *found[0]) for note, found in self._found.items()]
        return first + [(note, *w) for note, found in self._found.items() for w in found[1:] if len(self.thumb[w[2]][0]) < 2]

    @cached_property
    def _grid(self):
        return np.linspace(0, self.slide_length, SLIDE_STEPS)

    @cached_property
    def bare_routes(self):
        return np.array([added + x for _, added in self.thumb for x in self._grid])

    def _route(self, valves, slide):
        return valves * SLIDE_STEPS + int(np.argmin(np.abs(self._grid - slide)))

    @cached_property
    def bare_ways(self):
        return [(note, n, self._route(valves, slide)) for note, _, n, valves, slide, _ in self._rows]

    def fingering(self, note):
        """(harmonic, route)."""
        if not self.lowest <= note <= self.highest or note != int(note):
            raise OutOfRange(f"{self.name}: note {note} is outside {self.lowest} to {self.highest}")
        return self.bare_ways[int(note) - self.lowest][1:]

    def _pressed(self, route):
        return set(self.thumb[route // SLIDE_STEPS][0])

    def slide(self, row):
        """m of tube given by the slide."""
        return self._rows[self.bare(row)[0]][4]

    def beyond(self, row):
        return self.slide(row) - self._grid[self.bare_ways[self.bare(row)[0]][2] % SLIDE_STEPS]

    def natural_cents(self, note):
        self.fingering(note)
        return self.way_cents(int(note) - self.lowest)

    def way_cents(self, row):
        _, _, harmonic, _, _, cents = self._rows[self.bare(row)[0]]
        return cents + self.own_cents(harmonic)


SHORT_HARMONICS = (2, 3, 4, 6, 8, 9, 12)            # of the B flat side: its 5th and 10th are avoided, the usual fingerings have better ones
LONG_HARMONICS = (2, 3, 4, 5, 6, 8, 9, 10, 12)      # of the F side
THUMB = 4                                           # number of the valve that changes side


@dataclass(frozen=True)
class HornInstrument(Instrument):
    """A double horn: `open_note` and the bore are those of the B flat side, the F side has more tube. The right hand is in the bell.

    When it closes the bell the notes come a semitone above their fingering: they are played on the F side, fingered a semitone lower."""
    long_note: float = 29.0             # MIDI note of the fundamental of the F side
    long_tube: float = 1.0              # m added by the F side
    short_low: int = 42                 # the B flat side plays from here to short_high,
    short_high: int = 46
    short_above: int = 61               # and from here up; the F side plays the others
    stopped_lowest: int = 53
    stopped_highest: int = 72
    stopped_db: float = -10.0           # level of the stopped notes against the open ones
    hand_distance: float = 0.12         # m, from the open end
    hand_length: float = 0.12
    hand_open_radius: float = 0.0376
    hand_stopped_radius: float = 0.007

    kind = "horn"

    @property
    def hand(self):
        return Hand(self.hand_distance, self.hand_length, self.hand_open_radius, self.hand_stopped_radius)

    @cached_property
    def _sides(self):
        """The two horns, as instruments with three valves: B flat, F."""
        rest = dict(id=self.id, name=self.name, bore=self.bore, lips=self.lips, lowest=self.lowest, highest=self.highest, a4=self.a4, slide_use=self.slide_use)
        return tuple(Instrument(open_note=note, **rest) for note in (self.open_note, self.long_note))

    def _side(self, note):
        return 0 if self.short_low <= note <= self.short_high or note >= self.short_above else 1

    def _finger(self, note, side):
        found = [(round(self._sides[side].open_note + 12 * np.log2(n)) - note, n) for n in (SHORT_HARMONICS, LONG_HARMONICS)[side]]
        found = [(drop, n) for drop, n in found if 0 <= drop < len(VALVES)]
        if not found:
            raise OutOfRange(f"{self.name}: no fingering for note {note}")
        drop, harmonic = min(found)
        return harmonic, drop

    @cached_property
    def bare_routes(self):
        """The B flat side, the F side, and the F side stopped."""
        short, long = (side.valve_lengths for side in self._sides)
        return np.r_[short, self.long_tube + long, self.long_tube + long]

    def _pressed(self, route):
        return set(VALVES[route % len(VALVES)]) | ({THUMB} if route < len(VALVES) else set())

    def stopped(self, route):
        return 2 * len(VALVES) <= route < 3 * len(VALVES)

    def fingering(self, note):
        """(harmonic, route)."""
        if not self.lowest <= note <= self.highest or note != int(note):
            raise OutOfRange(f"{self.name}: note {note} is outside {self.lowest} to {self.highest}")
        side = self._side(note)
        harmonic, drop = self._finger(note, side)
        return harmonic, side * len(VALVES) + drop

    @cached_property
    def bare_ways(self):
        usual = [(note, *self.fingering(note)) for note in self.notes]
        for note in range(self.stopped_lowest, self.stopped_highest + 1):
            harmonic, drop = self._finger(note - 1, 1)
            usual.append((note, harmonic, 2 * len(VALVES) + drop))
        return usual

    def stopped_row(self, note):
        if not self.stopped_lowest <= note <= self.stopped_highest or note != int(note):
            raise OutOfRange(f"{self.name}: stopped note {note} is outside {self.stopped_lowest} to {self.stopped_highest}")
        return len(self.notes) + int(note) - self.stopped_lowest

    def natural_cents(self, note):
        self.fingering(note)
        return self.way_cents(int(note) - self.lowest)

    def way_cents(self, row):
        """The hand is taken as raising by an exact semitone."""
        note, harmonic, route = self.bare_ways[self.bare(row)[0]]
        side = self._sides[min(route // len(VALVES), 1)]
        f = harmonic * C / (2 * (side.sounding_length + side.valve_lengths[route % len(VALVES)]))
        return 1200 * np.log2(f / equal_frequency(note - self.stopped(route), self.a4)) + self.own_cents(harmonic)

    def level_db(self, note, layer, row=None):
        closed = row is not None and self.stopped(self.ways[row][2])
        return super().level_db(note, layer, row) + closed * self.stopped_db

    def _bells(self):
        return [dict(hand=self.hand, stopped=stopped) for stopped in (False, True)], [int(self.stopped(k)) for k in range(len(self.bare_routes))]


# Of a tuba, semitones -> valves. The fourth lowers by a fourth and takes the place of 1+3.
FOUR_VALVES = (*VALVES[:5], (4,), (2, 4), (1, 4), (1, 2, 4))
TUBA_HARMONICS = (2, 3, 4, 5, 6, 8, 9)


@dataclass(frozen=True)
class TubaInstrument(Instrument):
    """Four valves. `slide_use` is the share of the error of the combinations of the fourth valve that the player corrects, with a slide or the lips."""
    kind = "tuba"
    settling = 1.3
    unaided = 0.45

    def _pressed(self, route):
        return set(FOUR_VALVES[route])

    def fingering(self, note):
        """(harmonic, semitones added by the valves): the one that adds the least tube."""
        if not self.lowest <= note <= self.highest or note != int(note):
            raise OutOfRange(f"{self.name}: note {note} is outside {self.lowest} to {self.highest}")
        found = [(round(self.open_note + 12 * np.log2(n)) - note, n) for n in TUBA_HARMONICS]
        found = [(drop, n) for drop, n in found if 0 <= drop < len(FOUR_VALVES)]
        if not found:
            raise OutOfRange(f"{self.name}: no fingering for note {note}")
        drop, harmonic = min(found)
        return harmonic, drop

    @cached_property
    def valve_lengths(self):
        """m, for 0 to 8 semitones. 1, 2, 2+3 and 4 are in tune; 1+2 is a little short; the combinations of 4 are more so."""
        exact = self.sounding_length * (2 ** (np.arange(len(FOUR_VALVES)) / 12) - 1)
        slides = {2: exact[1], 1: exact[2], 3: exact[4] - exact[1], 4: exact[5]}
        own = np.array([sum(slides[v] for v in valves) for valves in FOUR_VALVES])
        with_fourth = np.array([4 in valves for valves in FOUR_VALVES])
        return own + with_fourth * self.slide_use * (exact - own)
