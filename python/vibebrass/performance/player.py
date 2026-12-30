"""From notes to the controls of the audio loop: breath, tongue, valves, slide, slurs, vibrato, and what keeps a player human."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import lfilter

from ..calibration.notes import homeward_delay
from ..dsp import brass_kernel as kernel
from ..dsp.air_column import FS
from ..dsp.voice import Voice
from ..model.instrument import LAYERS, OutOfRange

RATE = FS / kernel.HOP                  # Hz, of the controls
TOP = len(LAYERS) - 1
SHELF_DB, SHELF_HZ = 7.0, 2000.0        # of the brightness at its ends
PUSH_TIME = 0.05                        # s
# A note builds up from nothing, over many round trips in the tube. To help it, the lips part from closed and buzz (BUZZ_TIME). More pressure at first would
# help too, but it makes a loud, bright burst, heard as a click: there is little of it.
# A slur has no tongue: the player eases the breath (`slur_ease`, `leap_ease`) within EASE_TIME and gives it back over EASE_BACK, so that the new note
# grows into its place. Its lips buzz for a shorter time than after the tongue, and no more than the note needs to come: a slight dip between two slurred
# notes is wanted. A buzz that fills it makes the new note sound tongued.
EASE_TIME, EASE_BACK = 0.005, 0.040     # s
SLUR_BUZZ_RISE, SLUR_BUZZ_TIME = 0.010, 0.04    # s
PERIODS = 6                             # of a low note on a slide instrument: the least time of that buzz
# The lips also buzz by themselves at the pitch of the note, as a player does without the instrument: their opening at rest moves by this share,
# for a few periods, until the tube answers.
BUZZ_TIME = 0.05                        # s
FAST = 2.0                              # m/s, of a slide that makes its whole noise
TOUCH = 0.001                           # s: notes closer than this touch
HAND_TIME = 0.06                        # s, for the hand to move a plunger from one note to the next
HELPED = 0.1                            # s: a note that takes this long to rise by itself gets the whole help


@dataclass(frozen=True)
class Leap:
    """How the lips and the tube go to another harmonic, or up by a valve on the same one, under a slur."""
    buzz: float                         # of the lips on the new note at mf: less when soft, more when loud
    ease: float                         # share of the breath that gives way
    tube: float                         # s, for the new length to take over
    lips: float                         # s, for the lips to change note
    rise: float = SLUR_BUZZ_RISE        # s, for the buzz to grow
    back: float = EASE_BACK             # s, for the breath to come back
    louder: float = 0.25                # share of the buzz added by each dynamic above mf, and taken by each one below


# Of an instrument with a slide, set by measurement: the fewest pulses that stand out of the wave, without holes. Style says those of the valves.
# In a scale the lips hardly move from one harmonic to the next, and need less help. A valve alone needs none, and a slow change: faster, one pulse stands out.
STEP = 3                                # semitones
SLIDE_LEAPS = {"step up": Leap(0.7, 0.5, 0.030, 0.020), "step down": Leap(1.4, 0.5, 0.030, 0.020),
               "up": Leap(1.4, 0.5, 0.020, 0.010), "down": Leap(2.1, 0.5, 0.010, 0.010), "valve": Leap(0.0, 0.6, 0.060, 0.030)}
# Of a horn: in the low notes a tube that gets shorter fades; above, it glides, slowly and with little breath, or it would swell. It also glides in a
# step down to the 4th harmonic or above: two lengths heard at once sometimes stop it.
HORN_LEAPS = {"step up": Leap(1.5, 0.2, 0.020, 0.020), "step down": Leap(2.1, 0.5, 0.030, 0.020),
              "up": Leap(1.5, 0.5, 0.020, 0.010), "down": Leap(2.7, 0.5, 0.010, 0.010), "valve": Leap(0.8, 0.5, 0.040, 0.030),
              "glide": Leap(0.0, 0.6, 0.060, 0.030), "glide down": Leap(1.8, 0.75, 0.025, 0.020),
              # From a stopped note, which takes far more breath than an open one.
              "stopped up": Leap(1.7, 0.8, 0.030, 0.010), "stopped down": Leap(3.0, 0.8, 0.030, 0.010), "opened": Leap(1.0, 0.9, 0.050, 0.010)}
# With a mute, which softens the notes more than the pulses of a tube that changes: everything moves more slowly, with less breath.
MUTED_HORN_LEAPS = HORN_LEAPS | {name: replace(HORN_LEAPS[name], tube=0.060, lips=0.030, ease=0.8, rise=0.020) for name in ("step up", "step down", "up", "down", "glide down")} | \
    {"glide": Leap(0.0, 0.65, 0.075, 0.030, back=0.060)}
# Of a tuba, whose notes last few periods in a slur: the buzz grows and the breath comes back more slowly. Clicks were avoided first: a small hole is part of
# the slur. On the same harmonic nothing buzzes: a tube that gets shorter fades, one that gets longer glides.
TUBA_LEAPS = {"step up": Leap(5.0, 0.6, 0.040, 0.030, 0.015, 0.060, 0.1), "step down": Leap(3.0, 0.6, 0.020, 0.020, 0.010, 0.060, 0.1),
              "up": Leap(3.0, 0.6, 0.040, 0.030, 0.020, 0.060, 0.1), "down": Leap(3.0, 0.6, 0.010, 0.010, 0.010, 0.060),
              "valve": Leap(0.0, 0.6, 0.060, 0.030, 0.005, 0.040), "glide": Leap(0.0, 0.35, 0.060, 0.040, 0.005, 0.040)}
LEAPS = {"slide": SLIDE_LEAPS, "horn": HORN_LEAPS, "tuba": TUBA_LEAPS}


@dataclass(frozen=True, kw_only=True)
class Articulation:
    length: float = 0.95                # share of the written duration
    attack: float = 0.005               # s, the tongue leaves the lips
    push: float = 0.1                   # extra pressure when the note starts, as a share
    buzz: float = 1.6                   # see BUZZ_TIME
    release: float = 0.035              # s
    layers: float = 0.0                 # louder by so many dynamics
    weight: float = 0.0                 # extra pressure during the whole note, as a share: loud without a burst at the start


ARTICULATIONS = {
    "normal": Articulation(),
    "legato": Articulation(length=1.0, attack=0.015, push=0.0, buzz=0.8),
    "tenuto": Articulation(length=1.0, attack=0.010, push=0.0, buzz=1.2),
    "accent": Articulation(length=0.9, push=0.15, buzz=1.8, layers=0.3, weight=0.12),
    "staccato": Articulation(length=0.5, buzz=2.0, release=0.020, weight=0.12),
    "staccatissimo": Articulation(length=0.28, buzz=2.4, release=0.014, weight=0.14),
    "glissando": Articulation(length=1.0, attack=0.010, push=0.0, buzz=1.2),        # starts as a tenuto; its end slides to the next note
}


@dataclass(frozen=True)
class Note:
    start: float                        # s
    duration: float                     # s
    pitch: int                          # MIDI note, as it sounds
    layer: float = 2.0                  # 0 is pp, 1 p, 2 mf, 3 f, 4 ff
    articulation: str = "normal"
    stopped: bool = False               # by the hand in the bell: only on a horn
    mute: str = ""                      # straight, cup, harmon or plunger, among those of the instrument. The time to put it in is up to the caller
    opening: float | tuple = 0.0        # of the plunger: 0 closed (+), 1 open (o). Several are spread over the note: (0, 1) is a "wah"


@dataclass(frozen=True)
class Style:
    equal: float = 0.0                  # 0: the pitch of the instrument; 1: equal temperament
    vibrato_cents: float = 0.0          # the modulation wheel at its end
    vibrato_hz: float = 5.2
    automatic_vibrato: bool = False     # only on long notes, after a moment
    life: float = 1.0                   # small wavering of the breath and of the lips
    brightness: float = 0.0             # -1 dark, 1 brilliant: a shelf on what is heard, the instrument stays the same
    slur: float = 0.020                 # s, for the lips to change note
    slur_buzz: float = 2.4              # of the lips on the new note at mf, when the harmonic changes: less when soft, more when loud
    slur_ease: float = 0.2              # the breath gives way by this share between two slurred notes,
    leap_ease: float = 0.5              # and by this one when the harmonic changes
    valve: float = 0.020                # s, for a valve to move
    glide: float = 0.030                # s, for the tube to change length under a slur that stays on its harmonic
    slide_time: float = 0.060           # s, for a slide to start and stop under a slur,
    slide_pace: float = 0.090           # and s more per meter of tube
    glissando: float = 0.7              # share of a note marked glissando during which the slide moves
    breath_noise: float = 1.0           # factor on that of the instrument
    valve_noise_db: float = 0.0         # added to that of the instrument, valves and slide
    seed: int = 1


def layer_of_controller(value):
    """MIDI value of the breath, or velocity, 0 to 127 -> layer; -1 is silence."""
    return (TOP + 1) * np.asarray(value, float) / 127 - 1


@dataclass(frozen=True)
class Segment:
    start: float
    stop: float
    note: Note
    slurred: bool                       # comes from the segment before without the tongue


def marked_slurred(note):
    return note.articulation in ("legato", "glissando")


def segments(notes, least=lambda note: 0.0):
    """What a player of one note at a time does with notes that overlap: the last one wins, and the one before comes back if it is still held.
    least: s, the shortest sound of a note, unless the written note is shorter."""
    def stop(n):
        whole = ARTICULATIONS["normal"].length * n.duration
        return n.start + max(ARTICULATIONS[n.articulation].length * n.duration, min(whole, least(n)))

    held = [(n.start, stop(n), n) for n in notes if n.duration > 0]
    held.sort(key=lambda h: h[0])
    # Times that are added up do not fall exactly on each other: a silence shorter than TOUCH is none.
    starts = np.array([h[0] for h in held])
    for k, (a, b, n) in enumerate(held):
        near = starts[np.abs(starts - b) < TOUCH]
        if len(near) and near[0] > a:
            held[k] = (a, float(near[0]), n)
    times = sorted({t for a, b, _ in held for t in (a, b)})
    out, began = [], -1
    for a, b in zip(times[:-1], times[1:]):
        active = [k for k, h in enumerate(held) if h[0] <= a and h[1] >= b]
        if not active:
            began = -1
            continue
        k = active[-1]
        if k == began:
            out[-1] = Segment(out[-1].start, b, out[-1].note, out[-1].slurred)
            continue
        # The tongue is used after a silence, and between notes that only touch unless they are marked legato.
        before = began >= 0
        overlap = before and (k < began or held[began][1] > held[k][0] + 1e-6)
        same_mute = before and held[began][2].mute == held[k][2].mute
        out.append(Segment(a, b, held[k][2], same_mute and (overlap or marked_slurred(held[began][2]))))
        began = k
    return out


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _wander(rng, n, hz):
    """Slow noise of variance 1."""
    knots = max(4, int(n / RATE * hz) + 4)
    t = np.arange(n) / RATE * hz
    x = rng.standard_normal(knots + 1)
    k = t.astype(int)
    return x[k] + _smooth(t - k) * (x[k + 1] - x[k])


def shelf(x, gain_db, corner=SHELF_HZ, fs=FS):
    """First-order filter: 0 dB at low frequency, gain_db above the corner."""
    g, k = 10 ** (gain_db / 40), np.tan(np.pi * corner / fs)
    # Zero at corner / g and pole at corner * g, so that the middle of the slope stays at the corner.
    zero, pole = k / g, k * g
    b = np.array([1 + zero, zero - 1]) * g * g
    return lfilter(b / (1 + pole), [1, (pole - 1) / (1 + pole)], x)


@dataclass(frozen=True)
class Move:
    """Something that is heard moving: valves that land at `time`, or a slide that travels until then."""
    time: float
    valves: int = 0
    travel: float = 0.0                 # m of tube
    lasts: float = 0.0                  # s


class Player:
    """One musician: an instrument, its calibration and a way of playing."""

    def __init__(self, instrument, calibration, style=Style()):
        self.instrument, self.calibration, self.style = instrument, calibration, style

    def _row(self, note):
        """Of `instrument.ways`, the usual one of a note; OutOfRange if the instrument does not have it. With a plunger: that of the closed one."""
        i = self.instrument
        i.fingering(note.pitch)
        row = i.muted_row(i.stopped_row(note.pitch) if note.stopped else note.pitch - i.lowest, note.mute)
        if not self.calibration.pressure[row].min() > 0:
            raise OutOfRange(f"{i.name}: note {note.pitch} does not speak with the {note.mute} mute")
        return row

    def _ways(self, line):
        """(row of `instrument.ways` of each segment, whether each is reached by a glissando).

        The notes of a glissando are played on one harmonic and with the same valves: the slide does the rest. Each is the usual way of its
        note, unless a neighbour asks for another. When no way joins two notes, or when they do not touch, the first is slurred to the second."""
        i = self.instrument
        rows, slid = [self._row(s.note) for s in line], [False] * len(line)
        others = {}
        for row, (note, harmonic, route) in enumerate(i.ways):
            if self.calibration.pressure[row].min() > 0:
                others.setdefault((note, i.fitting(route)), {})[harmonic, frozenset(i.pressed(route))] = row
        def choices(k):
            return others[line[k].note.pitch, i.fitting(i.ways[rows[k]][2])]

        begin = 0
        while begin < len(line):
            # As many notes as one way can join.
            shared, end = choices(begin), begin + 1
            while i.kind == "slide" and end < len(line) and line[end].slurred and line[end - 1].note.articulation == "glissando":
                both = {way: row for way, row in shared.items() if way in choices(end)}
                if not both:
                    break
                shared, end = both, end + 1
            if end > begin + 1:
                usual = [i.ways[row] for row in rows[begin:end]]
                usual = [(harmonic, frozenset(i.pressed(route))) for _, harmonic, route in usual]
                way = min(shared, key=lambda w: (-usual.count(w), shared[w]))
                for k in range(begin, end):
                    rows[k], slid[k] = choices(k)[way], k > begin
            begin = end
        return rows, slid

    def broken_glissandos(self, notes):
        """The notes marked glissando that the instrument cannot slide from: they are slurred to the next one."""
        line = self._line(notes)[0]
        slid = self._ways(line)[1]
        return [s.note for k, s in enumerate(line) if s.note.articulation == "glissando" and not (k + 1 < len(line) and slid[k + 1])]

    def _table(self, table, row, layer):
        return np.interp(layer, range(TOP + 1), table[row])

    def _targets(self, row, layer, cents, place=0.0):
        """Rows of the kernel for a way of playing a note, along time. place: of the plunger, from that of the way to the last one."""
        i, c = self.instrument, self.calibration
        if np.any(place):
            size, last = len(i.routes) // len(i.fittings), int(np.max(np.ceil(place)))
            rows = [i.muted_row(i.bare(row)[0], "plunger", opening) for opening in i.mutes["plunger"].openings[:last + 1]]
            assert i.ways[rows[-1]][2] - i.ways[row][2] == last * size
            every = [self._targets(r, layer, cents) for r in rows]
            share = [np.clip(1 - np.abs(place - k), 0, 1) for k in range(last + 1)]
            return tuple(sum(w * np.asarray(one[k]) for w, one in zip(share, every)) for k in range(len(every[0])))
        pitch = i.ways[row][0]
        up = np.clip(layer, 0, TOP)
        pressure = np.exp(self._table(np.log(c.pressure[row:row + 1]), 0, up)) * np.clip(1 + layer, 0, 1)    # below pp, down to nothing
        shift = 2 ** (cents / 1200)
        f = i.frequency(pitch, self.style.equal, row) * shift
        own, opening, mass = i.lips.settings(f, np.maximum(pressure, 200.0), up, c.lift[row])
        trim = self._table(c.trim, row, up)
        natural = i.frequency(pitch, 0.0, row)
        # The way of the sound is that of the calibrated note, shorter by the change of pitch.
        delay = homeward_delay(i, row, natural, trim + 1200 * np.log2(f / natural))
        return pressure, own, opening, mass, delay

    def _line(self, notes):
        """(segments, refused notes)."""
        played, refused = [], []
        for note in notes:
            try:
                self._row(note)
                played.append(note)
            except OutOfRange:
                refused.append(note)
        return segments(played, lambda note: 0.05 + self.instrument.unaided * self.calibration.rise[self._row(note), 2]), refused       # time to speak

    def _hand(self, line, t, hand=None):
        """Place of the plunger along time, from 0 (closed) to the last one that is computed. hand: (times, openings), instead of those of the notes."""
        if not any(s.note.mute == "plunger" for s in line):
            return np.zeros(len(t))
        if hand is None:
            hand = [], []
            for s in line:
                if s.note.mute == "plunger":
                    openings = np.atleast_1d(np.asarray(s.note.opening, float))
                    edge = min(HAND_TIME, s.stop - s.start) / 2 if len(openings) == 1 else 0.0      # it moves between two notes, or all along one
                    hand[0].extend(np.linspace(s.start + edge, max(s.stop - edge, s.start + edge), max(len(openings), 2)))
                    hand[1].extend(np.resize(openings, max(len(openings), 2)))
        opening = np.interp(t, *hand)
        n = int(HAND_TIME / 2 * RATE)
        opening = np.convolve(np.pad(opening, (n // 2, n - 1 - n // 2), "edge"), np.ones(n) / n, "valid")        # no corners
        return np.clip(opening, 0, 1) * (len(self.instrument.mutes["plunger"].openings) - 1)

    def controls(self, notes, breath=None, wheel=None, tail=0.5, hand=None):
        """(controls, route, refused notes, [Move]).

        breath: (times, layers) of the breath controller, which replaces the dynamics of the notes; it never starts a note.
        wheel: (times, 0 to 1), depth of the vibrato. hand: (times, 0 closed to 1 open), of a plunger, which replaces the openings of the notes."""
        i, style, rng = self.instrument, self.style, np.random.default_rng(self.style.seed)
        line, refused = self._line(notes)
        ways, slid = self._ways(line)
        end = max((s.stop for s in line), default=0.0) + tail
        n = int(np.ceil(end * RATE)) + 1
        t = np.arange(n) / RATE
        c, route = np.zeros((kernel.CONTROLS, n)), np.zeros((2, n), np.int64)
        waver = style.life * (2.0 * _wander(rng, n, 1.7) + 1.0 * _wander(rng, n, 9.0))
        gusts = 10 ** (style.life * 0.012 * _wander(rng, n, 3.0))
        depth = np.zeros(n) + (1.0 if wheel is None and not style.automatic_vibrato else 0.0)
        if wheel is not None:
            depth = np.interp(t, *wheel)
        if style.automatic_vibrato:
            for s in line:
                if s.stop - s.start > 0.5:
                    depth = np.maximum(depth, _smooth((t - s.start - 0.3) / 0.35) * (t < s.stop))
        turns = np.cumsum(style.vibrato_hz * (1 + 0.04 * style.life * _wander(rng, n, 1.0))) / RATE
        wave = depth * np.sin(2 * np.pi * turns)
        cents = waver + style.vibrato_cents * wave
        gusts = gusts * 10 ** (style.vibrato_cents * wave / 20 * 0.02)     # a fifth of a dB of breath or so per 10 cents
        moves, slot, fade, before = [], 0, np.zeros(n), None
        gate, plunger = np.zeros(n), self._hand(line, t, hand)
        rows = (kernel.LIP_FREQUENCY, kernel.LIP_OPENING, kernel.LIP_MASS)
        for k, s in enumerate(line):
            a = ARTICULATIONS[s.note.articulation]
            following = line[k + 1] if k + 1 < len(line) else None
            # The lips and valves are ready half a silence ahead.
            begin = s.start if s.slurred or k == 0 else 0.5 * (line[k - 1].stop + s.start)
            if slid[k]:                 # the slide leaves the note before early, to arrive in time
                begin -= style.glissando * (s.start - line[k - 1].start)
            first = 0 if k == 0 else int(begin * RATE)
            here = np.arange(first, n)
            layer = np.interp(t[here], *breath) if breath is not None else np.full(len(here), float(np.clip(s.note.layer + a.layers, -1, TOP)))
            place = plunger[here] if s.note.mute == "plunger" else 0.0
            pressure, own, opening, mass, delay = self._targets(ways[k], layer, cents[here], place)
            _, harmonic, drop = i.ways[ways[k]]
            _, held, was = i.ways[ways[k - 1]]
            rises = k > 0 and s.note.pitch > line[k - 1].note.pitch
            # A tube that gets longer by a valve glides too, since the two lengths heard at once cancel. One that gets shorter would swell: it fades.
            same = k > 0 and harmonic == held and i.stopped(drop) == i.stopped(was) and (
                i.kind == "valved" or i.pressed(drop) == i.pressed(was) or not rises or i.kind == "horn" and harmonic > 2)
            leap, gliding = Leap(style.slur_buzz, style.leap_ease, style.valve, style.slur), False
            leaps = MUTED_HORN_LEAPS if i.kind == "horn" and s.note.mute else LEAPS.get(i.kind, {})
            if leaps and k:
                near = "step " if abs(s.note.pitch - line[k - 1].note.pitch) <= STEP else ""
                leap = leaps["valve" if harmonic == held else near + ("up" if harmonic > held else "down")]
                if i.kind == "horn" and leap is leaps["step down"] and harmonic > 3:
                    leap, gliding = leaps["glide down"], True
            eased = same and rises and i.kind == "horn"
            if eased:
                leap = leaps["glide"]
            if k and i.kind == "tuba" and same:                 # valves that lengthen the tube: a slow glide, without the buzz
                eased, leap = True, TUBA_LEAPS["glide"]
            if k and i.kind == "horn" and i.stopped(was) and not same:
                gliding = False
                leap = HORN_LEAPS["opened" if not i.stopped(drop) else "stopped up" if rises else "stopped down"]
            travel = abs(i.slide(ways[k]) - i.slide(ways[k - 1])) if k and i.kind == "slide" else 0.0
            glide = leap.tube if eased else s.start - t[first] if slid[k] else style.slide_time + style.slide_pace * travel if i.kind == "slide" else style.glide
            if s.slurred:
                x = _smooth((t[here] - t[first]) / (glide if slid[k] or same and i.kind == "slide" else style.slur if same and not eased else leap.lips))
                for row, value in zip(rows, (own, opening, mass)):
                    c[row, here] = c[row, here] ** (1 - x) * value ** x
                c[kernel.MOUTH, here] += x * (pressure - c[kernel.MOUTH, here])
            else:
                for row, value in zip(rows, (own, opening, mass)):
                    c[row, here] = value
                c[kernel.MOUTH, here] = pressure
            # Valves: the new length goes where nothing is heard, then takes over.
            if before is None:
                for row in (kernel.DELAY_A, kernel.DELAY_B):
                    c[row] = delay
                c[kernel.PLACE_A] = c[kernel.PLACE_B] = place
                route[:] = drop
            else:
                slot = 1 - slot
                c[kernel.DELAY_A + slot, here] = delay
                c[kernel.PLACE_A + slot, here] = place
                route[slot, here] = drop
                x = _smooth((t[here] - t[first] - 1 / RATE) / (glide if s.slurred and same else leap.tube if s.slurred else style.valve))
                if s.slurred and (same or gliding):         # the lips hold the harmonic: the length glides, since two lengths at once would stop it
                    old = kernel.DELAY_A + 1 - slot
                    both = c[old, here] ** (1 - x) * delay ** x
                    c[old, here] = c[kernel.DELAY_A + slot, here] = both
                fade[here] = x if slot else 1 - x
                moved = i.pressed(before) ^ i.pressed(drop)
                if moved or travel:
                    lasts = glide if s.slurred else min(max(s.start - t[first], 0.0) + style.valve, 0.25)
                    if moved:
                        moves.append(Move(t[first] + style.valve, valves=len(moved)))
                    if travel:
                        moves.append(Move(t[first] + lasts, travel=travel, lasts=lasts))
            before = drop
            # Tongue. A glissando has none, and its lips stay on their harmonic.
            on = here[:0] if slid[k] else here[t[here] >= s.start]
            help_ = np.clip(self.calibration.rise[ways[k], 2] / HELPED, 0.2, 1.0)       # high notes speak at once
            urge = 0.0 if s.note.stopped else help_         # a stopped bell answers so soon that more would throw the note to another harmonic
            weight = 0.0 if s.note.stopped else a.weight
            since = t[on] - s.start
            if s.slurred:
                buzz, lasts = 0.0 if same else help_ * leap.buzz * (1 + leap.louder * (s.note.layer - 2)) * _smooth(since / leap.rise), \
                    max(SLUR_BUZZ_TIME, PERIODS / i.frequency(s.note.pitch) if i.kind in LEAPS else 0.0)
            else:
                buzz, lasts = help_ * a.buzz, BUZZ_TIME
            c[kernel.LIP_OPENING, on] *= 1 + buzz * np.exp(-since / lasts) * np.sin(2 * np.pi * i.frequency(s.note.pitch, style.equal, ways[k]) * since)
            if s.slurred:
                ease, back = (style.slur_ease, EASE_BACK) if same and not eased else (leap.ease, leap.back)
                gate[on] = 1 - ease * np.minimum(since / EASE_TIME, 1) * np.exp(-np.maximum(since - EASE_TIME, 0) / back)
            else:
                gate[on] = _smooth(since / a.attack) * (1 + weight * (1 - 0.1 * s.note.layer) + urge * a.push * (1 - 0.15 * s.note.layer) * np.exp(-since / PUSH_TIME))
                c[kernel.LIP_OPENING, here[t[here] < s.start]] = 0.0
            if following is None or not following.slurred:
                off = here[t[here] >= s.stop - a.release]
                gate[off] *= 1 - _smooth((t[off] - s.stop + a.release) / a.release)
        c[kernel.MOUTH] *= gate * gusts
        c[kernel.FADE] = fade
        c[kernel.LIP_Q] = i.lips.quality
        c[kernel.BREATH] = i.breath_noise * style.breath_noise
        if not line:
            c[kernel.LIP_FREQUENCY], c[kernel.LIP_OPENING], c[kernel.LIP_MASS] = i.lips.settings(i.lips.REFERENCE, 200.0, 0)
            c[kernel.DELAY_A] = c[kernel.DELAY_B] = i.air.delays[0]
        return c, route, refused, moves

    def render(self, notes, breath=None, wheel=None, tail=0.5, hand=None):
        """(pressure at 1 m on the axis, Pa, at FS; refused notes)."""
        c, route, refused, moves = self.controls(notes, breath, wheel, tail, hand)
        voice = Voice(self.instrument.air, self.instrument.lips.width, self.instrument.brassiness, self.style.seed)
        out = voice.render(c, route)[0]
        if self.style.brightness:
            out = shelf(out, SHELF_DB * float(np.clip(self.style.brightness, -1, 1)))
        self._valves(out, moves)
        return out, refused

    def _valves(self, out, moves):
        """Adds the small knock of the valves that land, and the breeze of the slide."""
        rng = np.random.default_rng(self.style.seed + 1)
        n = int(0.04 * FS)
        t = np.arange(n) / FS
        for move in moves:
            if not move.valves:
                self._slide(out, move, rng)
                continue
            modes = [(f * rng.uniform(0.95, 1.05), d, g * rng.uniform(0.7, 1.3)) for f, d, g in ((430, 0.007, 1.0), (1150, 0.005, 0.6), (2700, 0.002, 0.5))]
            knock = sum(g * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, d, g in modes) * np.minimum(1, t / 0.0005)
            level = 10 ** ((self.instrument.valve_noise_db + self.style.valve_noise_db) / 20) * 2e-5
            knock *= level * np.sqrt(move.valves) / np.sqrt(np.mean(knock[:int(0.01 * FS)] ** 2))
            at = int(move.time * FS)
            size = min(n, len(out) - at)
            if size > 0:
                out[at:at + size] += knock[:size]

    def _slide(self, out, move, rng):
        """Metal on metal: a soft noise, around 2 kHz, that follows the speed of the slide."""
        n = int(move.lasts * FS)
        at = max(0, int(move.time * FS) - n)
        n = min(n, len(out) - at)
        if n < 2:
            return
        noise = rng.standard_normal(n)
        noise = lfilter([0.03, 0, -0.03], [1, -1.92, 0.94], noise)
        noise /= np.sqrt(np.mean(noise ** 2))
        speed = min(move.travel / 2 / move.lasts / FAST, 1.5)       # the slide travels half of the length of tube that it adds
        level = 10 ** ((self.instrument.slide_noise_db + self.style.valve_noise_db) / 20) * 2e-5
        out[at:at + n] += level * speed * noise * np.sin(np.pi * np.arange(n) / n) ** 2
