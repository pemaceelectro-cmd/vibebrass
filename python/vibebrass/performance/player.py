"""From notes to the controls of the audio loop: breath, tongue, valves, slurs, vibrato, and what keeps a player human."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from ..calibration.notes import homeward_delay
from ..dsp import brass_kernel as kernel
from ..dsp.air_column import FS
from ..dsp.voice import Voice
from ..model.instrument import LAYERS, VALVES, OutOfRange

RATE = FS / kernel.HOP                  # Hz, of the controls
TOP = len(LAYERS) - 1
SHELF_DB, SHELF_HZ = 7.0, 2000.0        # of the brightness at its ends
PUSH_TIME = 0.05                        # s
# A note builds up from nothing, over many round trips in the tube. To help it, the lips lose less at first, and part from closed.
FIRM_TIME = 0.12                        # s
# A slur has no tongue: the player eases the breath (`slur_ease`, `leap_ease`) within EASE_TIME and gives it back over EASE_BACK, so that the new note
# grows into its place. Its lips buzz for a shorter time than after the tongue.
EASE_TIME, EASE_BACK = 0.005, 0.040     # s
SLUR_BUZZ_RISE, SLUR_BUZZ_TIME = 0.005, 0.04    # s
# The lips also buzz by themselves at the pitch of the note, as a player does without the instrument: their opening at rest moves by this share,
# for a few periods, until the tube answers.
BUZZ_TIME = 0.05                        # s
TOUCH = 0.001                           # s: notes closer than this touch
HELPED = 0.1                            # s: a note that takes this long to rise by itself gets the whole help


@dataclass(frozen=True)
class Articulation:
    length: float = 0.95                # share of the written duration
    attack: float = 0.005               # s, the tongue leaves the lips
    push: float = 0.4                   # extra pressure when the note starts, as a share
    buzz: float = 0.8                   # see BUZZ_TIME
    firm: float = 5.0                   # factor on the quality of the lips when the note starts: it speaks sooner, and louder at first
    release: float = 0.035              # s
    layers: float = 0.0                 # louder by so many dynamics


ARTICULATIONS = {
    "normal": Articulation(),
    "legato": Articulation(1.0, attack=0.015, push=0.0, firm=1.0),
    "tenuto": Articulation(1.0, 0.010, 0.15, 0.6),
    "accent": Articulation(0.9, 0.003, 0.5, 1.0, 0.035, 0.3),
    "staccato": Articulation(0.5, 0.004, 0.4, 1.0, 0.020),
    "staccatissimo": Articulation(0.28, 0.003, 0.5, 1.2, 0.014),
}


@dataclass(frozen=True)
class Note:
    start: float                        # s
    duration: float                     # s
    pitch: int                          # MIDI note, as it sounds
    layer: float = 2.0                  # 0 is pp, 1 p, 2 mf, 3 f, 4 ff
    articulation: str = "normal"


@dataclass(frozen=True)
class Style:
    equal: float = 0.0                  # 0: the pitch of the instrument; 1: equal temperament
    vibrato_cents: float = 0.0          # the modulation wheel at its end
    vibrato_hz: float = 5.2
    automatic_vibrato: bool = False     # only on long notes, after a moment
    life: float = 1.0                   # small wavering of the breath and of the lips
    brightness: float = 0.0             # -1 dark, 1 brilliant: a shelf on what is heard, the instrument stays the same
    slur: float = 0.020                 # s, for the lips to change note
    slur_buzz: float = 4.0              # of the lips on the new note at mf, when the harmonic changes: less when soft, more when loud
    slur_ease: float = 0.2              # the breath gives way by this share between two slurred notes,
    leap_ease: float = 0.3              # and by this one when the harmonic changes
    valve: float = 0.020                # s, for a valve to move
    glide: float = 0.030                # s, for the tube to change length under a slur that stays on its harmonic
    breath_noise: float = 1.0           # factor on that of the instrument
    valve_noise_db: float = 0.0         # added to that of the instrument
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


def segments(notes, least=lambda pitch: 0.0):
    """What a player of one note at a time does with notes that overlap: the last one wins, and the one before comes back if it is still held.
    least: s, the shortest sound of a pitch, unless the written note is shorter."""
    def stop(n):
        whole = ARTICULATIONS["normal"].length * n.duration
        return n.start + max(ARTICULATIONS[n.articulation].length * n.duration, min(whole, least(n.pitch)))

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
        out.append(Segment(a, b, held[k][2], before and (overlap or held[began][2].articulation == "legato")))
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


class Player:
    """One musician: an instrument, its calibration and a way of playing."""

    def __init__(self, instrument, calibration, style=Style()):
        self.instrument, self.calibration, self.style = instrument, calibration, style

    def _table(self, table, pitch, layer):
        return np.interp(layer, range(TOP + 1), table[pitch - self.instrument.lowest])

    def _targets(self, pitch, layer, cents):
        """Rows of the kernel for a note, along time."""
        i, c = self.instrument, self.calibration
        up = np.clip(layer, 0, TOP)
        pressure = np.exp(self._table(np.log(c.pressure), pitch, up)) * np.clip(1 + layer, 0, 1)    # below pp, down to nothing
        shift = 2 ** (cents / 1200)
        f = i.frequency(pitch, self.style.equal) * shift
        own, opening, mass = i.lips.settings(f, np.maximum(pressure, 200.0), up, c.lift[pitch - i.lowest])
        trim = self._table(c.trim, pitch, up)
        harmonic, drop = i.fingering(pitch)
        natural = i.frequency(pitch, 0.0)
        # The way of the sound is that of the calibrated note, shorter by the change of pitch.
        delay = homeward_delay(i, pitch, natural, trim + 1200 * np.log2(f / natural))
        return pressure, own, opening, mass, delay, drop

    def controls(self, notes, breath=None, wheel=None, tail=0.5):
        """(controls, route, refused notes, [(time, valves that move)]).

        breath: (times, layers) of the breath controller, which replaces the dynamics of the notes; it never starts a note.
        wheel: (times, 0 to 1), depth of the vibrato."""
        i, style, rng = self.instrument, self.style, np.random.default_rng(self.style.seed)
        played, refused = [], []
        for note in notes:
            try:
                i.fingering(note.pitch)
                played.append(note)
            except OutOfRange:
                refused.append(note)
        line = segments(played, lambda pitch: 0.05 + 0.7 * self.calibration.rise[pitch - i.lowest, 2])       # time to speak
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
        gate, quality = np.zeros(n), np.full(n, i.lips.quality)
        rows = (kernel.LIP_FREQUENCY, kernel.LIP_OPENING, kernel.LIP_MASS)
        for k, s in enumerate(line):
            a = ARTICULATIONS[s.note.articulation]
            following = line[k + 1] if k + 1 < len(line) else None
            # The lips and valves are ready half a silence ahead.
            first = 0 if k == 0 else int((s.start if s.slurred else 0.5 * (line[k - 1].stop + s.start)) * RATE)
            here = np.arange(first, n)
            layer = np.interp(t[here], *breath) if breath is not None else np.full(len(here), float(np.clip(s.note.layer + a.layers, -1, TOP)))
            pressure, own, opening, mass, delay, drop = self._targets(s.note.pitch, layer, cents[here])
            if s.slurred:
                x = _smooth((t[here] - t[first]) / style.slur)
                for row, value in zip(rows, (own, opening, mass)):
                    c[row, here] = c[row, here] ** (1 - x) * value ** x
                c[kernel.MOUTH, here] += x * (pressure - c[kernel.MOUTH, here])
            else:
                for row, value in zip(rows, (own, opening, mass)):
                    c[row, here] = value
                c[kernel.MOUTH, here] = pressure
            same = k > 0 and i.fingering(s.note.pitch)[0] == i.fingering(line[k - 1].note.pitch)[0]
            # Valves: the new length goes where nothing is heard, then takes over.
            if before is None:
                for row in (kernel.DELAY_A, kernel.DELAY_B):
                    c[row] = delay
                route[:] = drop
            else:
                slot = 1 - slot
                c[kernel.DELAY_A + slot, here] = delay
                route[slot, here] = drop
                x = _smooth((t[here] - t[first] - 1 / RATE) / (style.glide if s.slurred and same else style.valve))
                if s.slurred and same:          # the lips hold the harmonic: the length glides, since two lengths at once would stop it
                    old = kernel.DELAY_A + 1 - slot
                    both = c[old, here] ** (1 - x) * delay ** x
                    c[old, here] = c[kernel.DELAY_A + slot, here] = both
                fade[here] = x if slot else 1 - x
                moved = set(VALVES[before]) ^ set(VALVES[drop])
                if moved:
                    moves.append((t[first] + style.valve, len(moved)))
            before = drop
            # Tongue.
            on = here[t[here] >= s.start]
            help_ = np.clip(self.calibration.rise[s.note.pitch - i.lowest, 2] / HELPED, 0.2, 1.0)       # high notes speak at once
            since = t[on] - s.start
            if s.slurred:
                buzz, lasts = 0.0 if same else help_ * style.slur_buzz * (0.5 + 0.25 * s.note.layer) * _smooth(since / SLUR_BUZZ_RISE), SLUR_BUZZ_TIME
            else:
                buzz, lasts = help_ * a.buzz, BUZZ_TIME
            c[kernel.LIP_OPENING, on] *= 1 + buzz * np.exp(-since / lasts) * np.sin(2 * np.pi * i.frequency(s.note.pitch, style.equal) * since)
            if s.slurred:
                gate[on] = 1 - (style.slur_ease if same else style.leap_ease) * np.minimum(since / EASE_TIME, 1) * np.exp(-np.maximum(since - EASE_TIME, 0) / EASE_BACK)
            else:
                gate[on] = _smooth(since / a.attack) * (1 + help_ * a.push * (1 - 0.15 * s.note.layer) * np.exp(-since / PUSH_TIME))
                quality[on] = i.lips.quality * a.firm ** (help_ * np.exp(-since / FIRM_TIME))
                c[kernel.LIP_OPENING, here[t[here] < s.start]] = 0.0
            if following is None or not following.slurred:
                off = here[t[here] >= s.stop - a.release]
                gate[off] *= 1 - _smooth((t[off] - s.stop + a.release) / a.release)
        c[kernel.MOUTH] *= gate * gusts
        c[kernel.FADE] = fade
        c[kernel.LIP_Q] = quality
        c[kernel.BREATH] = i.breath_noise * style.breath_noise
        if not line:
            c[kernel.LIP_FREQUENCY], c[kernel.LIP_OPENING], c[kernel.LIP_MASS] = i.lips.settings(i.lips.REFERENCE, 200.0, 0)
            c[kernel.DELAY_A] = c[kernel.DELAY_B] = i.air.delays[0]
        return c, route, refused, moves

    def render(self, notes, breath=None, wheel=None, tail=0.5):
        """(pressure at 1 m on the axis, Pa, at FS; refused notes)."""
        c, route, refused, moves = self.controls(notes, breath, wheel, tail)
        voice = Voice(self.instrument.air, self.instrument.lips.width, self.instrument.brassiness, self.style.seed)
        out = voice.render(c, route)[0]
        if self.style.brightness:
            out = shelf(out, SHELF_DB * float(np.clip(self.style.brightness, -1, 1)))
        self._valves(out, moves)
        return out, refused

    def _valves(self, out, moves):
        """Adds the small knock of the valves that land."""
        rng = np.random.default_rng(self.style.seed + 1)
        n = int(0.04 * FS)
        t = np.arange(n) / FS
        for when, count in moves:
            modes = [(f * rng.uniform(0.95, 1.05), d, g * rng.uniform(0.7, 1.3)) for f, d, g in ((430, 0.007, 1.0), (1150, 0.005, 0.6), (2700, 0.002, 0.5))]
            knock = sum(g * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, d, g in modes) * np.minimum(1, t / 0.0005)
            level = 10 ** ((self.instrument.valve_noise_db + self.style.valve_noise_db) / 20) * 2e-5
            knock *= level * np.sqrt(count) / np.sqrt(np.mean(knock[:int(0.01 * FS)] ** 2))
            at = int(when * FS)
            size = min(n, len(out) - at)
            if size > 0:
                out[at:at + size] += knock[:size]
