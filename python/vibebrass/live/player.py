"""One player, note by note as the keys go down: the live counterpart of `performance.player.Player`, whose rules and numbers it uses.

It does not know what comes next. So a note lasts at least the time to speak, a staccato has a fixed length, a release begins when the key goes up, and a fall
or a doit then takes its time. Two keys that overlap are slurred. The last key wins; the one before comes back if it is still down.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import lfilter

from ..audition import STOPPED
from ..dsp import brass_kernel as kernel
from ..dsp.air_column import FS
from ..dsp.voice import Voice
from ..model.bore import C
from ..model.instrument import OutOfRange
from ..performance.player import (ARTICULATIONS, BENDS, BLOOM_TIME, BUZZ_TIME, CHANGE_TIME, EASE_BACK, FAST, FLAT_TIME, GUSTS, HELPED, LATE_TIME, LONGEST, PUSH_TIME, RATE, SHELF_DB, SHORTEST,
                                  SLIDE_IN, SLIDE_WAVER, TOUCH_AHEAD, Move, Note, Player, Segment, Style, _chance, _smooth, _wander, easing, layer_of_controller, light_tongue, shelf_filter, slide_path, slide_scale)
from .kit import OPEN

SCOOP, RIP, FALL, DOIT = -2.0, -9.0, -7.0, 5.0      # semitones
WAYS = {"flutter": dict(flutter=1.0), "scoop": dict(approach=SCOOP), "rip": dict(approach=RIP), "fall": dict(leave=FALL), "doit": dict(leave=DOIT)}
SLURRED = ("normal", "tenuto", "flutter", "fall", "doit")            # the others always have the tongue
FIXED = {"staccato": 0.13, "staccatissimo": 0.07}                    # s
MEDIUM = 0.6                            # of the breath until its controller moves: mf
ATTACK = 0.5                            # velocities change the push, the bloom and the buzz of an attack by this share at most
TONGUE, TONGUE_BEND = 0.015, 0.040      # s, for the tongue to stop a note before the next one; more before a scoop, whose tube jumps
CLOSING = 0.012                         # s, of that stop
TOGETHER = 0.010                        # s: keys that close to each other are a chord, of which only the last one is played
QUIET = 0.060                           # s of silence after which a change of the tube is not heard
ASLEEP = 1.5                            # s of silence after which nothing is computed
DEEPEST = 40.0                          # cents, of the vibrato at the end of the wheel
AUTOMATIC = 12.0                        # cents, of the automatic one
SMOOTH = {"breath": 0.012, "hand": 0.03, "bend": 0.03}            # s, of the controls; 0.02 for the others
LARGEST = 32                            # hops computed at once, 5 ms: the controls are updated at least this often
SLIDE_OUT = 0.035                       # s: under a slur the slide leaves when the key goes down, and has to be quicker than with a written part
LEAN_TIME = 0.018                       # s that the note before still sounds, bent by the slide that leaves, before another harmonic, or by the lips on an instrument with valves
TOUCH_LASTS = 0.040                     # s after which a valve no longer stops the breath
# Pitch wheel. A slide moves as far as it goes. Valves cannot: the lips bend the note, and so they do for what a slide cannot reach. Lips that leave the resonance pull the note
# only a little way, further on the low harmonics; for it to be where the wheel is, the tube of the model gives the rest. The note is softer, as measured on two trumpeters.
OFF_DOWN, OFF_UP = 1.0, 0.5             # share of the bend by which the lips are beyond the tube, down and up; less on the harmonics below the fourth
MOST_DOWN, MOST_UP = 0.3, 0.2           # the most, as a share of the way to the next harmonic, to which the note would jump. Upwards a horn has nothing to spare
PULL, PULL_LOW = 0.16, 0.6              # share of this that is heard: the first one, and the second one divided by the harmonic
SOFT_DOWN, SOFT_UP = 0.65, 0.5          # dynamics lost for 100 cents, from mf on
SOFT_LEAST, SOFT_MOST = 0.4, 0.7        # share of this at pp; the most, as a share of what there is above pp
METAL = float(np.sqrt(np.sum(lfilter([0.03, 0, -0.03], [1, -1.92, 0.94], np.eye(1, 4000)[0]) ** 2)))            # rms of the noise of the slide, before its level
TABLE = 40.0                            # s of the small variations, which then come back


@dataclass
class _Tables:
    """What takes time to prepare, shared by the players of a kit."""
    waver: np.ndarray                   # cents
    gusts: np.ndarray                   # factor on the breath
    pace: np.ndarray                    # of the vibrato
    flutter: np.ndarray
    bends: dict = field(default_factory=dict)       # (row without a mute, articulation) -> what `Player._bend` gives


def _endless(x):
    """The end of a table leads to its beginning."""
    n = int(RATE)
    w = _smooth(np.arange(n) / n)
    x[-n:] = x[-n:] * (1 - w) + x[0] * w
    return x


def tables(kit):
    style, rng, n = Style(), np.random.default_rng(1), int(TABLE * RATE)
    player = Player(kit.instrument, kit.calibration, style)
    waver = SLIDE_WAVER if kit.instrument.kind == "slide" else 1.0
    out = _Tables(_endless(waver * (2.0 * _wander(rng, n, 1.7) + _wander(rng, n, 9.0))), _endless(10 ** (GUSTS * _wander(rng, n, 3.0))),
                  _endless(1 + 0.04 * _wander(rng, n, 1.0)), player._flutter(rng, np.arange(n) / RATE, 1.0))
    i = kit.instrument
    for row, (pitch, _, route) in enumerate(i.bare_ways):
        if row >= len(i.notes) and not i.stopped(route):
            break
        for name in ("scoop", "rip", "fall", "doit"):
            out.bends[row, name] = _curve(player, row, Note(0.0, 10.0, pitch, **WAYS[name]))
    return out


def _curve(player, row, note):
    """(bend, tubes, share of the second tube, dynamics lost, buzz) along time, of an approach or of a way to leave a note. It ends where it is no longer heard."""
    s, amount = player.style, max(abs(note.approach), abs(note.leave))
    if note.approach:
        t = np.arange(int((0.03 + s.approach_time + s.approach_pace * amount + CHANGE_TIME) * RATE)) / RATE
    else:
        t = 10.0 - np.arange(int((s.leave_time + s.leave_pace * amount + CHANGE_TIME) * RATE))[::-1] / RATE
    return player._bend(Segment(0.0, 10.0, note, False), row, t)


@dataclass
class _Wanted:
    note: Note
    row: int
    slurred: bool
    at: int                             # hop
    released: bool = False


@dataclass
class _Sound:
    note: Note
    row: int
    start: int                          # hop
    slurred: bool
    frequency: float
    buzz: float
    buzz_time: float
    buzz_rise: float
    buzz_lead: float                    # turns, see `Leap.lead`
    push: float
    bloom: float
    weight: float
    ease: float
    ease_back: float
    lips: float                         # s, for them to change note
    before: tuple                       # pressure and lips of the note before a slur
    approach: tuple | None
    stop: int | None = None
    release: float = 0.035
    ahead: float = 0.0                  # s before a slur at which the breath began to give way
    slide: tuple | None = None          # s before and after the middle of a slide that moves alone under a slur
    late: float = 0.0                   # samples that the tube has too much at first: the slide is not there yet, or the lips start flat,
    late_time: float = LATE_TIME        # and s for it to go away
    leave: tuple | None = None          # and its first hop
    turns: float = 0.0


@dataclass
class _Shift:
    """The tube goes to another length: the other slot takes over."""
    start: int
    fade: float                         # s
    glide: float                        # s for the length, 0 when it is there at once
    old: float
    slide: tuple | None = None          # as in _Sound: how the length glides


class LivePlayer:
    """Controls: numbers from 0 to 1. `run` gives sound by whole hops of the kernel."""

    def __init__(self, kit, shared=None):
        self.kit, self.tables = kit, shared or tables(kit)
        i = self.instrument = kit.instrument
        self.player = Player(i, kit.calibration, Style())
        self.voice = Voice(i.air, i.lips.width, i.brassiness, roundness=i.lips.roundness, stopped=i.stopped_brassiness)
        self.rng = np.random.default_rng(3)
        self.want = {"breath": MEDIUM, "vibrato": 0.0, "automatic vibrato": 0.0, "vibrato rate": 0.5, "brightness": 0.5, "hand": 0.0, "bend": 0.0}
        self.at = dict(self.want)
        self.articulation, self.bell = "normal", OPEN
        self.t, self.slot, self.phase = 0, 0, 0.0
        self.sound = self.wanted = self.shift = self.held = None        # held: (row, note) for which the tube is set
        self.keys, self.extras, self.strength = [], [], 1.0
        self.quiet = int(ASLEEP * RATE) + 1                             # hops since the last sound
        self.last, self.routes = np.zeros(kernel.CONTROLS), np.zeros(2, np.int64)
        self.last[[kernel.LIP_FREQUENCY, kernel.LIP_OPENING, kernel.LIP_MASS]] = i.lips.settings(i.lips.REFERENCE, 200.0, 0)
        self.last[[kernel.DELAY_A, kernel.DELAY_B]] = i.air.delays[0]
        self.last[kernel.LIP_Q], self.last[kernel.BREATH] = i.lips.quality, i.breath_noise
        self.ungated, self.lean = 0.0, None                             # lean: (first hop, samples) of a slide that leaves for another harmonic
        self.yields = None                      # the breath gives way before a slur: (first hop, share, s for it to come back)
        self.chance = self.touch = None         # of the slur that comes, see `_chance`; (hop of the middle, share of the breath) of a valve that moves
        self.filter = np.zeros(1)
        self.travel, self.speed, self.metal = None, 0.0, np.zeros(2)    # of a slide that the wheel moves: m of tube, share of its noise, filter of this noise

    # --- messages
    @property
    def sounding(self):
        return self.sound is not None or self.wanted is not None

    def control(self, name, value):
        self.want[name] = value

    def forget_breath(self):
        """Back to a medium breath."""
        self.want["breath"] = MEDIUM

    def bend(self, semitones):
        self.want["bend"] = semitones

    def panic(self):
        self.keys.clear()
        self.wanted = None
        if self.sound is not None:
            self._close(self.t, CLOSING)

    def _note(self, pitch, layer):
        name = self.articulation
        a = ARTICULATIONS.get(name, ARTICULATIONS["normal"])
        return Note(0.0, 1.0, pitch, min(layer + a.layers, 4.0), name if name in ARTICULATIONS else "normal", self.bell == STOPPED,
                    "" if self.bell in (OPEN, STOPPED) else self.bell, **WAYS.get(name, {}))

    def note_on(self, pitch, velocity):
        """Whether the instrument has this note."""
        note = self._note(pitch, max(float(layer_of_controller(127 * self.want["breath"])), 0.0))
        try:
            row = self.player._row(note)
        except OutOfRange:
            return False
        if pitch in self.keys:
            self.keys.remove(pitch)
        self.keys.append(pitch)
        s = self.sound
        self.strength = 1 + ATTACK * (2 * velocity / 127 - 1)
        slurred = s is not None and s.stop is None and len(self.keys) > 1 and self._may_slur(s, note)
        self._ask(note, row, slurred)
        return True

    def _may_slur(self, s, note):
        return self.articulation in SLURRED and s.note.articulation not in FIXED and (s.note.mute, s.note.stopped) == (note.mute, note.stopped)

    def _ask(self, note, row, slurred):
        s, now = self.sound, self.t
        if s is not None and not slurred:
            if not s.slurred and now - s.start < TOGETHER * RATE and s.approach is None:
                self.sound, s = None, None              # nothing is heard of it yet
            else:
                self._close(now, CLOSING)
                now += int((TONGUE_BEND if note.approach else TONGUE) * RATE)
        elif s is not None:
            now = self._lead(note, row)
        self.wanted = _Wanted(note, row, slurred, now)

    def _lead(self, note, row):
        """The note before is bent towards the one that comes. Returns the hop of the change."""
        s, now = self.sound, self.t
        change = now + int(LEAN_TIME * RATE)
        same, leap, _, eased, _, glide = self.player._change(row, note, self.held)
        if self._crosses(row):
            self.lean = self.lean or (now, self.player._leaning(row, s.row)[0])
        elif self.instrument.kind in BENDS and row != s.row:
            if self.lean is None:
                self.chance = _chance(self.rng)
                bent = self.player._bent(note, s.note, same, self.chance)
                self.lean = now, self.player._whole(s.row) * (2 ** (-bent.lean / 1200) - 1)
                if self.touch is None or now > self.touch[0] + TOUCH_LASTS * RATE:
                    self.touch = change + int(max(0.5 * glide * bent.pace - TOUCH_AHEAD - BENDS[self.instrument.kind].early,
                                                                       1.5 * BENDS[self.instrument.kind].into - LEAN_TIME) * RATE), bent.touch
            leap = self._eased(leap, self.player._bent(note, s.note, same, self.chance))
        else:
            return now
        self.yields = self.yields[0] if self.yields else now, *self.player._ease(leap, same, eased, False)
        return change

    @staticmethod
    def _eased(leap, bent):
        return replace(leap, ease=min(leap.ease * bent.ease, 0.8))

    def _crosses(self, row):
        """Whether the slide moves, and to another harmonic."""
        i, before = self.instrument, self.sound.row
        return i.kind == "slide" and i.ways[row][1] != i.ways[before][1] and i.slide(row) != i.slide(before)

    def _leant(self, t):
        """Samples that the tube has gained at these hops because the slide leaves, or the lips."""
        return self.lean[1] * np.clip((t - self.lean[0]) / RATE / LEAN_TIME, 0, 1) ** 1.5 if self.lean else np.zeros(np.shape(t))

    def note_off(self, pitch):
        if pitch in self.keys:
            self.keys.remove(pitch)
        if self.wanted is not None:
            if self.wanted.note.pitch != pitch:
                return
            if not self.keys:
                self.wanted.released = True
                return
        s = self.sound
        if self.wanted is None and (s is None or s.note.pitch != pitch or s.stop is not None):
            return
        if self.keys and self.articulation in SLURRED and s is not None:       # the note before comes back
            note = self._note(self.keys[-1], s.note.layer)
            try:
                row = self.player._row(note)
            except OutOfRange:                          # the mute was changed meanwhile
                note = None
            if note is not None and s.stop is None and self._may_slur(s, note):
                self.wanted = _Wanted(note, row, True, self._lead(note, row))
                return
        if self.wanted is not None:
            self.wanted.released = True
        else:
            self._release()

    # --- notes
    def _least(self, s):
        """First hop where a note may stop."""
        c, i = self.kit.calibration, self.instrument
        return s.start + int((0.05 + i.unaided * c.rise[s.row, 2]) * RATE)

    def _release(self):
        s = self.sound
        at = max(self.t, self._least(s))
        if s.note.leave:
            curve = self.tables.bends[self.instrument.bare(s.row)[0], "fall" if s.note.leave < 0 else "doit"]
            if self.shift is not None:
                at = max(at, self.shift.start + int(max(self.shift.fade, self.shift.glide) * RATE) + 1)
            s.leave = curve, at
            at += len(curve[0])
        self._close(at, ARTICULATIONS[s.note.articulation].release)

    def _close(self, at, release):
        s = self.sound
        if s.stop is not None and s.stop + s.release * RATE <= at + release * RATE:
            return
        s.stop, s.release = at, release

    def _begin(self):
        """The note that is asked for takes its place."""
        w, i, style, self.wanted = self.wanted, self.instrument, self.player.style, None
        note, row, now = w.note, w.row, self.t
        a, c = ARTICULATIONS[note.articulation], self.kit.calibration
        slurred = w.slurred and self.sound is not None
        same, leap, gliding, eased, travel, glide = self.player._change(row, note, self.held)
        help_ = float(np.clip(c.rise[row, 2] / HELPED, 0.2, 1.0))
        flat = 0.0
        if slurred and i.kind in BENDS and row != self.sound.row:
            bent = self.player._bent(note, self.sound.note, same, _chance(self.rng) if self.chance is None else self.chance)
            glide, leap, flat = glide * bent.pace, self._eased(leap, bent), self.player._whole(row) * (2 ** (bent.flat / 1200) - 1)
        self.chance = None
        if not slurred:
            self.touch = None
        name = "scoop" if note.approach == SCOOP else "rip"
        approach = self.tables.bends[i.bare(row)[0], name] if note.approach else None
        slides = i.kind == "slide"
        path = None
        if slurred and travel and self.player._shifted(row, self.held[0]):
            path = SLIDE_OUT * slide_scale(travel), SLIDE_IN * slide_scale(travel)
            glide = sum(path)
        late = -self.player._leaning(row, self.sound.row)[1] if slurred and self._crosses(row) else flat
        leant, self.lean = float(self._leant(now)), None
        ahead, self.yields = (now - self.yields[0]) / RATE if slurred and self.yields else 0.0, None
        lips = glide if same and slides else style.slur if same and not eased else leap.lips
        if slurred:
            buzz, lasts = self.player._slur_buzz(row, note, leap, same, help_)
            ease, back = self.player._ease(leap, same, eased, path)
        else:
            buzz, lasts, ease, back = help_ * a.buzz * self.strength, BUZZ_TIME, 0.0, EASE_BACK
        before = self.ungated, *(self.last[k] for k in (kernel.LIP_FREQUENCY, kernel.LIP_OPENING, kernel.LIP_MASS))
        self.sound = _Sound(note, row, now, slurred, i.frequency(note.pitch, style.equal, row), buzz, lasts, leap.rise, leap.lead,
                            0.0 if note.stopped else help_ * a.push * self.strength,
                            a.bloom * self.player._bloom(row, note.stopped) * (2 - self.strength), 0.0 if note.stopped else a.weight, ease, back, lips, before, approach, ahead=ahead, slide=path, late=late,
                            late_time=FLAT_TIME if flat else LATE_TIME)
        drop, was = i.ways[row][2], None if self.held is None else i.ways[self.held[0]][2]
        if self.quiet > QUIET * RATE or approach is not None or self.held is None:
            self.routes[:], self.shift = drop, None
        elif drop != was or note.pitch != self.held[1].pitch:
            old, self.slot = self.last[kernel.DELAY_A + self.slot], 1 - self.slot
            self.routes[self.slot] = drop
            together = slurred and (same or gliding)
            lasts = glide if slurred and same else leap.tube if slurred else style.valve
            self.shift = _Shift(now, min(lasts, 0.06), lasts if together else 0.0, old, path)
        else:
            self.sound.late = leant             # the same note again
        self._noises(was, drop, travel, glide if slurred else style.valve)
        self.held = row, note
        self.travel = None                      # the wheel now starts from another place
        if note.articulation in FIXED:
            self._close(max(now + int(FIXED[note.articulation] * RATE), self._least(self.sound)), a.release)
        elif w.released:
            self._release()

    def _noises(self, was, drop, travel, lasts):
        i, valve = self.instrument, self.player.style.valve
        moved = i.pressed(was) ^ i.pressed(drop) if was is not None else ()
        moves = [Move(valve, valves=len(moved))] * bool(moved) + [Move(max(lasts, 0.08), travel=travel, lasts=max(lasts, 0.08))] * bool(travel)
        if moves:
            sound = np.zeros(int((max(m.time for m in moves) + 0.05) * FS))
            self.player._valves(sound, moves, self.rng)
            self.extras.append((sound, 0))

    # --- pitch wheel
    def _wheel(self, row, layer, cents):
        """For a bend, along time: cents of the tube, cents of the lips beyond it, dynamics lost, m of tube that the slide adds."""
        i, slid = self.instrument, np.zeros_like(cents)
        if i.kind == "slide":
            whole, out = self.player._whole(row) * C / (2 * FS), i.slide(row)
            slid = np.clip(cents, 1200 * np.log2(whole / (whole + i.slide_length - out)), 1200 * np.log2(whole / (whole - out)))
        lips, harmonic = cents - slid, i.ways[row][1]
        down, step = lips < 0, 1200 * np.log2((harmonic + 1) / harmonic)
        off = np.clip(lips * np.where(down, OFF_DOWN, OFF_UP) * min(harmonic / 4, 1.0) ** 1.5, -MOST_DOWN * step, 0.0 if i.kind == "horn" else MOST_UP * step)
        lost = np.where(down, SOFT_DOWN, SOFT_UP) * np.abs(lips) / 100 * np.clip(layer / 2, SOFT_LEAST, 1)
        travel = whole * (2 ** (-slid / 1200) - 1) if i.kind == "slide" else slid
        return cents - (PULL + PULL_LOW / harmonic) * off, off, np.minimum(lost, SOFT_MOST * np.maximum(layer, 0)), travel

    def _breeze(self, travel):
        """The noise of a slide that the wheel moves, for the block."""
        n, before, self.travel = len(travel), self.travel, float(travel[-1])
        speed = 0.0 if before is None else min(abs(self.travel - before) / 2 / (n / RATE) / FAST, 1.5)
        old, self.speed = self.speed, speed
        if not old and not speed:
            return
        noise, self.metal = lfilter([0.03, 0, -0.03], [1, -1.92, 0.94], self.rng.standard_normal(n * kernel.HOP), zi=self.metal)
        level = 10 ** ((self.instrument.slide_noise_db + self.player.style.valve_noise_db) / 20) * 2e-5 / METAL
        self.extras.append((level * np.linspace(old, speed, n * kernel.HOP) * noise, 0))

    # --- sound
    def run(self, hops):
        """Pressure at 1 m, in Pa, at the rate of the kernel."""
        out, done = np.zeros(hops * kernel.HOP), 0
        while done < hops:
            s, w = self.sound, self.wanted
            if s is not None and s.stop is not None and self.t >= s.stop + s.release * RATE:
                self.sound = s = None
            if self.shift is not None and self.t - self.shift.start >= max(self.shift.fade, self.shift.glide) * RATE:
                self.shift = None
            # A tube that fades from one length to another cannot start for a third one. One that glides can.
            free = self.shift is None or self.t - self.shift.start >= self.shift.fade * RATE
            if w is not None and self.t >= w.at and free:
                self._begin()
                s, w = self.sound, None
            ends = [hops - done, LARGEST]
            if w is not None:
                ends.append(w.at - self.t if w.at > self.t else 4)
            if s is not None and s.stop is not None:
                ends.append(int(np.ceil(s.stop + s.release * RATE)) - self.t)
            if self.shift is not None:
                ends += [int(np.ceil(x * RATE)) - self.t + self.shift.start for x in (self.shift.fade, self.shift.glide)]
            n = max(1, min(e for e in ends if e > 0))
            out[done * kernel.HOP:(done + n) * kernel.HOP] = self._block(n)
            self.t += n
            done += n
        return out

    def _ramp(self, name, n):
        """The control along the block."""
        a, b = self.at[name], self.want[name]
        if a == b:
            return np.full(n, a)
        b = a + (b - a) * (1 - np.exp(-n / RATE / SMOOTH.get(name, 0.02)))
        self.at[name] = b if abs(b - self.want[name]) > 1e-4 else self.want[name]
        return a + (b - a) * np.arange(1, n + 1) / n

    def _layer(self, s, n):
        breath = layer_of_controller(127 * self._ramp("breath", n))
        # An accent is louder, but never makes a sound of no breath.
        return breath + ARTICULATIONS[s.note.articulation].layers * np.clip(1 + breath, 0, 1)

    def _block(self, n):
        s = self.sound
        c = np.empty((kernel.CONTROLS, n + 1))
        c[:] = self.last[:, None]
        if s is None:
            c[kernel.MOUTH, 1:] = c[kernel.BUZZ, 1:] = 0.0
            self.quiet += n
            for name in self.at:
                self._ramp(name, n)
            if self.quiet > ASLEEP * RATE:
                if self.quiet - n <= ASLEEP * RATE:
                    self.voice.reset()
                    self.filter[:] = 0.0
                self.last = c[:, -1].copy()
                return self._added(np.zeros(n * kernel.HOP))
        else:
            self.quiet = 0
            self._controls(s, c, np.arange(1, n + 1))
        self.last = c[:, -1].copy()
        out, cup = np.zeros(n * kernel.HOP), np.zeros(n * kernel.HOP)
        self.voice.process(out, cup, c, np.repeat(self.routes[:, None], n, 1))
        tone = 2 * float(self.at["brightness"]) - 1
        out, self.filter = lfilter(*shelf_filter(SHELF_DB * tone), out, zi=self.filter)
        return self._added(out)

    def _controls(self, s, c, step):
        """Fill the columns after the first one."""
        n, style, i, look = len(step), self.player.style, self.instrument, (self.t + step) % len(self.tables.waver)
        since = (self.t + step - s.start) / RATE
        layer = self._layer(s, n)
        # Vibrato.
        depth = DEEPEST * self._ramp("vibrato", n)
        automatic = self._ramp("automatic vibrato", n)
        if automatic.any():
            depth = np.maximum(depth, AUTOMATIC * automatic * _smooth((since - 0.3) / 0.35))
        rate = style.vibrato_hz * 2 ** (self._ramp("vibrato rate", n) - 0.5)
        turns = self.phase + np.cumsum(rate * self.tables.pace[look]) / RATE
        self.phase = turns[-1] % 1.0
        self._ramp("brightness", n)
        wave = depth * np.sin(2 * np.pi * turns)
        cents, wheel = self.tables.waver[look] + wave, 100 * self._ramp("bend", n)
        beyond = 0.0
        if wheel.any():
            moved, beyond, softer, travel = self._wheel(s.row, layer, wheel)
            cents, layer = cents + moved, layer - softer
            if i.kind == "slide":
                self._breeze(travel)
        # A curve of pitch, at the start or at the end.
        bend, tubes, other, lost, helped, turning = 0.0, np.zeros((2, n)), np.zeros(n), 0.0, 0.0, False
        for curve, first in ([(s.approach, s.start)] if s.approach else []) + ([s.leave] if s.leave else []):
            k = self.t + step - first
            here = (k >= 0) & (k < len(curve[0])) if curve is s.approach else k >= 0
            if here.any():
                k = np.clip(k, 0, len(curve[0]) - 1)
                bend, tubes, other, lost, helped = curve[0][k] * here, curve[1][:, k] * here, curve[2][k] * here, curve[3][k] * here, curve[4][k] * here
                turning = bool(curve[2].any())
        place = 0.0
        if s.note.mute == "plunger":
            place = self._ramp("hand", n) * (len(i.mutes["plunger"].openings) - 1)
        pressure, own, opening, mass, delay = self.player._targets(s.row, layer - lost, cents, place, bend, tubes[0], beyond)
        off = s.late * np.exp(-since / s.late_time) + self._leant(self.t + step) if s.late or self.lean else 0.0
        if np.any(off):
            delay, own = delay + off, own / (1 + off / self.player._whole(s.row))
        if s.slurred and since[0] <= s.lips:
            x = slide_path(since - s.slide[0], *s.slide) if s.slide else _smooth(since / s.lips)
            mouth, *lips = s.before
            own, opening, mass = (a ** (1 - x) * b ** x for a, b in zip(np.maximum(lips, 1e-9), (own, opening, mass)))
            pressure = mouth + x * (pressure - mouth)
        self.ungated = float(np.broadcast_to(pressure, n)[-1])
        # Tongue, and buzz of the lips.
        turns = s.turns + np.cumsum(s.frequency * 2 ** (np.broadcast_to(bend, n) / 12)) / RATE
        s.turns = turns[-1] % 1.0
        buzz = s.buzz * np.exp(-since / s.buzz_time)
        if self.t == s.start:
            c[kernel.BUZZ, 0], c[kernel.BUZZ_FREQUENCY, 0] = 0.0, s.frequency     # the kernel then looks where the lips are
        c[kernel.BUZZ, 1:] = 0.0
        if s.slurred:
            c[kernel.BUZZ, 1:], c[kernel.BUZZ_LEAD], buzz = buzz * _smooth(since / s.buzz_rise), s.buzz_lead, 0.0
            c[kernel.BUZZ_FREQUENCY, 1:] = s.frequency * 2 ** (np.broadcast_to(bend, n) / 12)
            gate = easing(since, s.ease, s.ease_back, s.ahead)
            if s.slide:
                gate = gate * light_tongue(since - s.slide[0])
        else:
            gate = _smooth(since / ARTICULATIONS[s.note.articulation].attack) * (
                1 + s.weight * (1 - 0.1 * s.note.layer) + s.push * (1 - 0.15 * s.note.layer) * np.exp(-since / PUSH_TIME)
                - s.bloom * np.exp(-since / BLOOM_TIME))
        if self.yields is not None:
            first, ease, back = self.yields
            gate = gate * easing((self.t + step - first) / RATE - LEAN_TIME, ease, back, LEAN_TIME)
        if self.touch is not None:
            gate = gate * light_tongue((self.t + step - self.touch[0]) / RATE - TOUCH_AHEAD, self.touch[1], BENDS[i.kind].into, BENDS[i.kind].out)
        if s.stop is not None:
            gate = gate * (1 - _smooth((self.t + step - s.stop) / RATE / s.release))
        if s.note.flutter:
            gate = gate * self.tables.flutter[np.minimum(self.t + step - s.start, len(self.tables.flutter) - 1)]
        c[kernel.MOUTH, 1:] = pressure * gate * self.tables.gusts[look] * 10 ** (wave / 1000)
        c[kernel.LIP_FREQUENCY, 1:], c[kernel.LIP_MASS, 1:] = own, mass
        c[kernel.LIP_OPENING, 1:] = opening * (1 + np.maximum(buzz, helped) * np.sin(2 * np.pi * turns))
        self._tube(c, step, delay, place, tubes, other, turning)

    def _tube(self, c, step, delay, place, tubes, other, turning):
        """Lengths of the two slots, and which one is heard."""
        a, b = kernel.DELAY_A + self.slot, kernel.DELAY_A + 1 - self.slot
        c[a, 1:], c[kernel.PLACE_A + self.slot, 1:] = delay, place
        share = 1.0
        if self.shift is not None:
            since = (self.t + step - self.shift.start) / RATE
            if self.shift.glide:                        # the lips hold the harmonic: two lengths at once would stop it
                x = slide_path(since - self.shift.slide[0], *self.shift.slide) if self.shift.slide else _smooth(since / self.shift.glide)
                c[a, 1:] = c[b, 1:] = self.shift.old ** (1 - x) * delay ** x
            share = _smooth(since / self.shift.fade)
        else:
            self.routes[1 - self.slot] = self.routes[self.slot]
            c[kernel.PLACE_A + 1 - self.slot, 1:] = place
            if turning:
                c[b, 1:] = np.clip(delay - tubes[0] + tubes[1], SHORTEST, LONGEST)
                share = 1 - other
        c[kernel.FADE, 1:] = share if self.slot else 1 - share

    def _added(self, out):
        """With the noises of the valves and of the slide."""
        left = []
        for sound, at in self.extras:
            piece = sound[at:at + len(out)]
            out[:len(piece)] += piece
            if at + len(out) < len(sound):
                left.append((sound, at + len(out)))
        self.extras = left
        return out
