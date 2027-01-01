"""Any number of musicians, of any instruments. Each listens to one channel; those who share one play in unison, not quite together.
`unison` makes them all play the same part."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace

import numpy as np

from .. import wav
from .player import TOUCH, Player, Style
from .stage import BELLS, Placed, behind, on_stage, seats

CHANNELS = 999                          # more than the 16 of MIDI: an ensemble plays scores, where each line has its own
# What makes two players of the same part differ, with `human` at 1. Assumptions, to be judged by ear.
TUNING, TUNING_SPREAD = 1.5, 4.0        # cents: standard deviation of each, and half of the distance between the ends of a unison
LATE, TIMING, LATEST = 0.006, 0.016, 0.040      # s: standard deviation of the habit of each, and of each note; the most for a note
ENDING = 0.020                          # s, standard deviation of the end of a note before a silence
LAYER = 0.06                            # of the loudness, in dynamics
BRIGHTNESS = 0.10
VIBRATO_HZ, VIBRATO_DEPTH = 0.04, 0.12  # as shares
CROSS = 0.005                           # s, from the directivity of one mute to that of the next
MOST_HUMAN = 3.0
PASSAGE, SILENCE, RING = 20.0, 0.6, 0.5      # s: a long part is computed in passages of at least this, cut where the player rests for so long; what still rings then


@dataclass(frozen=True)
class Musician:
    instrument: object
    calibration: object
    channel: int                        # 1 to CHANNELS
    # Players who listen to each other correct a part of what their instruments do: half of it, by assumption.
    style: Style = Style(equal=0.5)
    level_db: float = 0.0               # at the mixing desk: the timbre stays that of the dynamics that are played


@dataclass(frozen=True)
class Part:
    """What a channel receives. The curves are those of `Player.controls`."""
    notes: list
    breath: tuple | None = None
    wheel: tuple | None = None
    hand: tuple | None = None


@dataclass(frozen=True)
class Performance:
    players: list                       # `Placed`, one per musician
    refused: dict = field(default_factory=dict)         # musician, from 0 -> notes that the instrument does not have
    broken: dict = field(default_factory=dict)          # musician, from 0 -> glissandos that are only slurred
    unheard: tuple = ()                 # channels with notes that nobody listens to

    def in_room(self, room, setup, conductor, tail=2.0, only=None):
        return on_stage(room, setup, conductor, self.players, tail, only)


def _onsets(notes):
    return np.array(sorted({n.start for n in notes}))


class Ensemble:
    def __init__(self, musicians, layout="arc", spacing=1.3, human=1.0, seed=1, unison=False):
        """spacing: m between two players. human: how far each musician departs from the part, on its own, in unison or not;
        0 plays exactly together and in tune, 1 is usual, 3 the most.
        unison: everyone plays the first channel that has notes, whatever their own; an instrument that does not reach them plays octaves away."""
        self.musicians = tuple(musicians)
        if not self.musicians:
            raise ValueError("an ensemble has at least one musician")
        if any(m.channel not in range(1, CHANNELS + 1) for m in self.musicians):
            raise ValueError(f"a channel goes from 1 to {CHANNELS}")
        if not 0 <= human <= MOST_HUMAN:
            raise ValueError(f"the humanisation goes from 0 to {MOST_HUMAN:g}")
        self.seats, self.human, self.seed = seats(layout, len(self.musicians), spacing), human, seed
        self.unison = unison
        self.styles = self._styles()

    def _rng(self, k, use):
        return np.random.default_rng((self.seed, k, use))

    def _channel(self, musician, parts=None):
        """What a musician listens to. In unison, the first channel that has notes."""
        if not self.unison:
            return musician.channel
        return min((c for c, p in (parts or {}).items() if p.notes), default=1)

    @staticmethod
    def _in_reach(player, part):
        """The part moved by the octaves that leave the fewest notes out, and the least of them."""
        def moved(octaves):
            return [replace(n, pitch=n.pitch + 12 * octaves) for n in part.notes]
        best = min((0, -1, 1, -2, 2, -3, 3, -4, 4), key=lambda o: (len(player.refused(moved(o))), abs(o)))
        return replace(part, notes=moved(best))

    def _styles(self):
        """That of each musician, with its small differences."""
        out = [None] * len(self.musicians)
        for channel in {self._channel(m) for m in self.musicians}:
            group = [k for k, m in enumerate(self.musicians) if self._channel(m) == channel]
            # A unison is spread evenly: by chance alone, two players could be too close to be heard as two.
            spread = self._rng(channel, 0).permutation(np.linspace(-1, 1, len(group))) if len(group) > 1 else [0.0]
            for k, place in zip(group, spread):
                style, x = self.musicians[k].style, self.human * self._rng(k, 1).standard_normal(4)
                out[k] = replace(
                    style, seed=style.seed + self.seed * 1000 + 10 * k, tuning=style.tuning + TUNING * x[0] + self.human * TUNING_SPREAD * place,
                    brightness=float(np.clip(style.brightness + BRIGHTNESS * x[1], -1, 1)), vibrato_hz=style.vibrato_hz * (1 + VIBRATO_HZ * x[2]),
                    vibrato_cents=style.vibrato_cents * max(0.0, 1 + VIBRATO_DEPTH * x[3]), vibrato_phase=style.vibrato_phase + self.human * self._rng(k, 2).random())
        return out

    def _own(self, k, part):
        """The part as musician k plays it: a little early or late, louder or softer. Time is bent as a whole, so that notes that touch or overlap still do."""
        rng, notes = self._rng(k, 3), part.notes
        onsets = _onsets(notes)
        if not self.human or not len(onsets):
            return part
        late, louder = self.human * LATE * rng.standard_normal(), self.human * LAYER * float(np.clip(rng.standard_normal(), -2, 2))
        gaps = np.diff(onsets, prepend=-np.inf, append=np.inf)
        most = np.minimum(self.human * LATEST, 0.2 * np.minimum(gaps[:-1], gaps[1:]))
        moved = np.clip(late + self.human * TIMING * rng.standard_normal(len(onsets)), -most, most)
        moved = np.where(onsets + moved < 0, -moved, moved)         # nothing can come before the beginning: late instead, not all at once

        def when(t):
            return t + np.interp(t, onsets, moved)

        def curve(c):
            return None if c is None else (when(np.asarray(c[0], float)), c[1])

        def ending(n):
            """What a note before a silence is longer or shorter by."""
            after = onsets[onsets > n.start + TOUCH]
            silence = after[0] - n.start - n.duration if len(after) else np.inf
            most = max(0.0, min(self.human * LATEST, 0.2 * silence, 0.2 * n.duration)) if silence > TOUCH else 0.0
            return float(np.clip(self.human * ENDING * ends.standard_normal(), -most, most))

        own, ends = [], self._rng(k, 4)
        for n in notes:
            start = float(when(n.start))
            own.append(replace(n, start=start, duration=float(when(n.start + n.duration)) + ending(n) - start, layer=n.layer + louder * np.clip(1 + n.layer, 0, 1)))
        breath = curve(part.breath)
        if breath is not None:
            layers = np.asarray(breath[1], float)
            breath = breath[0], layers + louder * np.clip(1 + layers, 0, 1)         # silence stays silence
        return Part(own, breath, curve(part.wheel), curve(part.hand))

    def play(self, parts, tail=0.5, threads=None, tell=lambda done, count: None):
        """parts: channel -> `Part`, or a list of notes. `Performance`, each musician being computed alone. tell: called after each passage."""
        parts = {channel: p if isinstance(p, Part) else Part(list(p)) for channel, p in parts.items()}
        length = max((n.start + n.duration for p in parts.values() for n in p.notes), default=0.0)

        def ready(k):
            """(player, its own part, the part as asked)."""
            m = self.musicians[k]
            asked = parts.get(self._channel(m, parts), Part([]))
            part, player = self._own(k, asked), Player(m.instrument, m.calibration, self.styles[k])
            return player, self._in_reach(player, part) if self.unison else part, asked

        def one(player, begin, notes, part):
            """A passage: (first sample, sound at the rate of the files)."""
            at = round(begin * wav.RATE)
            begin = at / wav.RATE
            curves = [None if c is None else (np.asarray(c[0], float) - begin, c[1]) for c in (part.breath, part.wheel, part.hand)]
            player = Player(player.instrument, player.calibration, replace(player.style, seed=player.style.seed + at)) if at else player
            return at, wav.to_file_rate(player.render([replace(n, start=n.start - begin) for n in notes], *curves[:2], tail, curves[2])[0]).astype(np.float32)

        cast = [ready(k) for k in range(len(self.musicians))]
        jobs = [(k, player, begin, notes, part) for k, (player, part, _) in enumerate(cast) for begin, notes in passages(part.notes)]
        found = [[] for _ in cast]
        with ThreadPoolExecutor(threads or os.cpu_count()) as pool:
            waiting = {pool.submit(one, *job): k for k, *job in jobs}
            try:
                for done, job in enumerate(as_completed(waiting), 1):
                    found[waiting[job]].append(job.result())
                    tell(done, len(jobs))
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        played = []
        for (player, part, asked), pieces, m in zip(cast, found, self.musicians):
            written = {id(own): n for own, n in zip(part.notes, asked.notes)}        # what is reported is what was asked
            ahead = np.zeros(max((at + len(x) for at, x in pieces), default=int((length + tail) * wav.RATE)), np.float32)
            for at, x in sorted(pieces, key=lambda p: p[0]):
                ahead[at:at + len(x)] += x
            played.append((ahead, _back(m.instrument, part.notes, ahead) if part.notes else ahead, [written[id(n)] for n in player.refused(part.notes)],
                           [written[id(n)] for n in player.broken_glissandos(part.notes)]))
        placed = [Placed(ahead * gain, back * gain, seat, BELLS[m.instrument.kind]) for (ahead, back, _, _), seat, m in zip(played, self.seats, self.musicians)
                  for gain in (10 ** (m.level_db / 20),)]
        heard = {self._channel(m, parts) for m in self.musicians}
        return Performance(placed, {k: p[2] for k, p in enumerate(played) if p[2]}, {k: p[3] for k, p in enumerate(played) if p[3]},
                           tuple(sorted(c for c, p in parts.items() if p.notes and c not in heard)))


def passages(notes):
    """[(where it begins, s, its notes)]: a part cut where the player rests, so that a whole piece does not have to be held at once."""
    out, begin, until = [], 0.0, -np.inf
    for n in sorted(notes, key=lambda n: n.start):
        if out and n.start - until >= SILENCE + RING and n.start - begin >= PASSAGE:
            begin = n.start - SILENCE / 2
            out.append((begin, []))
        elif not out:
            out.append((0.0, []))
        out[-1][1].append(n)
        until = max(until, n.start + n.duration)
    return out


def _back(instrument, notes, ahead):
    """What goes behind the bell. A mute makes its opening smaller, from the first note that has it."""
    changes = [(0.0, notes[0].mute)]
    for n in sorted(notes, key=lambda n: n.start):
        if n.mute != changes[-1][1]:
            changes.append((n.start, n.mute))
    radius = {mute: instrument.source_radius(mute) for _, mute in changes if not mute or mute in instrument.mutes}
    every = {mute: behind(ahead, r) for mute, r in radius.items()}
    t, out = np.arange(len(ahead)) / wav.RATE, None
    for start, mute in changes:
        if mute not in every:           # its notes were refused
            continue
        out = every[mute] if out is None else out + np.clip((t - start) / CROSS + 1, 0, 1) * (every[mute] - out)
    return np.zeros(len(ahead)) if out is None else out
