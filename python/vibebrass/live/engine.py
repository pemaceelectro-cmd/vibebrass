"""From timed messages to blocks of stereo sound. Knows nothing of MIDI ports or audio devices."""
from __future__ import annotations

import heapq
from collections import deque
from itertools import count

import numpy as np

from ..acoustics.room_reverb import place
from ..dsp.air_column import FS
from ..dsp.brass_kernel import HOP
from .player import LARGEST, LivePlayer, tables
from .rate import Resampler

KNEE = 0.7               # of full scale: above it the output bends instead of being cut


def bend_peaks(x):
    """Full scale is never passed. In place; returns how many samples were bent."""
    high = np.abs(x) > KNEE
    if not high.any():
        return 0
    y = x[high]
    x[high] = np.sign(y) * (KNEE + (1 - KNEE) * np.tanh((np.abs(y) - KNEE) / (1 - KNEE)))
    return int(high.sum())


class Engine:
    """One instrument. Messages are tuples:

    ("on", note, velocity), ("off", note), ("bend", semitones), ("control", name, 0..1), ("articulation", name), ("bell", name of a mute),
    ("volume", gain), ("room", gain), ("reset",), ("panic",)
    """

    def __init__(self, kit, fs=48000, room=None):
        self.kit, self.fs = kit, float(fs)
        self.time = 0                                # hops
        self.queue, self.order = [], count()
        self.volume = self.reached = 1.0
        self.wet = self.wet_reached = 0.0
        self.faults = self.bent = self.refused = 0
        self.failure = ""
        self.recent = deque(maxlen=8)                # articulations, mutes and refusals, for the display
        self.tables, self.player = tables(kit), None
        self.reverb = None
        if room is not None:
            self.reverb = place(room, [(0.5 * room.width, 0.2 * room.length, 1.2)], fs=self.fs, levels=(0.0, 1.0, 1.0))
        self._fresh()

    def _fresh(self):
        before, self.player = self.player, LivePlayer(self.kit, self.tables)
        if before is not None:                       # after a fault: the controls stay where they are
            self.player.want.update(before.want)
            self.player.articulation, self.player.bell = before.articulation, before.bell
        self.rate = Resampler(1, FS, self.fs)
        self.kept = np.zeros(0)                      # sound beyond the last block: the player computes whole hops
        self.queue.clear()

    def tell(self, message, offset=0):
        """offset: hops from the start of the next block."""
        heapq.heappush(self.queue, (self.time + int(offset), next(self.order), message))

    @property
    def delay(self):
        """Seconds that the change of rate adds."""
        return self.rate.delay

    def _do(self, message):
        kind, *rest = message
        player = self.player
        if kind == "on":
            if not player.note_on(rest[0], max(1, min(127, rest[1]))):
                self.refused += 1
                self.recent.append(("refused", rest[0]))
        elif kind == "off":
            player.note_off(rest[0])
        elif kind == "bend":
            player.bend(rest[0])
        elif kind == "control":
            if rest[0] in self.kit.controls:
                player.control(rest[0], min(1.0, max(0.0, rest[1])))
        elif kind == "articulation":
            if rest[0] in self.kit.articulations:
                player.articulation = rest[0]
                self.recent.append(("articulation", rest[0]))
        elif kind == "bell":
            if rest[0] in self.kit.ready:
                player.bell = rest[0]
                self.recent.append(("bell", rest[0]))
            elif rest[0] in self.kit.bells:
                self.recent.append(("unready", rest[0]))
        elif kind == "volume":
            self.volume = max(0.0, rest[0])
        elif kind == "room":
            self.wet = max(0.0, rest[0])
        elif kind == "reset":
            player.forget_breath()
            player.control("vibrato", 0.0)
        elif kind == "panic":
            player.panic()

    def _sound(self, samples):
        """Samples at the rate of the player."""
        pieces, have = [self.kept], len(self.kept)
        while have < samples:
            while self.queue and self.queue[0][0] <= self.time:
                self._do(heapq.heappop(self.queue)[2])
            hops = min(-(-(samples - have) // HOP), LARGEST)
            if self.queue:
                hops = min(hops, max(1, self.queue[0][0] - self.time))
            pieces.append(self.player.run(hops))
            self.time += hops
            have += hops * HOP
        x = np.concatenate(pieces)
        self.kept = x[samples:].copy()
        return x[:samples]

    def process(self, out, events=()):
        """Fill out [sample, 2]. events: (sample of this block, message)."""
        n = len(out)
        need = self.rate.need(n)
        for offset, message in events:
            self.tell(message, offset * need / n / HOP)
        try:
            x = self._sound(need)
            if not np.all(np.isfinite(x)):
                raise FloatingPointError("the simulation is not stable")
            x = self.rate.give(x[None], n)
        except Exception as error:                   # noqa: BLE001  the sound must go on: a new player, at rest
            self.faults += 1
            self.failure = f"{type(error).__name__}: {error}"
            self._fresh()
            out[:] = 0.0
            return
        x = x * (self.kit.gain * np.linspace(self.reached, self.volume, n))
        self.reached = self.volume
        y = np.repeat(x, 2, 0)
        if self.reverb is not None and (self.wet > 0 or self.wet_reached > 0):
            wet = np.zeros((2, n))
            self.reverb.process(np.ascontiguousarray(x), wet)
            y = y + wet * np.linspace(self.wet_reached, self.wet, n)
            self.wet_reached = self.wet
        self.bent += bend_peaks(y)
        out[:] = y.T

    @property
    def sounding(self):
        return self.player.sounding


def warm(kit, fs, room=None):
    """Play every way of playing once, without a device: what is compiled at the first call must not be so live."""
    engine, out = Engine(kit, fs, room), np.zeros((256, 2))
    middle = (kit.lowest + kit.highest) // 2
    playable = [n for n in (middle, middle + 2, middle - 5) if n in kit.instrument.notes]
    engine.tell(("room", 1.0))
    engine.tell(("control", "automatic vibrato", 1.0))
    for bell in kit.bells:
        engine.tell(("bell", bell))
        for name in kit.articulations if bell == kit.bells[0] else kit.articulations[:1]:
            engine.tell(("articulation", name))
            for kind in ("on", "off"):
                for note in playable:
                    engine.tell((kind, note, 100))
                    for _ in range(4):
                        engine.process(out)
    for name in kit.controls:
        for value in (1.0, 0.0):
            engine.tell(("control", name, value))
            engine.process(out)
    if engine.faults:
        raise RuntimeError(f"this instrument cannot be played live: {engine.failure}")


__all__ = ["Engine", "warm"]
