"""Puts players in a room: the places of an ensemble, and which way each bell points.

`on_stage` is for any number of players. `in_room` is the simpler one, for bells that point at the microphones or away from them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

from ..acoustics.paths import image_sources, mirrors
from ..acoustics.room_reverb import RoomReverb
from ..model.bore import C
from ..wav import RATE

LARGEST_INDEX = 10.0                    # of the directivity, as a ratio of powers
TAPS = 255
BLOCK = 64 * 7500                       # samples: a multiple of the blocks of the reverb
HEIGHT = 1.45                           # m, of a bell


def all_around(x, bell_radius):
    """The mean pressure around a bell (in power), from that on its axis: the high notes of a sound go forward only. Rate of the files."""
    return _softer(x, bell_radius, 0.5)


def behind(x, bell_radius):
    """The pressure behind a bell, from that on its axis: duller still. An assumption, as the player is not computed."""
    return _softer(x, bell_radius, 0.75)


def _softer(x, bell_radius, power):
    f = np.fft.rfftfreq(TAPS + 1, 1 / RATE)
    index = np.minimum(1 + (2 * np.pi * f / C * bell_radius) ** 2, LARGEST_INDEX)
    h = np.roll(np.fft.irfft(index ** -power), TAPS // 2)[:TAPS] * np.hanning(TAPS + 2)[1:-1]
    return fftconvolve(x, h, "full")[TAPS // 2:][:len(x)]


def in_room(room, setup, conductor, players, tail=2.0, backward=False):
    """Stereo sound at RATE. players: [(pressure at 1 m at RATE, bell radius, (x, y) from the conductor in m: to the right, to the hall)].

    The bells are taken as pointing at the microphones or, if `backward`, the other way, as those of horns."""
    if not players:
        raise ValueError("at least one player is needed")
    size = max(len(x) for x, _, _ in players)
    ahead = np.array([np.pad(behind(x, r) if backward else x, (0, size - len(x))) for x, r, _ in players])
    around = np.array([np.pad(all_around(x, r), (0, size - len(x))) for x, r, _ in players])
    positions = [(conductor[0] + at[0], conductor[1] + at[1], HEIGHT) for _, _, at in players]
    microphones = setup.microphones(conductor)
    direct = RoomReverb(room, positions, microphones, RATE, (1.0, 0.0, 0.0)).render(ahead, tail)
    return direct + RoomReverb(room, positions, microphones, RATE, (0.0, 1.0, 1.0)).render(around, tail)


@dataclass(frozen=True)
class Bell:
    """Where the bell of an instrument is and points, for a player who faces the hall."""
    yaw: float                          # degrees, positive to the right as the hall sees it
    tilt: float                         # degrees, positive upwards
    height: float                       # m
    balance_db: float = 0.0             # gain that makes the instruments equally loud in a room, at the same dynamics,
    dry_db: float = 0.0                 # and without a room, where only the sound on the axis is heard


# By `Instrument.kind`. Usual ways of holding them: a horn points behind the player, on their right-hand side, and a tuba up.
# The gains were set by the loudness of ITU-R BS.1770 at mf, over the range of each instrument and the seats of five players, in the four rooms of the plug-in.
BELLS = {"valved": Bell(0.0, -10.0, 1.45), "slide": Bell(0.0, -5.0, 1.4, -1.8, -1.6), "horn": Bell(-150.0, -10.0, 0.9, 3.0, 1.0), "tuba": Bell(0.0, 75.0, 1.4, 0.7, -0.8)}


@dataclass(frozen=True)
class Seat:
    """From the conductor, in m: to the right as the hall sees it, and to the hall. yaw: degrees, where the player looks, 0 being the hall."""
    x: float
    y: float
    yaw: float = 0.0


NEAREST = 1.5                           # m, from the conductor to the first row
DEPTH = 1.15                            # between two rows, as a share of the space between two players
WIDEST = 140.0                          # degrees, of an arc
LONGEST = 8                             # players in an arc; more of them make several, one behind the other


def _rows(counts, spacing, shift=0.0):
    """Rows from the front, each centred. shift: of the rows, one way then the other, as a share of the spacing."""
    return [Seat((k - (n - 1) / 2 + shift * (-1) ** (row + 1)) * spacing, -NEAREST - row * DEPTH * spacing) for row, n in enumerate(counts) for k in range(n)]


def line(count, spacing):
    return _rows([count], spacing)


def square(count, spacing):
    """Four players are its corners. Other numbers fill it from the front."""
    side = int(np.ceil(np.sqrt(count)))
    return _rows([min(side, count - k) for k in range(0, count, side)], spacing)


def two_rows(count, spacing):
    """Those behind stand between those in front."""
    front = (count + 1) // 2
    return _rows([front, count - front], spacing, 0.0 if count % 2 else 0.25)


def arc(count, spacing):
    """Around the conductor, whom everyone faces. The longest arcs come first."""
    arcs = -(-count // LONGEST)
    counts = [count // arcs + (k < count % arcs) for k in range(arcs)]
    nearest, out = max(NEAREST, (counts[0] - 1) * spacing / np.radians(WIDEST)), []
    for k, n in enumerate(counts):
        radius = nearest + k * DEPTH * spacing
        angles = (np.arange(n) - (n - 1) / 2) * spacing / nearest        # those behind stand on the same rays, or between two
        out += [Seat(float(radius * np.sin(a)), float(-radius * np.cos(a)), float(-np.degrees(a))) for a in angles]
    return out


LAYOUTS = {"line": line, "square": square, "arc": arc, "two_rows": two_rows}


def seats(layout, count, spacing=1.3):
    """Places of the players, from the left of the first row, as the hall sees them."""
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}: choose one of {', '.join(LAYOUTS)}")
    return LAYOUTS[layout](count, spacing)


def bell_axis(bell, seat):
    """Unit vector, in the axes of the room."""
    a, b = np.radians(bell.yaw + seat.yaw), np.radians(bell.tilt)
    return np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])


def share_of_axis(directions, axis):
    """How much of the sound of the axis goes in these directions, the rest being the sound from behind: 1 ahead, 0 behind.

    So chosen that the high notes, over a sphere, add up to about their mean of `all_around`."""
    cosine = np.clip(np.asarray(directions) @ axis, -1, 1)
    dullest = LARGEST_INDEX ** -0.75
    return (LARGEST_INDEX ** (-0.75 * np.sqrt((1 - cosine) / 2)) - dullest) / (1 - dullest)


def _towards(path):
    return path / np.maximum(np.linalg.norm(path, axis=-1, keepdims=True), 1e-9)


@dataclass(frozen=True)
class Placed:
    """A player on the stage."""
    ahead: np.ndarray                   # pressure at 1 m on the axis of the bell, at RATE
    back: np.ndarray                    # and behind it: see `behind`
    seat: Seat
    bell: Bell


def on_stage(room, setup, conductor, players, tail=2.0, only=None):
    """Stereo sound at RATE. The direct sound and the reflections leave each bell in their own direction. conductor: (x, y) in the room.

    only: number of a player heard alone. The sounds of all of them, each alone, add up to that of the ensemble."""
    return np.concatenate(list(on_stage_in_blocks(room, setup, conductor, players, tail, only)), axis=1)


def on_stage_in_blocks(room, setup, conductor, players, tail=2.0, only=None):
    """The same sound, block after block of BLOCK samples or less: a whole piece with many players would not fit in the memory of a small computer."""
    if not players:
        raise ValueError("at least one player is needed")
    size = max(len(p.ahead) for p in players) + int(tail * RATE)
    positions = [(conductor[0] + p.seat.x, conductor[1] + p.seat.y, p.bell.height) for p in players]
    microphones = setup.microphones(conductor)
    ears = np.array([m.position for m in microphones], float)
    signs, everywhere = mirrors(), (LARGEST_INDEX ** -0.5 - LARGEST_INDEX ** -0.75) / (1 - LARGEST_INDEX ** -0.75)
    direct, images = [], []
    for p, at in zip(players, positions):
        axis = bell_axis(p.bell, p.seat)
        share = share_of_axis(_towards(ears - at), axis)
        # A mirror turns the way from the image back into that from the bell.
        reflected = share_of_axis(_towards(ears[:, None] - image_sources(at, room.size)[0]) * signs, axis)
        direct += [share, 1 - share]
        images += [reflected, 1 - reflected]
    gains = np.array(direct), np.array(images), np.tile([everywhere, 1 - everywhere], len(players))
    reverb = RoomReverb(room, np.repeat(positions, 2, axis=0), microphones, RATE, gains=gains)
    heard = players if only is None else [players[only]]
    if only is not None:
        reverb.keep((2 * only, 2 * only + 1))
    for begin in range(0, size, BLOCK):
        count = min(BLOCK, size - begin)
        sources, out = np.zeros((2 * len(heard), count)), np.zeros((2, count))
        for k, p in enumerate(heard):
            for row, x in ((2 * k, p.ahead[begin:begin + count]), (2 * k + 1, p.back[begin:begin + count])):
                sources[row, :len(x)] = 10 ** (p.bell.balance_db / 20) * x
        reverb.process(sources, out)
        yield out
