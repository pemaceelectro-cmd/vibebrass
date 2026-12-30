"""Mutes put in the bell of a brass instrument, computed from their dimensions with the same transfer matrices as the bore.

    straight   a hollow cone, open inside the bell and shut outside, held by corks: the sound leaves by the ring between the cone and the bell
    cup        the same cone with a cup at its end, which faces the bell: the sound also has to go through the cup and the slit around it
    harmon     a chamber sealed in the bell by a ring of cork: all the sound goes through the chamber, and leaves by a small hole. Without its stem
    plunger    a rubber cup that a hand holds in front of the bell, closer or farther

The straight mute and the cup are open cavities beside the way of the sound: below the resonance of the instrument they add one of their own,
and the notes near it are harder to play, as on a real instrument. The walls do not vibrate.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .bore import C, RHO, radiation_impedance, through

SECTIONS = 60                           # cylinders of a cone
DULL, SMOOTH = 6.0, 1.0                 # losses in the cavity of a cone, and in a chamber of metal, against those of a smooth tube. Assumptions
NAMES = ("straight", "cup", "harmon", "plunger")


@dataclass(frozen=True)
class Slit:
    """The way out between the rim of a cup and the bell that it faces, and the air in the cup."""
    cup_radius: float                   # m, of its rim
    cup_volume: float                   # m3
    rim: float                          # m, length of the slit
    absorption: float = 0.0             # of the bottom of the cup: its conductance, against that of the open air

    def leave(self, f, gap):
        """Pressure and flow in the cup for a flow of 1 m3/s out of the slit."""
        area = 2 * np.pi * self.cup_radius * gap
        u = np.ones_like(f, complex)
        # The ring radiates like a piston of the same area.
        p = radiation_impedance(f, np.sqrt(area / np.pi)) * u
        p, u = through(p, u, f, np.sqrt(area / np.pi), self.rim, gap)
        return p, u + p * (2j * np.pi * f * self.cup_volume / (RHO * C * C) + self.absorption * np.pi * self.cup_radius ** 2 / (RHO * C))


@dataclass(frozen=True)
class Straight:
    length: float                       # m, of the cone, from the plane of the bell inwards
    inner_radius: float                 # at the end in the bell, which is open
    outer_radius: float                 # at the other end, which is shut
    gap: float                          # least distance to the bell, which the corks give
    level_db: float = 0.0               # against the open instrument, in the middle of the range, for the same effort or so
    level_slope_db: float = 0.0         # more by octave

    openings = (0.0,)
    rings = True                        # its cavity is heard for longer than the bell

    def radius(self, distance):
        return self.outer_radius + (self.inner_radius - self.outer_radius) * distance / self.length

    def _cavity(self, f):
        """Impedance of the inside of the cone, seen from its open end."""
        step = self.length / SECTIONS
        p, u = np.ones_like(f, complex), np.zeros_like(f, complex)
        for x in (np.arange(SECTIONS) + 0.5) * step:
            p, u = through(p, u, f, float(self.radius(x)), step, float(self.radius(x)) / DULL)
        return p / u + 2j * np.pi * f * RHO * 0.6 * self.inner_radius / (np.pi * self.inner_radius ** 2)

    def _exit(self, bore, f):
        """Pressure and flow at the plane of the bell, in the ring."""
        u = np.ones_like(f, complex)
        ring = bore.bell_radius ** 2 - min(self.outer_radius, bore.bell_radius - self.gap) ** 2
        return radiation_impedance(f, np.sqrt(ring)) * u, u

    def before(self, bore, f, opening=0.0):
        """(pressure, flow, m from the open end): what the bell sees where the mute starts, for a flow of 1 m3/s into the room."""
        p, u = self._exit(bore, f)
        edges = self.length * np.linspace(0, 1, SECTIONS + 1) ** 1.5
        for a, b in zip(edges[:-1], edges[1:]):
            bell = bore.bell((a + b) / 2)
            gap = max(bell - float(self.radius((a + b) / 2)), self.gap)
            p, u = through(p, u, f, np.sqrt(bell ** 2 - (bell - gap) ** 2), b - a, gap)
        return p, u + p / self._cavity(f), self.length

    def source_radius(self, bore):
        return bore.bell_radius

    def scaled(self, by, **kw):
        """The mute of a larger bell."""
        return replace(self, **({n: getattr(self, n) * by for n in ("length", "inner_radius", "outer_radius", "gap")} | kw))


@dataclass(frozen=True)
class Cup(Straight):
    cup_radius: float = 0.05
    cup_volume: float = 1e-4
    cup_gap: float = 4e-3               # m, between its rim and the bell
    rim: float = 8e-3

    def _exit(self, bore, f):
        return Slit(self.cup_radius, self.cup_volume, self.rim).leave(f, self.cup_gap)

    def scaled(self, by, **kw):
        more = {n: getattr(self, n) * by for n in ("cup_radius", "cup_gap", "rim")} | {"cup_volume": self.cup_volume * by ** 3}
        return super().scaled(by, **(more | kw))


@dataclass(frozen=True)
class Harmon:
    length: float                       # m, of the chamber
    depth: float                        # m from the plane of the bell to the cork
    inner_radius: float                 # of the entry, in the bell
    chamber_radius: float
    hole_radius: float
    hole_length: float                  # with the short tube that goes into the chamber
    level_db: float = 0.0
    level_slope_db: float = 0.0

    openings = (0.0,)
    rings = True                        # its cavity is heard for longer than the bell

    def before(self, bore, f, opening=0.0):
        u = np.ones_like(f, complex)
        p = radiation_impedance(f, self.hole_radius) * u
        p, u = through(p, u, f, self.hole_radius, self.hole_length + 0.6 * self.hole_radius)
        step = self.length / SECTIONS
        for x in (np.arange(SECTIONS) + 0.5) / SECTIONS:                    # from the hole to the entry: wide, then a cone
            radius = self.inner_radius + (self.chamber_radius - self.inner_radius) * min(1.0, 1.6 * (1 - x))
            p, u = through(p, u, f, radius, step, radius / SMOOTH)
        return p, u, self.depth

    def source_radius(self, bore):
        return self.hole_radius

    def scaled(self, by, **kw):
        return replace(self, **({n: getattr(self, n) * by for n in ("length", "depth", "inner_radius", "chamber_radius", "hole_radius", "hole_length")} | kw))


@dataclass(frozen=True)
class Plunger:
    cup_radius: float
    cup_volume: float
    rim: float
    closed_gap: float                   # m, against the bell: the hand never seals it
    open_gap: float
    absorption: float                   # of the rubber and of the hand, see Slit
    level_db: float = 0.0
    level_slope_db: float = 0.0

    openings = (0.0, 0.25, 0.5, 0.75, 1.0)          # computed; the engine goes from one to the next
    rings = False

    def before(self, bore, f, opening=0.0):
        gap = self.closed_gap * (self.open_gap / self.closed_gap) ** opening
        return (*Slit(self.cup_radius, self.cup_volume, self.rim, self.absorption * (1 - opening)).leave(f, gap), 0.0)

    def source_radius(self, bore):
        return bore.bell_radius

    def scaled(self, by, **kw):
        more = {n: getattr(self, n) * by for n in ("cup_radius", "rim", "closed_gap", "open_gap")} | {"cup_volume": self.cup_volume * by ** 3}
        return replace(self, **(more | kw))
