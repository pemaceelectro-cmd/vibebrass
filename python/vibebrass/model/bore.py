"""Air column of a brass instrument, computed from its bore: input impedance, and the filters of the waveguide.

    lips | cup (volume) | throat (short narrow tube) | backbore | leadpipe | cylinder, valves | bell | open air

Transfer matrices of short lossy cylinders, after Causse, Kergomard and Lurton (JASA 75, 1984). The wide end radiates like a
baffled piston. SI units; temperature of the air inside: 27 degrees C, between that of the breath and that of the room.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j1, struve

RHO, C = 1.177, 347.2                   # kg/m3, m/s
LOSS = 3.0e-5                           # attenuation of a tube: LOSS sqrt(f) / radius, Np/m


@dataclass(frozen=True)
class Bore:
    cup_volume: float                   # m3
    throat_radius: float                # m
    throat_length: float                # m
    backbore_length: float
    entry_radius: float                 # start of the leadpipe
    leadpipe_length: float
    tube_radius: float                  # cylinder and valves
    tube_length: float                  # no valve down, tuning slide included
    bell_length: float
    bell_radius: float
    bell_flare: float                   # exponent of the Bessel horn: small, the end opens abruptly

    @property
    def compliance(self):
        """m3/Pa, of the air of the cup."""
        return self.cup_volume / (RHO * C * C)

    @property
    def inertance(self):
        """kg/m4, of the air of the throat."""
        return RHO * self.throat_length / (np.pi * self.throat_radius ** 2)

    @property
    def tube_impedance(self):
        return RHO * C / (np.pi * self.tube_radius ** 2)

    def bell(self, distance):
        """Radius at a distance from the open end."""
        x0 = self.bell_length / ((self.bell_radius / self.tube_radius) ** (1 / self.bell_flare) - 1)
        return self.bell_radius * ((distance + x0) / x0) ** -self.bell_flare

    def mouthpipe(self, step):
        """Radii of cylinders of length `step`, from the throat to the tube. The backbore opens fast at first."""
        n = max(1, round((self.backbore_length + self.leadpipe_length) / step))
        x = (np.arange(n) + 0.5) * step
        back = self.throat_radius + (self.entry_radius - self.throat_radius) * np.minimum(1, x / self.backbore_length) ** 0.7
        lead = np.clip((x - self.backbore_length) / self.leadpipe_length, 0, 1)
        return back + (self.tube_radius - self.entry_radius) * lead


@dataclass(frozen=True)
class Hand:
    """The right hand of a horn player, in the bell: the narrowest radius that it leaves, open or stopped."""
    distance: float                     # m, of its middle from the open end
    length: float
    open_radius: float
    stopped_radius: float               # of the leak

    def narrows(self, radius, distance, stopped):
        """Radius of a bell with the hand in it, from that of the bell alone."""
        s = np.minimum(1.5 * np.cos(np.pi * np.clip((distance - self.distance) / self.length, -0.5, 0.5)), 1)
        s = s * s * (3 - 2 * s)
        return np.minimum(radius, radius ** (1 - s) * (self.stopped_radius if stopped else self.open_radius) ** s)


def wave_number(f, radius):
    """Propagation constant of a tube, 1/m: losses, and the slower waves that come with them."""
    return LOSS * np.sqrt(f) / radius * (1 + 1j) + 2j * np.pi * f / C


def radiation_impedance(f, radius):
    x = 4 * np.pi * f / C * radius
    return RHO * C / (np.pi * radius ** 2) * (1 - 2 * j1(x) / x + 2j * struve(1, x) / x)


def through(p, u, f, radius, length, width=None):
    """Pressure and flow at the near end of a cylinder, from those at the far end. width: of a narrow ring with the area of this cylinder, for its losses."""
    g, z = wave_number(f, width or radius) * length, RHO * C / (np.pi * radius ** 2)
    ch, sh = np.cosh(g), np.sinh(g)
    return p * ch + z * u * sh, p * sh / z + u * ch


def bell_state(bore, f, sections=400, hand=None, stopped=False, mute=None, opening=0.0):
    """Pressure and flow where the bell starts, for a flow of 1 m3/s into the room. mute: one of model/mutes.py, in the place of the hand."""
    u, inside = np.ones_like(f, complex), 0.0
    p = radiation_impedance(f, bore.bell_radius) * u
    if mute:
        hand, (p, u, inside) = None, mute.before(bore, f, opening)
    # Sections get longer away from the open end, where the bore changes slowly.
    edges = inside + (bore.bell_length - inside) * np.linspace(0, 1, sections + 1) ** 1.5
    for a, b in zip(edges[:-1], edges[1:]):
        middle = (a + b) / 2
        radius = bore.bell(middle)
        p, u = through(p, u, f, hand.narrows(radius, middle, stopped) if hand else radius, b - a)
    return p, u


def bell_waves(bore, f, hand=None, stopped=False, mute=None, opening=0.0):
    """(reflectance, transmittance) of the bell, seen from the tube.

    Transmittance: pressure in the open air at 1 m on the axis, without the travel time, per unit of arriving wave."""
    p, u = bell_state(bore, f, hand=hand, stopped=stopped, mute=mute, opening=opening)
    z = bore.tube_impedance
    arriving = (p + z * u) / 2
    x = 2 * np.pi * f / C * (mute.source_radius(bore) if mute else bore.bell_radius)
    # Sound goes all around at low frequency, and to the front only once the bell is wide for the wavelength.
    return (p - z * u) / 2 / arriving, 1j * f * RHO / (2 * arriving) * (1 + 2 * x * x) / (1 + x * x)


def input_impedance(bore, f, extra=0.0, step=0.004, reflectance=None):
    """Seen by the lips, Pa s/m3. extra: length added by the valves."""
    r = bell_waves(bore, f)[0] if reflectance is None else reflectance
    r = r * np.exp(-2 * wave_number(f, bore.tube_radius) * (bore.tube_length + extra))
    p, u = 1 + r, (1 - r) / bore.tube_impedance
    for radius in bore.mouthpipe(step)[::-1]:
        p, u = through(p, u, f, radius, step)
    z = p / u + 2j * np.pi * f * bore.inertance
    return z / (1 + 2j * np.pi * f * bore.compliance * z)


def resonances(f, z):
    """(frequencies, heights) of the peaks of |z|, on a regular grid of frequencies."""
    y = np.log(np.abs(z))
    k = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    a, b, c = y[k - 1], y[k], y[k + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    return f[k] + d * (f[1] - f[0]), np.exp(b - 0.25 * (a - c) * d)
