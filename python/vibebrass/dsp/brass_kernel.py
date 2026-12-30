"""Audio loop of one brass player: lips, mouthpiece and air column, sample by sample.

    mouth --> lips --> cup and throat --> cells of the mouthpipe --> tube --> bell --> open air
                            ^                     |  ^                |        |
                            +---------------------+  +---- valves <---+--------+

- Lips: one mass on a spring, opened by the pressure of the mouth (outward striking), flow after Bernoulli.
- Cup: compliance; throat: inertance. Both are solved together with the flow, without a delay.
- Mouthpipe: one cylinder per sample of travel, waves scattered where the radius changes (Kelly and Lochbaum).
- Tube, outward: crests travel faster than troughs, which is what makes a loud brass sound "brassy".
- Tube, homeward: delay of the rest of the way, with the valves. A valve that moves fades from one length to another.
  A and B take turns: the length that is not heard is the one that changes.
- Bell, and losses of the whole way: finite impulse responses, one per combination of valves.

All state is explicit and samples are computed in the same order whatever the block. Controls are given every HOP samples and
drawn as straight lines in between.
"""
from __future__ import annotations

import numpy as np
from numba import njit

HOP = 16                    # samples between two values of the controls
SEGMENTS = 4                # of the outward tube: the speed is corrected once in each
LINE = 4096                 # samples, power of two
# Rows of the controls. DELAY_A and DELAY_B: homeward delay in samples; FADE goes from A (0) to B (1).
MOUTH, LIP_FREQUENCY, LIP_OPENING, LIP_MASS, LIP_Q, DELAY_A, DELAY_B, FADE, BREATH = range(9)
CONTROLS = 9
# Physical constants of an instrument.
COMPLIANCE, INERTANCE, FIRST_IMPEDANCE, LIP_WIDTH, STEEPENING, SEGMENT_DELAY, DENSITY, THROAT_AREA = range(8)
CONSTANTS = 8
Y, V, FLOW, NOISE = range(4)


def new_state(cells, taps):
    """(position, noise generator), lips, two waves of the mouthpipe, outward lines, homeward line, history of the bell."""
    return (np.array([0, 88172645463325252], np.int64), np.zeros(5), np.zeros((2, cells)), np.zeros((SEGMENTS, LINE)), np.zeros(LINE),
            np.zeros(2 * taps))


@njit(cache=True, fastmath=True, nogil=True)
def _read(line, pos, delay):
    """Cubic (Catmull-Rom) reading of a line, `delay` samples before `pos`."""
    m = int(delay)
    e = delay - m
    a, b, c, d = (line[(pos - m + 1) & (LINE - 1)], line[(pos - m) & (LINE - 1)], line[(pos - m - 1) & (LINE - 1)],
                  line[(pos - m - 2) & (LINE - 1)])
    return b + 0.5 * e * (c - a + e * (2 * a - 5 * b + 4 * c - d + e * (3 * (b - c) + d - a)))


@njit(cache=True, fastmath=True, nogil=True)
def process(out, mouthpiece, start, count, controls, route, constants, scatter, bells, horn, states, fs, pos, lips, waves, lines, home, history):
    """Fill out[:count], the pressure at 1 m, and mouthpiece[:count], the pressure in the cup, in Pa.

    controls [control, 1 + samples / HOP] and route [2, samples / HOP], the bells before and after a valve moves, are read from sample `start` on.
    scatter [cell]: reflection between a cell and the next, the last one to the tube. bells [valves, tap], horn [state, tap],
    states [valves]: what is heard may change with the bell too, when a hand stops it."""
    dt = 1 / fs
    c_cup, inertance, z1 = constants[COMPLIANCE], constants[INERTANCE], constants[FIRST_IMPEDANCE]
    width, steep, segment, rho = constants[LIP_WIDTH], constants[STEEPENING], constants[SEGMENT_DELAY], constants[DENSITY]
    noise_gain = 0.5 * rho / constants[THROAT_AREA] ** 2
    taps, cells = bells.shape[1], waves.shape[1]
    there, back = waves[0], waves[1]
    p, seed, bernoulli = lips[4], pos[1], np.sqrt(2 / rho)
    y, v, flow, hiss = lips[Y], lips[V], lips[FLOW], lips[NOISE]
    q = 1 / (1 + dt / inertance * z1)
    now, step, apart = np.zeros(CONTROLS), np.zeros(CONTROLS), np.zeros(cells)
    for i in range(count):
        t = start + i
        k = t // HOP
        if i == 0 or t % HOP == 0:
            for j in range(CONTROLS):
                step[j] = (controls[j, k + 1] - controls[j, k]) / HOP
                now[j] = controls[j, k] + (t % HOP) * step[j]
        n = pos[0]
        w = n & (LINE - 1)
        # Lips.
        omega = 2 * np.pi * now[LIP_FREQUENCY]
        force = (now[MOUTH] - p) / now[LIP_MASS] - omega / now[LIP_Q] * v - omega * omega * (y - now[LIP_OPENING])
        if y < 0:                                       # the lips press on each other
            force -= 3 * omega * omega * y + omega * v
        v += dt * force
        y += dt * v
        area = max(y, 0.0) * width
        # Turbulence, stronger with the flow.
        seed ^= seed << 13
        seed ^= (seed >> 7) & 0x1FFFFFFFFFFFFFF
        seed ^= seed << 17
        hiss += 0.35 * (seed * 1.0842021724855044e-19 - hiss)
        turbulence = now[BREATH] * noise_gain * flow * abs(flow) * hiss
        # Cup, throat and first cell: flow = f0 + g p, and the flow of the lips is proportional to sqrt(mouth - p).
        f0 = (flow - dt / inertance * (2 * back[0] + turbulence)) * q
        g = dt / inertance * q
        den = c_cup / dt + g
        free = (c_cup / dt * p - f0) / den
        drop = now[MOUTH] - free
        half = 0.5 * area * bernoulli / den
        root = np.sqrt(half * half + abs(drop)) - half
        p = now[MOUTH] - (root * root if drop >= 0 else -root * root)
        flow = f0 + g * p
        mouthpiece[i] = p
        # Tube, homeward, then mouthpipe.
        fade = now[FADE]
        x = _read(home, w, now[DELAY_A]) if fade < 1 else 0.0
        if fade > 0:
            x += fade * (_read(home, w, now[DELAY_B]) - x) if fade < 1 else _read(home, w, now[DELAY_B])
        entering = back[0] + z1 * flow
        for j in range(cells - 1):
            apart[j] = scatter[j] * (there[j] - back[j + 1])
        apart[cells - 1] = scatter[cells - 1] * (there[cells - 1] - x)
        z = there[cells - 1] + apart[cells - 1]
        for j in range(cells - 1):
            back[j] = back[j + 1] + apart[j]
        back[cells - 1] = x + apart[cells - 1]
        for j in range(cells - 1, 0, -1):
            there[j] = there[j - 1] + apart[j - 1]
        there[0] = entering
        # Tube, outward.
        for j in range(SEGMENTS):
            line = lines[j]
            line[w] = z
            z = _read(line, w, segment - steep * line[(w - int(segment)) & (LINE - 1)])
        # Bell.
        h = taps - 1 - n % taps
        history[h] = history[h + taps] = z
        past = history[h:h + taps]
        a, b = route[0, k], route[1, k]
        if a == b or fade <= 0 or fade >= 1:
            home[w] = np.dot(bells[b if fade >= 1 else a], past)
        else:
            home[w] = (1 - fade) * np.dot(bells[a], past) + fade * np.dot(bells[b], past)
        heard = past[:horn.shape[1]]
        sa, sb = states[a], states[b]
        if sa == sb or fade <= 0 or fade >= 1:
            out[i] = np.dot(horn[sb if fade >= 1 else sa], heard)
        else:
            out[i] = (1 - fade) * np.dot(horn[sa], heard) + fade * np.dot(horn[sb], heard)
        pos[0] = n + 1
        for j in range(CONTROLS):
            now[j] += step[j]
    lips[Y], lips[V], lips[FLOW], lips[NOISE], lips[4], pos[1] = y, v, flow, hiss, p, seed
