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
- Bell, and losses of the whole way: finite impulse responses, one per combination of valves and per mute. A plunger that moves goes from one
  of its places to the next.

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
# BUZZ: of the lips under a slur, the share by which their opening at rest swings, BUZZ_FREQUENCY times per second. It takes over from the swing that the lips
# have when BUZZ was last 0, BUZZ_LEAD turns ahead: a buzz against that swing would stop the note instead of helping it.
# PLACE_A and PLACE_B: of a plunger, from 0 (closed, the bells that the route names) to the last of the places that are computed.
MOUTH, LIP_FREQUENCY, LIP_OPENING, LIP_MASS, LIP_Q, DELAY_A, DELAY_B, FADE, BREATH, PLACE_A, PLACE_B, BUZZ, BUZZ_FREQUENCY, BUZZ_LEAD = range(14)
CONTROLS = 14
# Physical constants of an instrument. ROUTES: from a bell to the same with the next place of the plunger. ROUNDNESS: height of the opening under which it is
# also narrower, times the frequency of the lips, m Hz. STOPPED_STEEPENING: STEEPENING while the hand of a horn player stops the bell, the state STOPPED of it.
COMPLIANCE, INERTANCE, FIRST_IMPEDANCE, LIP_WIDTH, STEEPENING, SEGMENT_DELAY, DENSITY, THROAT_AREA, ROUTES, ROUNDNESS, STOPPED_STEEPENING = range(11)
STOPPED = 1
Y, V, FLOW, NOISE, CUP, MIDDLE, SINCE, PERIOD, TURN = range(9)         # state of the lips. SINCE: samples since they went up through their MIDDLE
MIDDLE_TIME = 0.01          # s


def new_state(cells, taps):
    """(position, noise generator), lips, two waves of the mouthpipe, outward lines, homeward line, history of the bell."""
    return (np.array([0, 88172645463325252], np.int64), np.zeros(9), np.zeros((2, cells)), np.zeros((SEGMENTS, LINE)), np.zeros(LINE),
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
def _filtered(filters, k, past, reach):
    """What comes out of one filter; the rest of its row is empty."""
    return np.dot(filters[k, :reach], past[:reach])


@njit(cache=True, fastmath=True, nogil=True)
def process(out, mouthpiece, start, count, controls, route, constants, scatter, bells, horn, states, reach, fs, pos, lips, waves, lines, home, history):
    """Fill out[:count], the pressure at 1 m, and mouthpiece[:count], the pressure in the cup, in Pa.

    controls [control, 1 + samples / HOP] and route [2, samples / HOP], the bells before and after a valve moves, are read from sample `start` on.
    scatter [cell]: reflection between a cell and the next, the last one to the tube. bells [valves, tap], horn [state, tap],
    states [valves]: what is heard may change with the bell too, when a hand stops it or with a mute. reach [state, 2]: taps in use, of the bells
    and of the horn."""
    dt, apart_by = 1 / fs, int(constants[ROUTES])
    c_cup, inertance, z1 = constants[COMPLIANCE], constants[INERTANCE], constants[FIRST_IMPEDANCE]
    width, segment, rho = constants[LIP_WIDTH], constants[SEGMENT_DELAY], constants[DENSITY]
    roundness = constants[ROUNDNESS]
    noise_gain = 0.5 * rho / constants[THROAT_AREA] ** 2
    taps, cells = bells.shape[1], waves.shape[1]
    there, back = waves[0], waves[1]
    p, seed, bernoulli = lips[CUP], pos[1], np.sqrt(2 / rho)
    middle, since, period, turn, follow = lips[MIDDLE], lips[SINCE], lips[PERIOD], lips[TURN], dt / MIDDLE_TIME
    y, v, flow, hiss = lips[Y], lips[V], lips[FLOW], lips[NOISE]
    q = 1 / (1 + dt / inertance * z1)
    now, step, apart = np.zeros(CONTROLS), np.zeros(CONTROLS), np.zeros(cells)
    for i in range(count):
        t = start + i
        k = t // HOP
        if i == 0 or t % HOP == 0:
            before = constants[STOPPED_STEEPENING if states[route[0, k]] == STOPPED else STEEPENING]
            after = constants[STOPPED_STEEPENING if states[route[1, k]] == STOPPED else STEEPENING]
            for j in range(CONTROLS):
                step[j] = (controls[j, k + 1] - controls[j, k]) / HOP
                now[j] = controls[j, k] + (t % HOP) * step[j]
        n = pos[0]
        w = n & (LINE - 1)
        # Lips.
        omega, opening, up = 2 * np.pi * now[LIP_FREQUENCY], now[LIP_OPENING], y > middle
        if now[BUZZ] > 0:
            turn += now[BUZZ_FREQUENCY] * dt
            opening *= 1 + now[BUZZ] * np.sin(2 * np.pi * turn)
        else:
            turn = since / max(period, 1.0) + now[BUZZ_LEAD]
        force = (now[MOUTH] - p) / now[LIP_MASS] - omega / now[LIP_Q] * v - omega * omega * (y - opening)
        if y < 0:                                       # the lips press on each other
            force -= 3 * omega * omega * y + omega * v
        v += dt * force
        y += dt * v
        middle += follow * (y - middle)
        since += 1
        if y > middle and not up:
            period, since = since, 0.0
        # Round lips part from the middle: a small opening is also narrow. High notes use less of the lips.
        area = y * y / (y + roundness / now[LIP_FREQUENCY]) * width if y > 0 else 0.0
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
        steep = before + fade * (after - before)
        for j in range(SEGMENTS):
            line = lines[j]
            line[w] = z
            z = _read(line, w, segment - steep * line[(w - int(segment)) & (LINE - 1)])
        # Bell.
        h = taps - 1 - n % taps
        history[h] = history[h + taps] = z
        past = history[h:h + taps]
        home[w] = out[i] = 0.0
        alike = route[0, k] == route[1, k] and now[PLACE_A] == now[PLACE_B]
        for slot in range(2):
            share = fade if slot else 1 - fade
            if alike:
                share = 1.0 - slot
            if share <= 0:
                continue
            place = int(now[PLACE_A + slot] + 1e-9)
            between = max(now[PLACE_A + slot] - place, 0.0)
            one = min(route[slot, k] + place * apart_by, len(states) - 1)
            state = states[one]
            returned, sent = _filtered(bells, one, past, reach[state, 0]), _filtered(horn, state, past, reach[state, 1])
            if between > 1e-9 and one + apart_by < len(states):         # only with a plunger
                one += apart_by
                state = states[one]
                returned += between * (_filtered(bells, one, past, reach[state, 0]) - returned)
                sent += between * (_filtered(horn, state, past, reach[state, 1]) - sent)
            home[w] += share * returned
            out[i] += share * sent
        pos[0] = n + 1
        for j in range(CONTROLS):
            now[j] += step[j]
    lips[Y], lips[V], lips[FLOW], lips[NOISE], lips[CUP], pos[1] = y, v, flow, hiss, p, seed
    lips[MIDDLE], lips[SINCE], lips[PERIOD], lips[TURN] = middle, since, period, turn
