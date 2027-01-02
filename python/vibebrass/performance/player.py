"""From notes to the controls of the audio loop: breath, tongue, valves, slide, slurs, vibrato, and what keeps a player human."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import lfilter

from ..calibration.notes import homeward_delay
from ..dsp import brass_kernel as kernel
from ..dsp.air_column import FS
from ..dsp.voice import Voice
from ..model.bore import C
from ..model.instrument import LAYERS, SLIDE_STEPS, OutOfRange

RATE = FS / kernel.HOP                  # Hz, of the controls
TOP = len(LAYERS) - 1
SHELF_DB, SHELF_HZ = 7.0, 2000.0        # of the brightness at its ends
PUSH_TIME = 0.05                        # s
# A tongued note of a real player starts soon but not at its full level: it blooms. After 438 single notes (TinySOL) and some 1600 notes of chorales (ChoraleBricks):
# 6 dB below its level in 20 to 50 ms, 1 dB below only after 50 to 150 ms, and its treble comes last. So part of the breath is missing at first
# (`Articulation.bloom`), and comes within BLOOM_TIME. Less of it is missing for a note that is slow to rise by itself; for a tuba only
# the high notes have some: the others are already slower than real ones. Staccatos are left as they were: short, they need their level at once.
BLOOM_TIME = 0.05                       # s
BLOOMING = 0.2                          # s: a shorter note has less of it, or it would never be as loud as the others
STOPPED_BLOOM = 0.5                     # factor for a horn stopped by hand, whose level falls more with the breath
BLOOM = {"slide": (1.0, 0.18), "tuba": (0.5, 0.15)}      # factor; s that a note takes to rise by itself (`rise`), from which nothing is missing
GUSTS = 0.006                           # of the breath, log10 of a factor: the small wavering of a held note
# A note builds up from nothing, over many round trips in the tube. To help it, the lips part from closed and buzz (BUZZ_TIME). More pressure at first would
# help too, but it makes a loud, bright burst, heard as a click: there is little of it.
# A slur has no tongue: the player eases the breath (`slur_ease`, `Leap.ease`) from a little before the change (YIELD) to EASE_TIME after it and gives it back
# over EASE_BACK, so that the note before fades and the new one grows into its place. Its lips buzz for a shorter time than after the tongue, and no more than the note needs to come: a slight dip between two slurred
# notes is wanted. A buzz that fills it makes the new note sound tongued.
EASE_TIME, EASE_BACK = 0.005, 0.040     # s
# After some 660 slurs of two trumpet players (T-IPT dataset) and 230 joined notes of brass players (ChoraleBricks dataset). Real players let go of a note before they
# leave it. Here the breath held until the change, then gave way: each note stopped short, and the slurs sounded rough.
YIELD = {"valved": (0.040, 1.4), "slide": (0.030, 0.85), "horn": (0.035, 1.3), "tuba": (0.050, 1.0)}      # s before the change; factor on the ease
MOST_EASE = 0.85                        # share of the breath
SLUR_BUZZ_RISE, SLUR_BUZZ_TIME = 0.010, 0.04    # s
PERIODS = 6                             # of a low note on a slide instrument: the least time of that buzz
# The lips also buzz by themselves at the pitch of the note, as a player does without the instrument: their opening at rest moves by this share,
# for a few periods, until the tube answers.
BUZZ_TIME = 0.05                        # s
FAST = 2.0                              # m/s, of a slide that makes its whole noise
TOUCH = 0.001                           # s: notes closer than this touch
HAND_TIME = 0.06                        # s, for the hand to move a plunger from one note to the next
HELPED = 0.1                            # s: a note that takes this long to rise by itself gets the whole help

# Falls, doits, scoops and rips: the lips follow a curve of pitch, and so does the length of the tube, between the open tube and all the valves, or the whole slide.
# At the end of what it has, the player goes to the next harmonic with the tube that gives the same pitch, and goes on. Valves pressed halfway leave the pitch to the
# lips: here the tube glides. Horn players rip over the harmonics instead, without a valve, when there is more than a small interval.
HALF_VALVE = 2.0                        # semitones above the open tube that the lips reach with a valve halfway
RIP = 3.0                               # semitones: a horn glides up to there
CHANGE_TIME = 0.012                     # s, from one harmonic to the next
BEND_BUZZ = 0.4                         # of the lips while the harmonics change, when a note is left,
APPROACH_BUZZ = {"horn": 1.8}            # and when it is approached: 1 on the other instruments
FLUTTER_PUSH = 0.35                     # extra breath of a flutter tongue, as a share, for what it stops
FLUTTER_TIME = 0.08                     # s, for it to reach its depth: at once, the first beat would stand out as a click
SPARE = 5.0                             # semitones: up to there the tube glides on one harmonic, whatever the valves and the slide allow
NEAREST = 40.0                          # samples, of the shortest homeward line
SHORTEST, LONGEST = 24.0, kernel.LINE - 24.0        # samples, of the homeward line
APPROACH_SHARE, LEAVE_SHARE = 0.5, 0.7  # of a note, at most
APPROACH_HOLD = 0.03                    # s on the first pitch, for it to be heard
FADING = 0.25                           # dynamics lost per semitone of a fall or of a doit,
MOST_FADING = 2.5                       # and at most
SOFTER, MOST_SOFTER = 0.12, 1.5         # the same for the start of a scoop or of a rip, which grows into its note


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
    lead: float = 0.0                   # turns by which the buzz is ahead of the swing that the lips had


# Set by a search over the slurs of each kind, for the fewest pulses that stand out of the wave and the fewest holes, with a dip that can be heard. "step": up to
# STEP semitones. "low": from or to the 2nd harmonic, and "low far" by more than FAR semitones. "valve": on the same harmonic.
# Of an instrument with a slide. A valve alone needs no buzz, and a slow change: faster, one pulse stands out.
STEP, FAR = 3, 9                        # semitones
SLIDE_LEAPS = {"step up": Leap(1.26, 0.3, 0.023, 0.011, 0.015, 0.046, 0.07, -0.06), "step down": Leap(4.41, 0.5, 0.020, 0.040, 0.011, 0.047, 0.37, 0.29),
               "up": Leap(1.81, 0.39, 0.032, 0.009, 0.012, 0.063, 0.2, -0.01), "down": Leap(3.37, 0.53, 0.017, 0.009, 0.011, 0.033, 0.23, 0.41),
               "low up": Leap(1.67, 0.5, 0.034, 0.010, 0.029, 0.063, 0.11, -0.1), "low down": Leap(1.55, 0.85, 0.009, 0.006, 0.020, 0.029, 0.14, 0.25),
               "low far up": Leap(0.8, 0.28, 0.080, 0.010, 0.007, 0.023, 0.15, 0.24),
               "low far down": Leap(1.23, 0.3, 0.011, 0.013, 0.021, 0.040, 0.29, -0.5), "valve": Leap(0.0, 0.6, 0.060, 0.030)}
# Of a horn: in the low notes a tube that gets shorter fades; above, it glides, slowly and with little breath, or it would swell. It also glides in a
# step down to the 4th harmonic or above: two lengths heard at once sometimes stop it.
HORN_LEAPS = {"step up": Leap(1.5, 0.17, 0.039, 0.020, 0.008, 0.080, 0.2, -0.09), "step down": Leap(2.92, 0.58, 0.025, 0.013, 0.007, 0.080, 0.11, 0.32),
              "up": Leap(2.9, 0.59, 0.026, 0.011, 0.015, 0.054, 0.19, -0.46), "down": Leap(4.72, 0.52, 0.013, 0.015, 0.004, 0.047, 0.25, 0.08),
              "low up": Leap(1.85, 0.24, 0.033, 0.010, 0.008, 0.068, 0.23, 0.13), "low down": Leap(2.35, 0.45, 0.020, 0.007, 0.005, 0.057, 0.27, -0.49),
              "low far up": Leap(0.98, 0.24, 0.021, 0.011, 0.010, 0.061, 0.28, -0.09),
              "low far down": Leap(3.01, 0.28, 0.008, 0.018, 0.011, 0.065, 0.2, -0.36), "valve": Leap(1.15, 0.38, 0.042, 0.017, 0.005, 0.080, 0.13, -0.33),
              "glide": Leap(0.0, 0.31, 0.053, 0.019, 0.010, 0.071), "glide down": Leap(1.5, 0.52, 0.024, 0.012, 0.005, 0.026, 0.27, 0.34),
              "stopped up": Leap(1.7, 0.8, 0.030, 0.010), "stopped down": Leap(3.0, 0.8, 0.030, 0.010), "opened": Leap(1.0, 0.9, 0.050, 0.010)}
# With a mute, which softens the notes more than the pulses of a tube that changes: everything moves more slowly, with less breath.
MUTED_HORN_LEAPS = HORN_LEAPS | {name: replace(HORN_LEAPS[name], tube=0.045, lips=0.020, ease=0.6, rise=0.020) for name in
                                 ("step up", "step down", "up", "down", "low up", "low down", "low far up", "low far down")} | \
    {"glide": Leap(0.0, 0.65, 0.075, 0.030, back=0.060), "glide down": Leap(2.2, 0.6, 0.030, 0.012, 0.020, 0.026, 0.27, 0.34)}
# Of a tuba, whose notes last few periods in a slur: the buzz grows and the breath comes back more slowly. Clicks were avoided first: a small hole is part of
# the slur. On the same harmonic a tube that gets shorter fades, with a little buzz, without which high notes can stay on their old length; one that gets longer glides.
TUBA_LEAPS = {"step up": Leap(5.0, 0.6, 0.069, 0.030, 0.015, 0.080, 0.12, -0.06), "step down": Leap(2.92, 0.61, 0.019, 0.025, 0.005, 0.044, 0.1, 0.17),
              "up": Leap(3.0, 0.5, 0.036, 0.050, 0.009, 0.044, 0.07, 0.27), "down": Leap(3.0, 0.46, 0.010, 0.017, 0.004, 0.067, 0.14, -0.38),
              "low up": Leap(2.91, 0.51, 0.062, 0.041, 0.027, 0.080, 0.09, -0.28), "low down": Leap(3.0, 0.52, 0.019, 0.010, 0.007, 0.080, 0.27, 0.3),
              "low far up": Leap(0.67, 0.17, 0.030, 0.010, 0.009, 0.040, 0.16), "low far down": Leap(2.36, 0.1, 0.010, 0.006, 0.009, 0.054, 0.11, 0.3),
              "valve": Leap(1.2, 0.6, 0.060, 0.020, 0.005, 0.040, 0.25, -0.25), "glide": Leap(0.0, 0.34, 0.073, 0.041, 0.004, 0.054)}
# Of an instrument with three valves. On the same harmonic the lips hold on, and Style says how.
VALVED_LEAPS = {"step up": Leap(2.4, 0.25, 0.024, 0.020, 0.008, 0.038, 0.19, -0.15), "step down": Leap(1.59, 0.25, 0.023, 0.025, 0.006, 0.030, 0.15, -0.26),
                "up": Leap(1.95, 0.16, 0.035, 0.013, 0.006, 0.051, 0.17, 0.35), "down": Leap(3.22, 0.25, 0.017, 0.035, 0.013, 0.046, 0.18, -0.34),
                "low up": Leap(2.7, 0.21, 0.020, 0.020, 0.010, 0.045, 0.27, 0.09), "low down": Leap(1.95, 0.16, 0.015, 0.014, 0.005, 0.028, 0.21, -0.22),
                "low far up": Leap(2.44, 0.34, 0.015, 0.007, 0.004, 0.039, 0.07, -0.39),
                "low far down": Leap(4.84, 0.41, 0.020, 0.019, 0.006, 0.022, 0.06, -0.48)}
# A slide under a slur, after the pitch of seven pieces played by real trombones (URMP): it is heard leaving the note before, crosses the middle very fast, when the
# new note starts, and arrives slowly. A light tongue hides the middle: the breath gives way for a moment. On another harmonic the note before is
# bent by the slide that leaves, and the new one starts a little before the slide is there.
SLIDE_OUT, SLIDE_IN = 0.090, 0.055      # s before and after the middle,
FAR_SLIDE, FAR_PACE = 0.4, 1.2          # and longer by this share for each m of tube above FAR_SLIDE
TOUCH_SHARE, TOUCH_IN, TOUCH_OUT, TOUCH_AHEAD = 0.45, 0.016, 0.026, 0.018      # of the breath; s; the sound follows that much later
THUMB_TIME, THUMB_PACE = 0.060, 0.090   # s, and s more per m of tube, of a thumb valve that lowers the note on the same harmonic
LEAN_SHARE, LEAN_MOST, LEAN_TIME = 0.22, 0.15, 0.060       # of the travel; m; s
STEEP = 2.8                             # of the middle
EDGE = 1 / (1 + np.exp(STEEP))
LATE_SHARE, LATE_TIME = 0.08, 0.014     # of the travel that is left when the new harmonic starts; s
SLIDE_WAVER = 2.2                       # the pitch of a slide is held by the arm: it wavers more than with valves
# A glissando is a gesture of the arm, never quite even, and the breath and the lips follow it, a little late.
GLISS_UNEVEN, GLISS_SKEW, GLISS_BREATH, GLISS_EASE = 0.045, 0.25, 0.035, 0.08
GLISS_LIPS = 0.006, 0.018               # s, upwards, where later lips would make the low notes swell, and downwards
# Valves under a slur, after some 1100 slurs of two real trumpet players (T-IPT dataset). The lips move before the valves do: they bend the end of the note
# towards the next one, which starts a little flat. A valve on its way lets less through: the sound gives way, also when the lips keep their harmonic. And no two slurs
# are alike. Without all this the pitch jumped from one even note to the other, always the same way, like the portamento of a synthesizer.
VALVE_LEAN, VALVE_LEAN_PACE = 0.070, 0.016      # s: when the bend begins before the new note; it then grows by e in that time
FLAT_TIME = 0.028                       # s


@dataclass(frozen=True)
class Bends:
    """How far the lips and the valves of an instrument go under a slur."""
    up: float                           # share of the interval by which the note before is bent at the change,
    down: float
    most: float                         # and cents, at most
    flat: float                         # cents by which the new note starts too low,
    flat_wide: float                    # and more per semitone
    valve: float                        # share of the breath that is stopped when the lips keep their harmonic,
    leap: float                         # and when they change
    into: float                         # s, before the middle of that
    out: float                          # and after
    early: float                        # s by which the sound gives way before the middle of the change of tube
    careful: bool = True                # its notes stop easily: less of that in the lowest octave and for wide intervals, down to a fifth, and never more ease than usual


# The horn after about 100 changes of note of real players (ChoraleBricks dataset) and the pitch of four pieces of URMP. For the tuba too few slurs of real players
# were found: it is set like the horn, with less bend, and more time since its notes are low.
BENDS = {"valved": Bends(0.20, 0.30, 100.0, 12.0, 3.0, 0.60, 0.12, 0.009, 0.012, 0.015, False), "horn": Bends(0.25, 0.12, 45.0, 10.0, 2.0, 0.50, 0.12, 0.011, 0.015, 0.015),
         "tuba": Bends(0.20, 0.20, 40.0, 8.0, 1.0, 0.65, 0.04, 0.020, 0.028, 0.020)}
MUTED_TOUCH, MOST_TOUCH, MOST_EASED = 0.8, 0.75, 1.3        # factor with a mute, which makes the low notes weaker; at most, so that they do not stop
STEADY_BEND = 0.6                       # factor on the bend upwards when the lips keep their harmonic
BEND_SPREAD, TOUCH_SPREAD, PACE_SPREAD, CAREFUL_SPREAD, EASE_SPREAD = 0.45, 0.16, 0.25, 0.08, 0.35       # from one slur to the next
LEAPS = {"valved": VALVED_LEAPS, "slide": SLIDE_LEAPS, "horn": HORN_LEAPS, "tuba": TUBA_LEAPS}


@dataclass(frozen=True, kw_only=True)
class Articulation:
    length: float = 0.95                # share of the written duration
    attack: float = 0.015               # s, the tongue leaves the lips
    push: float = 0.0                   # extra pressure when the note starts, as a share
    buzz: float = 1.6                   # see BUZZ_TIME
    release: float = 0.035              # s
    bloom: float = 0.4                  # share of the breath that is still missing when the note starts, see BLOOM_TIME
    layers: float = 0.0                 # louder by so many dynamics
    weight: float = 0.0                 # extra pressure during the whole note, as a share: loud without a burst at the start


ARTICULATIONS = {
    "normal": Articulation(),
    "legato": Articulation(length=1.0, attack=0.020, buzz=0.8, bloom=0.45),
    "tenuto": Articulation(length=1.0, attack=0.018, buzz=1.2),
    "accent": Articulation(length=0.9, attack=0.008, buzz=1.8, bloom=0.2, layers=0.3, weight=0.12),
    "staccato": Articulation(length=0.5, attack=0.005, push=0.1, buzz=2.0, bloom=0.0, release=0.020, weight=0.12),
    "staccatissimo": Articulation(length=0.28, attack=0.005, push=0.1, buzz=2.4, bloom=0.0, release=0.014, weight=0.14),
    "glissando": Articulation(length=1.0, attack=0.018, buzz=1.2),        # starts as a tenuto; its end slides to the next note
}


@dataclass(frozen=True)
class Note:
    start: float                        # s
    duration: float                     # s
    pitch: int                          # MIDI note, as it sounds
    layer: float = 2.0                  # 0 is pp, 1 p, 2 mf, 3 f, 4 ff, 5 fff
    articulation: str = "normal"
    stopped: bool = False               # by the hand in the bell: only on a horn
    mute: str = ""                      # straight, cup, harmon or plunger, among those of the instrument. The time to put it in is up to the caller
    opening: float | tuple = 0.0        # of the plunger: 0 closed (+), 1 open (o). Several are spread over the note: (0, 1) is a "wah"
    approach: float = 0.0               # semitones from the note to where it starts: -2 is a scoop, -12 a rip, 4 a plop
    leave: float = 0.0                  # semitones from the note to where it ends: -7 is a fall, 5 a doit. The note after it is tongued
    flutter: float = 0.0                # flutter tonguing: 1 is the usual depth


@dataclass(frozen=True)
class Style:
    equal: float = 0.0                  # 0: the pitch of the instrument; 1: equal temperament
    tuning: float = 0.0                 # cents, of the whole instrument: a player is never quite in tune with the others
    vibrato_cents: float = 0.0          # the modulation wheel at its end
    vibrato_hz: float = 5.2
    vibrato_phase: float = 0.0          # turns, where it begins: players do not start theirs together
    automatic_vibrato: bool = False     # only on long notes, after a moment
    life: float = 1.0                   # small wavering of the breath and of the lips
    brightness: float = 0.0             # -1 dark, 1 brilliant: a shelf on what is heard, the instrument stays the same
    slur: float = 0.020                 # s, for the lips to change note
    slur_ease: float = 0.2              # the breath gives way by this share between two slurred notes on one harmonic. `Leap` says the rest
    valve: float = 0.020                # s, for a valve to move
    glide: float = 0.030                # s, for the tube to change length under a slur that stays on its harmonic
    glissando: float = 0.7              # share of a note marked glissando during which the slide moves
    approach_time: float = 0.07         # s of a scoop or a rip,
    approach_pace: float = 0.015        # and s more per semitone
    leave_time: float = 0.16            # s of a fall or a doit,
    leave_pace: float = 0.030           # and s more per semitone
    flutter_hz: float = 25.0            # of the tongue
    flutter_depth: float = 0.85         # share of the breath that it stops
    breath_noise: float = 1.0           # factor on that of the instrument
    valve_noise_db: float = 0.0         # added to that of the instrument, valves and slide
    seed: int = 1


MEDIUM = 0.6                            # of the breath: mf, where it stays until its controller moves


def layer_of_controller(value):
    """MIDI value of the breath, 0 to 127 -> layer; -1 is silence. Even steps up to mf, larger ones from there to fff."""
    breath = np.asarray(value, float) / 127
    return np.where(breath <= MEDIUM, 3 * breath / MEDIUM - 1, 2 + (TOP - 2) * (breath - MEDIUM) / (1 - MEDIUM))


@dataclass(frozen=True)
class Segment:
    start: float
    stop: float
    note: Note
    slurred: bool                       # comes from the segment before without the tongue
    begins: bool = True                 # not a note that comes back,
    ends: bool = True                   # nor one that another cuts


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
            out[-1] = replace(out[-1], stop=b, ends=b == held[k][1])
            continue
        # The tongue is used after a silence, and between notes that only touch unless they are marked legato.
        before = began >= 0
        overlap = before and (k < began or held[began][1] > held[k][0] + 1e-6)
        same_mute = before and held[began][2].mute == held[k][2].mute
        left = before and held[began][2].leave and out[-1].ends
        out.append(Segment(a, b, held[k][2], bool(same_mute and not left and (overlap or marked_slurred(held[began][2]))), a == held[k][0], b == held[k][1]))
        began = k
    return out


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def slide_scale(travel):
    """Of the times of a slide under a slur. travel: m of tube."""
    return 1 + FAR_PACE * max(travel - FAR_SLIDE, 0.0)


def slide_path(t, out, in_):
    """Share of its way that the slide has made, t s after the middle. It leaves `out` s before, and is there `in_` s after."""
    def rise(x):
        return (1 / (1 + np.exp(-x)) - EDGE) / (0.5 - EDGE)
    t = np.asarray(t, float)
    return np.where(t < 0, 0.5 * rise(STEEP * np.maximum(t / out, -1)), 1 - 0.5 * rise(-STEEP * np.minimum(t / in_, 1)))


def light_tongue(t, share=TOUCH_SHARE, in_=TOUCH_IN, out=TOUCH_OUT):
    """What it lets through of the breath, t s after the middle of a slide, or what a valve does."""
    t = t + TOUCH_AHEAD
    return 1 - share * np.exp(-(t / np.where(t < 0, in_, out)) ** 2)


def easing(since, ease, back, ahead=0.0):
    """What the player lets through of the breath, `since` s after the change of a slur. ease: the share that gives way, from `ahead` s before; back: s, for it to
    come back."""
    return 1 - ease * _smooth((since + ahead) / (EASE_TIME + ahead)) * np.exp(-np.maximum(since - EASE_TIME, 0) / back)


def _chance(rng):
    """How a slur differs from the usual one: four numbers of variance 1."""
    return np.clip(rng.standard_normal(4), -2, 2)


@dataclass(frozen=True)
class Bent:
    """What the player does around the change of a slur with valves."""
    lean: float                         # cents, of the note before at the change
    flat: float                         # cents by which the new one starts too low
    touch: float                        # share of the breath that the change stops
    pace: float                         # factor on the time of the valve
    ease: float                         # and on what `Leap.ease` takes


def lean_shape(t, begin=VALVE_LEAN):
    """Share of the bend of the note before, t s after the change. It begins `begin` s before."""
    edge = np.exp(-begin / VALVE_LEAN_PACE)
    return (np.exp(np.clip(t, -begin, 0) / VALVE_LEAN_PACE) - edge) / (1 - edge)


def _wander(rng, n, hz):
    """Slow noise of variance 1."""
    knots = max(4, int(n / RATE * hz) + 4)
    t = np.arange(n) / RATE * hz
    x = rng.standard_normal(knots + 1)
    k = t.astype(int)
    return x[k] + _smooth(t - k) * (x[k + 1] - x[k])


def shelf_filter(gain_db, corner=SHELF_HZ, fs=FS):
    """(b, a) of a first-order filter: 0 dB at low frequency, gain_db above the corner."""
    g, k = 10 ** (gain_db / 40), np.tan(np.pi * corner / fs)
    # Zero at corner / g and pole at corner * g, so that the middle of the slope stays at the corner.
    zero, pole = k / g, k * g
    b = np.array([1 + zero, zero - 1]) * g * g
    return b / (1 + pole), np.array([1, (pole - 1) / (1 + pole)])


def shelf(x, gain_db, corner=SHELF_HZ, fs=FS):
    return lfilter(*shelf_filter(gain_db, corner, fs), x)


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

    def refused(self, notes):
        """The notes that the instrument does not have."""
        return self._line(notes)[1]

    def broken_glissandos(self, notes):
        """The notes marked glissando that the instrument cannot slide from: they are slurred to the next one."""
        line = self._line(notes)[0]
        slid = self._ways(line)[1]
        return [s.note for k, s in enumerate(line) if s.note.articulation == "glissando" and not (k + 1 < len(line) and slid[k + 1])]

    def _table(self, table, row, layer):
        return np.interp(layer, range(TOP + 1), table[row])

    def _way_out(self, row, bend):
        """(semitones that the lips aim at, samples that the tube gains [2, time], which of the two is heard, where the harmonic changes) along a curve
        that leaves a way: from the note outward."""
        i = self.instrument
        _, first, route = i.ways[row]
        whole = first * FS / i.frequency(i.ways[row][0], 0.0, row)          # samples, of the harmonics of this tube
        ripped = i.kind == "horn" and np.max(np.abs(bend)) > RIP
        if i.kind == "slide":
            route = i.bare_ways[i.bare(row)[0]][2]
            now = i.slide(row)
            shortest, longest = whole - 2 * now * FS / C, whole + 2 * (i.slide_length - now) * FS / C
            longest = max(longest, 1.51 * shortest)         # the lips fill what the slide lacks to go from the third harmonic to the second
        else:
            route %= len(i.bare_routes)
            side = len(i.valve_lengths) * (route // len(i.valve_lengths))
            added = i.bare_routes[side:side + len(i.valve_lengths)] - i.bare_routes[route]
            shortest, longest = (whole + 2 * added.min() * FS / C) * 2 ** (-HALF_VALVE / 12), whole + 2 * added.max() * FS / C
        if np.max(np.abs(bend)) <= SPARE:
            shortest = max(whole - i.air.delays[route] + NEAREST, whole * 2 ** (-SPARE / 12))
            longest = whole * 2 ** (SPARE / 12)
        if not ripped:          # not below the second harmonic of the whole tube
            bend = np.maximum(bend, -12 * np.log2(longest / whole * first / 2))
        harmonics = np.empty(len(bend), int)
        each, n = whole / first * 2 ** (-bend / 12), first
        for k, one in enumerate(each):
            if ripped:
                n = max(int(round(first * 2 ** (bend[k] / 12))), 2)
            else:
                while n * one > longest and n > 2 and (n - 1) * one >= shortest:
                    n -= 1
                while n * one < shortest and (n + 1) * one <= longest:
                    n += 1
            harmonics[k] = n
        changes = np.flatnonzero(np.diff(harmonics)) + 1
        if ripped:
            return 12 * np.log2(harmonics / first), np.zeros((2, len(bend))), np.zeros(len(bend)), changes
        # Each harmonic has its curve of lengths. They take turns: while one is heard, the other goes from the harmonic before to the next.
        edges = np.r_[0, changes, len(bend)]
        tubes = np.empty((2, len(bend)))
        for m, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            tubes[m % 2, a:b] = harmonics[a] * each[a:b]
            middle = (a + b) // 2 if m and b < len(bend) else b if m else a
            tubes[1 - m % 2, a:middle] = harmonics[a - 1] * each[a:middle]
            tubes[1 - m % 2, middle:b] = harmonics[min(b, len(bend) - 1)] * each[middle:b]
        heard = (np.searchsorted(changes, np.arange(len(bend)), "right") % 2).astype(float)
        return bend, np.clip(tubes, shortest, longest) - whole, heard, changes

    def _bend(self, segment, row, t):
        """Of a note that is approached or left: (semitones by which the lips leave it along time, samples that the tube gains [2, time],
        share of the second of these lengths, dynamics lost, share of the buzz)."""
        note, style, last = segment.note, self.style, segment.stop - segment.start
        bend, other, lost, buzz = np.zeros((4, len(t)))
        tubes = np.zeros((2, len(t)))
        window = np.hanning(int(CHANGE_TIME * RATE) + 2)[1:-1]
        window, half = window / window.sum(), len(window) // 2

        def add(curve, where, help_):
            """where: the samples of the curve, from the note outward."""
            aim, longer, heard, changes = self._way_out(row, curve[where])
            if len(changes):
                aim, heard = (np.convolve(np.pad(x, (half, len(window) - 1 - half), "edge"), window, "valid") for x in (aim, heard))
                buzz[where] = help_
            bend[where] += aim
            tubes[:, where] += longer
            other[where] = np.maximum(other[where], heard)
        # Not further than the notes of the instrument.
        lowest, highest = self.instrument.lowest - note.pitch, self.instrument.highest - note.pitch
        approach, leave = np.clip([note.approach, note.leave], lowest, highest)
        if approach and segment.begins:
            hold = min(APPROACH_HOLD, 0.1 * last)
            lasts = min(style.approach_time + style.approach_pace * abs(approach), APPROACH_SHARE * last)
            left = 1 - _smooth((t - segment.start - hold) / lasts)
            lost += min(SOFTER * abs(approach), MOST_SOFTER) * left
            add(approach * left, np.flatnonzero(t < segment.start + hold + lasts + CHANGE_TIME)[::-1], APPROACH_BUZZ.get(self.instrument.kind, 1.0))
        if leave and segment.ends:
            lasts = min(style.leave_time + style.leave_pace * abs(leave), LEAVE_SHARE * last)
            x = np.clip((t - segment.stop + lasts) / lasts, 0, 1)
            add(leave * x ** 1.5, np.flatnonzero(t > segment.stop - lasts - CHANGE_TIME), BEND_BUZZ)
            lost += min(FADING * abs(leave), MOST_FADING) * x
        return bend, tubes, other, lost, buzz

    def _flutter(self, rng, t, depth):
        """What the tongue lets through: it closes and opens, never quite evenly."""
        style = self.style
        turns = np.cumsum(style.flutter_hz * (1 + 0.08 * _wander(rng, len(t), 6.0))) / RATE
        strength = np.clip(style.flutter_depth * depth * (1 + 0.15 * _wander(rng, len(t), 12.0)), 0, 0.95) * _smooth((t - t[:1]) / FLUTTER_TIME)
        return (1 + FLUTTER_PUSH * strength) * (1 - strength * (0.5 - 0.5 * np.cos(2 * np.pi * turns)) ** 1.5)

    def _targets(self, row, layer, cents, place=0.0, bend=0.0, tube=0.0, beyond=0.0):
        """Rows of the kernel for a way of playing a note, along time. place: of the plunger, from that of the way to the last one.
        bend: semitones, of the lips; tube: samples that go with them.
        beyond: cents by which the lips are off the tube."""
        i, c = self.instrument, self.calibration
        if np.any(place):
            size, last = len(i.routes) // len(i.fittings), int(np.max(np.ceil(place)))
            rows = [i.muted_row(i.bare(row)[0], "plunger", opening) for opening in i.mutes["plunger"].openings[:last + 1]]
            assert i.ways[rows[-1]][2] - i.ways[row][2] == last * size
            every = [self._targets(r, layer, cents, 0.0, bend, tube, beyond) for r in rows]
            share = [np.clip(1 - np.abs(place - k), 0, 1) for k in range(last + 1)]
            return tuple(sum(w * np.asarray(one[k]) for w, one in zip(share, every)) for k in range(len(every[0])))
        pitch = i.ways[row][0]
        loud = np.clip(layer, 0, TOP)
        pressure = np.exp(self._table(np.log(c.pressure[row:row + 1]), 0, loud)) * np.clip(1 + layer, 0, 1)    # below pp, down to nothing
        shift = 2 ** (cents / 1200)
        f = i.frequency(pitch, self.style.equal, row) * shift
        own, opening, mass = i.lips.settings(f * 2 ** (beyond / 1200), np.maximum(pressure, 200.0), loud, c.lift[row], c.sink[row])
        trim = self._table(c.trim, row, loud)
        natural = i.frequency(pitch, 0.0, row)
        # The way of the sound is that of the calibrated note, shorter by the change of pitch.
        delay = homeward_delay(i, row, natural, trim + 1200 * np.log2(f / natural))
        if np.any(bend):
            own, opening, mass = i.lips.settings(f * 2 ** (bend / 12), np.maximum(pressure, 200.0), loud, c.lift[row], c.sink[row])
            delay = np.clip(delay + tube, SHORTEST, LONGEST)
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

    def _change(self, row, note, before):
        """How the lips and the tube go to a note under a slur: (on the same harmonic, `Leap`, whether the length glides, whether the breath eases as
        for a leap, m by which the slide moves, s for the tube when its length glides or when the slide moves). before: (row, note), or None."""
        i, style = self.instrument, self.style
        leap = Leap(0.0, style.slur_ease, style.valve, style.slur)
        if before is None:
            return False, leap, False, False, 0.0, style.glide
        _, harmonic, drop = i.ways[row]
        _, held, was = i.ways[before[0]]
        rises, gliding = note.pitch > before[1].pitch, False
        # A tube that gets longer by a valve glides too, since the two lengths heard at once cancel. One that gets shorter would swell: it fades.
        same = harmonic == held and i.stopped(drop) == i.stopped(was) and (
            i.kind == "valved" or i.pressed(drop) == i.pressed(was) or not rises or i.kind == "horn" and harmonic > 2)
        leaps = MUTED_HORN_LEAPS if i.kind == "horn" and note.mute else LEAPS.get(i.kind, {})
        if leaps:
            size, low = abs(note.pitch - before[1].pitch), min(harmonic, held) == 2
            near = "low far " if low and size > FAR else "low " if low else "step " if size <= STEP else ""
            leap = leaps.get("valve" if harmonic == held else near + ("up" if harmonic > held else "down"), leap)
            if i.kind == "horn" and leap is leaps["step down"] and harmonic > 3:
                leap, gliding = leaps["glide down"], True
        eased = same and rises and i.kind == "horn"
        if eased:
            leap = leaps["glide"]
        if i.kind == "tuba" and same:                       # valves that lengthen the tube: a slow glide, without the buzz
            eased, leap = True, TUBA_LEAPS["glide"]
        if i.kind == "horn" and i.stopped(was) and not same:
            gliding = False
            leap = HORN_LEAPS["opened" if not i.stopped(drop) else "stopped up" if rises else "stopped down"]
        travel = abs(i.slide(row) - i.slide(before[0])) if i.kind == "slide" else 0.0
        return same, leap, gliding, eased, travel, leap.tube if eased else style.glide if i.kind != "slide" else \
            (SLIDE_OUT + SLIDE_IN) * slide_scale(travel) if travel and self._shifted(row, before[0]) else THUMB_TIME + THUMB_PACE * travel

    def _shifted(self, row, before):
        """Whether the slide alone moves, on the same harmonic."""
        i = self.instrument
        return i.kind == "slide" and i.ways[row][1] == i.ways[before][1] and i.pressed(i.ways[row][2]) == i.pressed(i.ways[before][2])

    def _leaning(self, row, before):
        """(samples that the tube of the note before gains, samples that the new one still lacks at first) when a slide goes to another harmonic."""
        i = self.instrument
        way = (i.slide(row) - i.slide(before)) * 2 * FS / C
        most = LEAN_MOST * 2 * FS / C
        return tuple(float(np.clip(share * way, -most, most)) for share in (LEAN_SHARE, LATE_SHARE))

    def _bent(self, note, before, same, chance):
        """`Bent` for a slur from one note to another. chance: from `_chance`, times the life of the player."""
        way, b = note.pitch - before.pitch, BENDS[self.instrument.kind]
        lean = np.clip(100 * way * (b.down if way < 0 else b.up * STEADY_BEND if same else b.up) * np.exp(BEND_SPREAD * chance[0]), -b.most, b.most)
        firm = float(np.clip(min((min(note.pitch, before.pitch) - self.instrument.lowest) / 12, (10 - abs(way)) / 7), 0.2, 1.0)) if b.careful else 1.0
        return Bent(float(lean), float((b.flat + b.flat_wide * min(abs(way), 7)) * max(1 + BEND_SPREAD * chance[1], 0.0)),
                    float(np.clip((b.valve if same else b.leap) + TOUCH_SPREAD * chance[2], 0.0, MOST_TOUCH) * (MUTED_TOUCH if note.mute else 1.0) * firm),
                    float(np.exp((CAREFUL_SPREAD if b.careful else PACE_SPREAD) * chance[3])),
                    float(min(np.exp(EASE_SPREAD * chance[2]), 1.0 if b.careful else MOST_EASED)))

    def _bloom(self, row, stopped=False):
        """Factor on the bloom of a note."""
        share, slowest = BLOOM.get(self.instrument.kind, (1.0, 0.25))
        return share * (STOPPED_BLOOM if stopped else 1.0) * float(np.clip((slowest - self.calibration.rise[row, 2]) / (slowest - HELPED), 0, 1))

    def _ease(self, leap, same, eased, shifted):
        """(share of the breath that gives way under a slur, s for it to come back). shifted: the slide alone moves, and a light tongue does it."""
        ease, back = (0.0 if shifted else self.style.slur_ease, EASE_BACK) if same and not eased else (leap.ease, leap.back)
        return min(ease * YIELD[self.instrument.kind][1], MOST_EASE), back

    def _whole(self, row):
        """Samples of the round trip of a way, which its harmonic divides."""
        note, harmonic, _ = self.instrument.ways[row]
        return harmonic * FS / self.instrument.frequency(note, 0.0, row)

    def _arm(self, k, x):
        """Of a glissando, of which the share x of the time is gone: (share of the way of the slide, factor on the breath)."""
        rng, life, arch = np.random.default_rng((self.style.seed, k, 7)), min(self.style.life, 2.0), np.sin(np.pi * np.clip(x, 0, 1))
        skew = life * GLISS_SKEW * np.clip(rng.standard_normal(), -1.5, 1.5)
        way = _smooth(x + skew * arch * arch / np.pi) + life * GLISS_UNEVEN * arch * np.clip(_wander(rng, len(x), 5.0), -2, 2)
        return np.clip(way, 0, 1), 1 - GLISS_EASE * arch * arch + life * GLISS_BREATH * arch * _wander(rng, len(x), 4.0)

    def _slur_buzz(self, row, note, leap, same, help_):
        """(share, s) of the buzz of the lips on the new note of a slur."""
        i = self.instrument
        return 0.0 if same else help_ * leap.buzz * (1 + leap.louder * (note.layer - 2)), \
            max(SLUR_BUZZ_TIME, PERIODS / i.frequency(note.pitch))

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
        waver = style.life * (SLIDE_WAVER if i.kind == "slide" else 1.0) * (2.0 * _wander(rng, n, 1.7) + 1.0 * _wander(rng, n, 9.0))
        gusts = 10 ** (style.life * GUSTS * _wander(rng, n, 3.0))
        depth = np.zeros(n) + (1.0 if wheel is None and not style.automatic_vibrato else 0.0)
        if wheel is not None:
            depth = np.interp(t, *wheel)
        if style.automatic_vibrato:
            for s in line:
                if s.stop - s.start > 0.5:
                    depth = np.maximum(depth, _smooth((t - s.start - 0.3) / 0.35) * (t < s.stop))
        turns = np.cumsum(style.vibrato_hz * (1 + 0.04 * style.life * _wander(rng, n, 1.0))) / RATE
        wave = depth * np.sin(2 * np.pi * (turns + style.vibrato_phase))
        cents = style.tuning + waver + style.vibrato_cents * wave
        gusts = gusts * 10 ** (style.vibrato_cents * wave / 20 * 0.02)     # a fifth of a dB of breath or so per 10 cents
        moves, slot, fade, before = [], 0, np.zeros(n), None
        tongue, arm = np.ones((2, n))
        gate, plunger = np.zeros(n), self._hand(line, t, hand)
        rows = (kernel.LIP_FREQUENCY, kernel.LIP_OPENING, kernel.LIP_MASS)
        for k, s in enumerate(line):
            a = ARTICULATIONS[s.note.articulation]
            following = line[k + 1] if k + 1 < len(line) else None
            # The lips and valves are ready half a silence ahead.
            begin = s.start if s.slurred or k == 0 else 0.5 * (line[k - 1].stop + s.start)
            if slid[k]:                 # the slide leaves the note before early, to arrive in time
                begin -= style.glissando * (s.start - line[k - 1].start)
            change = self._change(ways[k], s.note, (ways[k - 1], line[k - 1].note) if k else None)
            sliding = s.slurred and not slid[k] and i.kind == "slide" and change[4] > 0
            shifted = sliding and self._shifted(ways[k], ways[k - 1])
            if shifted:
                scale = slide_scale(change[4])
                out_ = min(SLIDE_OUT * scale, 0.45 * (s.start - line[k - 1].start))
                begin -= out_
            first = 0 if k == 0 else int(begin * RATE)
            here = np.arange(first, n)
            layer = np.interp(t[here], *breath) if breath is not None else np.full(len(here), float(np.clip(s.note.layer + a.layers, -1, TOP)))
            place = plunger[here] if s.note.mute == "plunger" else 0.0
            bend, tubes, other, lost, helped = self._bend(s, ways[k], t[here])
            pressure, own, opening, mass, delay = self._targets(ways[k], layer - lost, cents[here], place, bend, tubes[0])
            drop = i.ways[ways[k]][2]
            same, leap, gliding, eased, travel, glide = change
            bent = None
            if s.slurred and i.kind in BENDS:
                bent = self._bent(s.note, line[k - 1].note, same, style.life * _chance(np.random.default_rng((style.seed, k, 9))))
                glide, leap = glide * bent.pace, replace(leap, ease=min(leap.ease * bent.ease, 0.8))
                lasts = min(VALVE_LEAN, 0.5 * (s.start - line[k - 1].start))
                early = np.arange(int((s.start - lasts) * RATE), n)
                x = bent.lean * lean_shape(t[early] - s.start, lasts)
                c[kernel.DELAY_A + slot, early] += self._whole(ways[k - 1]) * (2 ** (-x / 1200) - 1)
                c[kernel.LIP_FREQUENCY, early] *= 2 ** (x / 1200)
                flat = bent.flat * np.exp(-(t[here] - s.start) / FLAT_TIME)
                delay, own = delay + self._whole(ways[k]) * (2 ** (flat / 1200) - 1), own * 2 ** (-flat / 1200)
                arm[early] *= light_tongue(t[early] - s.start - 0.5 * (glide if same else leap.tube) + BENDS[i.kind].early, bent.touch, BENDS[i.kind].into, BENDS[i.kind].out)
            if slid[k] and not eased:
                glide = s.start - t[first]
                gone = (t[here] - t[first]) / glide
                path, relaxed = self._arm(k, gone)
                arm[here] *= relaxed
            if shifted:
                path = slide_path(t[here] - s.start, out_, SLIDE_IN * scale)
                arm[here] *= light_tongue(t[here] - s.start)
            elif sliding and not same:
                lean, late = self._leaning(ways[k], ways[k - 1])
                early = np.arange(int(max(s.start - LEAN_TIME, 0.5 * (s.start + line[k - 1].start)) * RATE), n)
                x = np.clip((t[early] - t[early[0]]) / (s.start - t[early[0]]), 0, 1) ** 1.5
                c[kernel.DELAY_A + slot, early] += lean * x
                c[kernel.LIP_FREQUENCY, early] /= 1 + lean * x / self._whole(ways[k - 1])
                left = late * np.exp(-(t[here] - s.start) / LATE_TIME)
                delay = delay - left
                own = own / (1 - left / self._whole(ways[k]))
            if s.slurred:
                x = path if shifted else _smooth((t[here] - t[first]) / (glide if slid[k] or same and i.kind == "slide" else style.slur if same and not eased else leap.lips))
                if slid[k] and not eased:
                    x = np.interp(t[here] - GLISS_LIPS[s.note.pitch < line[k - 1].note.pitch], t[here], path)
                for row, value in zip(rows, (own, opening, mass)):
                    # The lips may still buzz, and be shut, when a short note is left.
                    c[row, here] = np.maximum(c[row, here], 1e-3 * value) ** (1 - x) * value ** x
                c[kernel.MOUTH, here] += x * (pressure - c[kernel.MOUTH, here])
            else:
                for row, value in zip(rows, (own, opening, mass)):
                    c[row, here] = value
                c[kernel.MOUTH, here] = pressure
            turning = bool(other.any())             # the harmonic changes along the curve: two lengths take turns
            spare = np.clip(delay - tubes[0] + tubes[1], SHORTEST, LONGEST) if turning else delay
            # Valves: the new length goes where nothing is heard, then takes over.
            if before is None:
                for row in (kernel.DELAY_A, kernel.DELAY_B):
                    c[row] = delay
                c[kernel.PLACE_A] = c[kernel.PLACE_B] = place
                route[:] = drop
                if turning:
                    c[kernel.DELAY_B, here] = spare
                    fade[here] = other
                    slot = int(other[-1] > 0.5)
            elif turning:
                x = _smooth((t[here] - t[first] - 1 / RATE) / (leap.tube if s.slurred else style.valve))
                # What the curve starts with goes where nothing is heard. The length before goes on until it is not heard either.
                early, late = (spare, delay) if other[0] > 0.5 else (delay, spare)
                new = 1 - slot
                c[kernel.DELAY_A + new, here], c[kernel.PLACE_A + new, here], route[new, here] = early, place, drop
                free = here[x >= 1]
                c[kernel.DELAY_A + slot, free], c[kernel.PLACE_A + slot, free], route[slot, free] = late[x >= 1], np.broadcast_to(place, len(here))[x >= 1], drop
                started = other if other[0] > 0.5 else 1 - other            # share of the length of the start
                share = np.where(x < 1, x, started)
                fade[here] = share if new else 1 - share
                slot = new if share[-1] > 0.5 else slot
            else:
                slot = 1 - slot
                c[kernel.DELAY_A + slot, here] = delay
                c[kernel.PLACE_A + slot, here] = place
                route[slot, here] = drop
                x = _smooth((t[here] - t[first] - 1 / RATE) / (glide if s.slurred and same else leap.tube if s.slurred else style.valve))
                fades = x
                if shifted or slid[k] and not eased:
                    x = path
                if s.slurred and (same or gliding):         # the lips hold the harmonic: the length glides, since two lengths at once would stop it
                    old = kernel.DELAY_A + 1 - slot
                    both = c[old, here] ** (1 - x) * delay ** x
                    c[old, here] = c[kernel.DELAY_A + slot, here] = both
                fade[here] = fades if slot else 1 - fades
            moved = i.pressed(before) ^ i.pressed(drop) if before is not None else ()
            if moved or travel:
                lasts = glide if s.slurred else min(max(s.start - t[first], 0.0) + style.valve, 0.25)
                if moved:
                    moves.append(Move(t[first] + style.valve, valves=len(moved)))
                if travel:
                    moves.append(Move(t[first] + lasts, travel=travel, lasts=lasts))
            before = drop
            if i.kind == "slide":
                for part in ((t[here] >= s.start) & (t[here] < 0.5 * (s.start + s.stop)), (t[here] >= 0.5 * (s.start + s.stop)) & (t[here] < s.stop)):
                    path = (tubes[0] + other * (tubes[1] - tubes[0]))[part]
                    moving = np.flatnonzero(np.abs(np.diff(path)) > 1e-6)
                    if len(moving):
                        moves.append(Move(t[here][part][moving[-1]], travel=np.ptp(path) * C / (2 * FS), lasts=(moving[-1] - moving[0] + 1) / RATE))
            if s.note.flutter:
                fluttering = here[(t[here] >= s.start) & (t[here] < s.stop)]
                tongue[fluttering] = self._flutter(np.random.default_rng((style.seed, k)), t[fluttering], s.note.flutter)
            # Tongue. A glissando has none, and its lips stay on their harmonic.
            on = here[:0] if slid[k] else here[t[here] >= s.start]
            help_ = np.clip(self.calibration.rise[ways[k], 2] / HELPED, 0.2, 1.0)       # high notes speak at once
            urge = 0.0 if s.note.stopped else help_         # a stopped bell answers so soon that more would throw the note to another harmonic
            weight = 0.0 if s.note.stopped else a.weight
            since = t[on] - s.start
            if s.slurred:
                buzz, lasts = self._slur_buzz(ways[k], s.note, leap, same, help_)
                c[kernel.BUZZ, here] = 0.0           # at its first value, the kernel looks where the lips are
                c[kernel.BUZZ, on[1:]] = (buzz * np.exp(-since / lasts) * _smooth(since / leap.rise))[1:]
                c[kernel.BUZZ_LEAD, here] = leap.lead
                c[kernel.BUZZ_FREQUENCY, on] = i.frequency(s.note.pitch, style.equal, ways[k]) * 2 ** (np.broadcast_to(bend, len(here))[len(here) - len(on):] / 12)
                buzz = 0.0
            else:
                c[kernel.BUZZ, here] = 0.0
                buzz, lasts = help_ * a.buzz, BUZZ_TIME
            f = i.frequency(s.note.pitch, style.equal, ways[k])
            if s.note.approach or s.note.leave:             # the buzz follows the curve, and goes on while the harmonics change
                there = t[here] >= s.start
                turns = np.cumsum(f * 2 ** (bend[there] / 12)) / RATE
                if not slid[k]:
                    c[kernel.LIP_OPENING, on] *= 1 + np.maximum(buzz * np.exp(-since / lasts), helped[there]) * np.sin(2 * np.pi * turns)
            else:
                c[kernel.LIP_OPENING, on] *= 1 + buzz * np.exp(-since / lasts) * np.sin(2 * np.pi * f * since)
            if s.slurred:
                ease, back = self._ease(leap, same, eased, shifted)
                ahead = min(YIELD[i.kind][0], 0.4 * (s.start - line[k - 1].start))
                yielding = np.arange(int((s.start - ahead) * RATE), on[0] if len(on) else 0)
                gate[yielding] *= easing(t[yielding] - s.start, ease, back, ahead)
                gate[on] = easing(since, ease, back, ahead)
            else:
                gate[on] = _smooth(since / a.attack) * (1 + weight * (1 - 0.1 * s.note.layer) + urge * a.push * (1 - 0.15 * s.note.layer) * np.exp(-since / PUSH_TIME)
                                                        - a.bloom * self._bloom(ways[k], s.note.stopped) * min((s.stop - s.start) / BLOOMING, 1) * np.exp(-since / BLOOM_TIME))
                c[kernel.LIP_OPENING, here[t[here] < s.start]] = 0.0
            if following is None or not following.slurred:
                off = here[t[here] >= s.stop - a.release]
                gate[off] *= 1 - _smooth((t[off] - s.stop + a.release) / a.release)
        c[kernel.MOUTH] *= gate * gusts * tongue * arm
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
        voice = Voice(self.instrument.air, self.instrument.lips.width, self.instrument.brassiness, self.style.seed, self.instrument.lips.roundness)
        out = voice.render(c, route)[0]
        if self.style.brightness:
            out = shelf(out, SHELF_DB * float(np.clip(self.style.brightness, -1, 1)))
        self._valves(out, moves)
        return out, refused

    def _valves(self, out, moves, rng=None):
        """Adds the small knock of the valves that land, and the breeze of the slide."""
        rng = rng or np.random.default_rng(self.style.seed + 1)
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
