"""Short sounds to judge a preset: a note or a phrase of one instrument, or a few chords of an ensemble in its room. 48 kHz."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace

import numpy as np

from .calibration.bank import Bank
from .model.instrument import LAYERS
from .performance.ensemble import Ensemble, Musician, Part
from .performance.player import Note, Player, Style
from .presets import ensembles, instruments
from .presets import microphones as microphone_presets
from .presets.fields import PresetError

PEAK = 0.5                   # every sound is played at this level: listen to the timbre, not to the loudness
STOPPED = "stopped"          # offered among the mutes of a horn
KEPT = 3                     # performances of ensembles
TAIL = 2.5                   # s of reverberation after the last note, at most
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Semitones from the root, start and duration in s, articulation. The notes marked legato are slurred to the next one.
PHRASE = ((0, 0.0, 0.45, "normal"), (4, 0.45, 0.45, "normal"), (7, 0.9, 0.225, "staccato"), (7, 1.125, 0.225, "staccato"), (12, 1.35, 0.6, "accent"),
          (11, 1.95, 0.225, "legato"), (9, 2.175, 0.225, "legato"), (7, 2.4, 0.225, "legato"), (5, 2.625, 0.225, "legato"),
          (4, 2.85, 0.225, "legato"), (2, 3.075, 0.225, "legato"), (0, 3.3, 1.5, "normal"))
# Own chords in G: (length in quarters, soprano, alto, tenor, bass).
CHORALE = ((1, 71, 67, 62, 43), (1, 72, 67, 64, 48), (1, 74, 67, 62, 47), (1, 76, 67, 60, 48), (1, 74, 66, 57, 50), (1, 72, 66, 57, 50), (2, 71, 67, 59, 43))
CHORD = ((3, 74, 67, 59, 43),)
PACE = 0.65                  # s, a quarter


@dataclass(frozen=True)
class Request:
    """All that is needed, so that another process can do the work."""
    instrument: dict
    what: str = "note"
    note: int | None = None  # MIDI, as it sounds; None: the root of the phrase
    layer: float = 2.0       # 0 pp to 4 ff
    mute: str = ""           # of the instrument, or STOPPED
    space: str | None = None        # of `ensembles.SPACES`; None: dry, at one metre
    microphones: dict | None = None


@dataclass(frozen=True)
class EnsembleRequest:
    ensemble: dict
    instruments: dict        # presets by id
    microphones: dict
    what: str = "phrase"
    layer: float = 2.0
    only: int | None = None  # the only musician that is heard; None: all


def note_name(midi):
    return f"{NAMES[int(midi) % 12]}{int(midi) // 12 - 1}"


def note_number(text):
    """MIDI note of a name such as F#3, Bb2 or 60."""
    text = text.strip()
    if text.lstrip("-").isdigit():
        return int(text)
    letter, rest = text[:1].upper(), text[1:]
    if letter not in "ABCDEFG" or not letter:
        raise PresetError(f"{text!r} is not a note: write F#3, Bb2 or a MIDI number")
    step = NAMES.index(letter)
    while rest[:1] in ("#", "b") and rest:
        step += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    if not rest.lstrip("-").isdigit():
        raise PresetError(f"{text!r} is not a note: write F#3, Bb2 or a MIDI number")
    return step + 12 * (int(rest) + 1)


def reach(doc, mute=""):
    """(lowest, highest) note of an instrument."""
    p = doc["parameters"]
    return (p["horn"]["stopped_lowest"], p["horn"]["stopped_highest"]) if mute == STOPPED else (p["playing"]["lowest"], p["playing"]["highest"])


def root(doc, mute=""):
    """Where the phrase starts: the note of the open tube, in the octave that leaves the phrase in the middle of the range."""
    low, high = reach(doc, mute)
    name = doc["parameters"]["playing"]["open_note"] % 12
    fitting = [n for n in range(128) if n % 12 == name and low <= n <= high] or [low]
    return min(fitting, key=lambda n: abs(n - (low + high) / 2 + 6))


def to_level(sound, peak=PEAK):
    top = np.max(np.abs(sound), initial=0.0)
    if not np.isfinite(top):
        raise PresetError("the simulation is not stable with these values")
    if top == 0:
        raise PresetError("this preset makes no sound")
    return (sound * (peak / top)).astype(np.float32)


def _list(notes):
    return ", ".join(note_name(n) for n in sorted(set(notes)))


def _voices(ranges, tuba):
    """Which note of each chord a musician plays, and by how much it is moved. ranges: (lowest, highest) by channel, tuba: the channels of the tubas."""
    out = {}
    order = sorted(ranges, key=lambda c: -sum(ranges[c]))
    for k, channel in enumerate(order):
        voice = int(3 * k / (len(order) - 1) + 0.5) if len(order) > 1 else 0
        (low, high), notes = ranges[channel], [chord[1 + voice] for chord in CHORALE]
        moves = [m for m in range(-48, 49, 12) if low <= min(notes) + m and max(notes) + m <= high]
        out[channel] = voice, min(moves or [0], key=lambda m: abs(m + 12 * (channel in tuba and voice == 3)))
    return out


class Listener:
    """Renders the requests, and keeps what can serve again."""

    def __init__(self, bank=None):
        self.bank, self.kept, self.scores = bank or Bank(), [], None         # kept: [(key, performance, remark)], the newest last

    def render(self, request, tell=lambda step: None):
        """(float32 sound, [sample] or [sample, 2]; what the person should know, or ""). `notation.render.Result` for a score."""
        if not isinstance(request, (Request, EnsembleRequest)):
            if self.scores is None:
                from .notation.render import Renderer        # it needs this module
                self.scores = Renderer(self.bank)
            return self.scores.render(request, tell)
        out, remark = (self._ensemble if isinstance(request, EnsembleRequest) else self._instrument)(request, tell)
        return to_level(out), remark

    def _instrument(self, request, tell):
        doc = request.instrument
        low, high = reach(doc, request.mute)
        first = root(doc, request.mute)
        if request.what == "note":
            note = first if request.note is None else request.note
            if not low <= note <= high:
                raise PresetError(f"{note_name(note)} is out of reach: {'stopped notes go' if request.mute == STOPPED else 'this instrument goes'} from {note_name(low)} to {note_name(high)}")
            wanted = [(note, 0.0, 2.0, "normal")]
        else:
            wanted = [(first + step, *rest) for step, *rest in PHRASE]
        stopped, mute = request.mute == STOPPED, "" if request.mute == STOPPED else request.mute
        notes = [Note(start, lasts, pitch, request.layer, how, stopped, mute, (0.0, 1.0) if lasts > 1 else 0.5) for pitch, start, lasts, how in wanted if low <= pitch <= high]
        ready = self.bank.ready(doc, {n.pitch for n in notes}, (mute,) if mute else (), tell=tell)
        player = Player(ready.instrument, ready.calibration, Style(vibrato_cents=10.0, automatic_vibrato=True))
        silent = {n.pitch for n in player.refused(notes)}
        notes = [n for n in notes if n.pitch not in silent]
        if not notes:
            raise PresetError(f"{_list(silent)} does not speak with these values")
        tell("Playing")
        one = Ensemble([Musician(ready.instrument, ready.calibration, 1, player.style)], "line", human=0)
        played = one.play({1: notes})
        if request.space:
            room = ensembles.ROOMS[request.space]
            at = ensembles.room_values(request.space)["conductor_m"]
            out = played.in_room(room, microphone_presets.build(request.microphones), at, min(TAIL, 1.1 * room.rt60().max())).T
        else:
            out = played.players[0].ahead
        return out, f"{_list(silent)}: does not speak with these values" if silent else ""

    # Ensembles
    def _ensemble(self, request, tell):
        """The musicians play once, which is the long part. Another room, other places, levels or microphones only cost a new mix."""
        made = {id_: instruments.build(doc) for id_, doc in request.instruments.items()}
        scene = ensembles.build(request.ensemble, made, microphone_presets.build(request.microphones))
        players, remark = self._play(request, made, tell)
        tell("Mixing in the room")
        ensemble = ensembles.ensemble(request.ensemble, {id_: (i, None) for id_, i in made.items()})
        placed = [replace(p, ahead=p.ahead * gain, back=p.back * gain, seat=seat) for p, seat, m in zip(players, ensemble.seats, ensemble.musicians)
                  for gain in (10 ** (m.level_db / 20),)]
        if request.only is not None and request.only >= len(placed):
            raise PresetError("this musician is no longer there")
        out = replace(self.performance, players=placed).in_room(scene.room, scene.microphones, scene.conductor, min(TAIL, 1.1 * scene.room.rt60().max()), request.only)
        return out.T, remark

    def _play(self, request, made, tell):
        doc = copy.deepcopy(request.ensemble)
        p = doc["parameters"]
        for row in p["musicians"]:
            row.update(name="", level_db=0.0)
        used = {row["instrument"] for row in p["musicians"]}
        key = json.dumps([request.what, request.layer, p["musicians"], p["playing"], {k: v["parameters"] for k, v in request.instruments.items() if k in used}], sort_keys=True)
        found = next((k for k in self.kept if k[0] == key), None)
        if found:
            self.performance = found[1]
            return found[1].players, found[2]
        ranges, tuba = {}, set()
        for row in p["musicians"]:
            i, channel = made[row["instrument"]], int(row["channel"])
            low, high = ranges.get(channel, (0, 127))
            ranges[channel] = max(low, i.lowest), min(high, i.highest)
            tuba |= {channel} if i.kind == "tuba" else set()
        parts, chords = {}, CHORD if request.what == "note" else CHORALE
        for channel, (voice, move) in _voices(ranges, tuba).items():
            start, parts[channel] = 0.0, []
            for length, *chord in chords:
                parts[channel].append(Note(start, length * PACE, chord[voice] + move, request.layer, "tenuto"))
                start += length * PACE
        pitches = {n.pitch for notes in parts.values() for n in notes}
        ready = {}
        for id_ in sorted(used):
            i = made[id_]
            r = self.bank.ready(request.instruments[id_], {n for n in i.notes if any((n - q) % 12 == 0 for q in pitches)}, tell=tell)
            ready[id_] = r.instrument, r.calibration
        tell("The musicians play. Next time, only what changed is computed again")
        self.performance = ensembles.ensemble(doc, ready).play({c: Part(n) for c, n in parts.items()})
        silent = [(k, {n.pitch for n in notes}) for k, notes in self.performance.refused.items()]
        remark = "; ".join(f"{request.ensemble['parameters']['musicians'][k]['name']} does not have {_list(n)}" for k, n in silent)
        self.kept = [*self.kept, (key, self.performance, remark)][-KEPT:]
        return self.performance.players, remark
