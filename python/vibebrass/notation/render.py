"""Plays the lines of a score with an ensemble, offline: the mix, and each musician alone, in 48 kHz / 24-bit WAV files.

The recording starts `LEAD` before the first bar asked for. All the files of a score have the same length and the same gain: put side by side, they add up to the mix.
"""
from __future__ import annotations

import copy
import os
import re
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import wav
from ..audition import note_name
from ..calibration.bank import Bank
from ..performance.ensemble import LARGEST
from ..performance.stage import on_stage_in_blocks
from ..presets import ensembles, instruments
from ..presets import microphones as microphone_presets
from ..presets.library import slug
from ..progress import Step
from . import musicxml
from .interpret import Reading, desks, interpret
from .musicxml import ScoreError

LEAD = 0.2                       # s before the first note, for a player who is early
TAIL = 4.0                       # s of reverberation after the last note, at most
DRY = "dry"
# Names of the parts, in English, French, German, Italian and Spanish; the first that fits is taken. None: a wind that is not one of ours, in spite of its name.
NAMES = (
    (r"cor anglais|english ?horn|corno inglese|englischhorn|basset|saxhorn soprano", None),
    (r"(bass|contra|kontra).{0,3}(trombone|posaune)|(trombone|posaune|tromb?\.?)s?.{0,3}(bass|contra|kontra)|\bb\. ?(tbn|trb|pos)", "trombone_bass"),
    (r"trombon|posaune|\btbn|\btrb|\btrbn|\bpos\b|euphoni|bar[iy]ton(e|horn)? ?(horn|t\.?c\.?|b\.?c\.?)|tenor ?horn|\bbaryton\b|sackbut|sacqueboute", "trombone_tenor"),
    (r"tuba|sousa|helicon|ophicl|\btba\b|bombardon", "tuba_bb"),
    (r"trum?pet|trompet|\btromb[ae]\b|\btpt|\btrp|\btr\b|cornet|kornett|\bcorn\b|fl[uü]e?gel|bugle|clairon|clarin[io]\b", "trumpet_bb"),
    (r"horn|\bcors?\b|\bcorn[io]\b|\btrompas?\b|\bhrn?\b|\bhn\b|\bcor\.", "horn_double"),
)
SOUNDS = (("brass.trombone.bass", "trombone_bass"), ("brass.trombone.contrabass", "trombone_bass"), ("brass.trombone", "trombone_tenor"), ("brass.sackbutt", "trombone_tenor"),
          ("brass.euphonium", "trombone_tenor"), ("brass.baritone", "trombone_tenor"), ("brass.trumpet", "trumpet_bb"), ("brass.cornet", "trumpet_bb"), ("brass.flugelhorn", "trumpet_bb"),
          ("brass.bugle", "trumpet_bb"), ("brass.french-horn", "horn_double"), ("brass.natural-horn", "horn_double"), ("brass.alto-horn", "horn_double"), ("brass.mellophone", "horn_double"),
          ("brass.tuba", "tuba_bb"), ("brass.sousaphone", "tuba_bb"), ("brass.ophicleide", "tuba_bb"), ("brass.helicon", "tuba_bb"))
TENOR_LOWEST = 40                # MIDI, of a tenor trombone without its valve
PROGRAMS = {57: "trumpet_bb", 58: "trombone_tenor", 59: "tuba_bb", 60: "trumpet_bb", 61: "horn_double"}


def suggest(desk):
    """(id of the instrument that suits a line, whether the line is written for a brass instrument): by its name, its sound, its MIDI program, else its range."""
    part = desk.staff.part
    name = part.name.lower()
    found = next(((True, id_) for pattern, id_ in NAMES if re.search(pattern, name)), None)
    if found is None:
        found = next(((True, id_) for sound, id_ in SOUNDS if part.sound.startswith(sound)), None)
    if found is None and not name.strip() and part.program in PROGRAMS:
        found = True, PROGRAMS[part.program]
    if found and found[1]:
        # The third trombone of an orchestra often goes lower than a tenor trombone, and seldom says that it is a bass.
        return "trombone_bass" if found[1] == "trombone_tenor" and desk.lowest < TENOR_LOWEST else found[1], True
    middle = (desk.lowest + desk.highest) / 2
    return ("trumpet_bb" if middle >= 66 else "horn_double" if middle >= 57 else "trombone_tenor" if middle >= 45 else "tuba_bb"), False


def proposed(found):
    """Numbers of the desks to begin with: the brass, or every line if there is none, and not more than an ensemble has."""
    brass = [d.number for d in found if suggest(d)[1]]
    return (brass or [d.number for d in found])[:LARGEST]


def cast(found, playing=None):
    """{number of a desk: id of its instrument}: as `suggest`, but the trumpets, tenor trombones and horns that play are different ones.
    playing: numbers of the desks; None: those to begin with."""
    out, playing = {}, proposed(found) if playing is None else playing
    for desk in found:
        id_ = suggest(desk)[0]
        out[desk.number] = instruments.another(id_, [out[n] for n in playing if n in out]) if desk.number in playing else id_
    return out


def ensemble_of(found, ids, space="chamber_hall", layout="arc", human=1.0, vibrato=False, title=""):
    """An ensemble preset with one musician per desk, on channels 1, 2, 3... ids: the instrument of each."""
    names, rows = set(), []
    for channel, (desk, id_) in enumerate(zip(found, ids), 1):
        base = desk.staff.name + (f" {desk.rank + 1}" if desk.of > 1 else "")
        name = next(n for n in (base, *(f"{base} ({k})" for k in range(2, 100))) if n not in names)
        names.add(name)
        rows.append(ensembles.new_musician(name, id_, channel, **({"automatic_vibrato": True, "vibrato_cents": 10.0} if vibrato else {})))
    name = title.strip() or "From a score"
    return {"schema_version": 1, "type": "ensemble", "id": slug(name), "name": name, "description": "Made from a score: channel 1 is its first line.", "provenance": "",
            "references": {"microphones": "chamber_ortf" if space in ("small_room", "chamber_hall") else "hall_ortf"},
            "parameters": {"musicians": rows, "layout": {"kind": layout, "spacing_m": 1.0 if space == "small_room" else 1.3},
                           "playing": {"unison": False, "human": float(human), "seed": 1}, "room": ensembles.room_values(space)}}


@dataclass(frozen=True)
class Request:
    """All that is needed, so that another process can do the work."""
    path: str
    desks: tuple                 # numbers of the lines that are played, in `interpret.desks`; the first is for channel 1
    ensemble: dict
    instruments: dict            # presets by id
    microphones: dict
    reading: Reading = Reading()
    dry: bool = False            # without the room: one channel at one metre from each bell
    target: str | None = None    # WAV file of the mix; None: the sound is given back
    tracks: bool = False         # one more file for each musician, beside it


@dataclass
class Result:
    sound: np.ndarray | None     # [sample] or [sample, left and right], when there is no file
    seconds: float
    notes: int
    refused: dict = field(default_factory=dict)      # name of a musician -> notes that the instrument does not have, as MIDI numbers
    slurred: int = 0             # glissandos that the instrument cannot slide
    moved: dict = field(default_factory=dict)        # name -> semitones
    silent: list = field(default_factory=list)       # musicians without a note
    unheard: list = field(default_factory=list)      # lines that nobody plays
    remarks: list = field(default_factory=list)
    tempo: str = ""
    files: list = field(default_factory=list)

    def report(self):
        """What the person should know, in a few sentences."""
        out = [f"{self.notes} notes, {int(self.seconds // 60)} min {self.seconds % 60:02.0f} s"]
        if self.refused:
            count = sum(map(len, self.refused.values()))
            out.append(f"{count} note{'s' * (count > 1)} out of reach left out: " + ", ".join(
                f"{who} {' '.join(note_name(n) for n in sorted(set(notes))[:6])}{' ...' * (len(set(notes)) > 6)}" for who, notes in self.refused.items()))
        if self.unheard:
            out.append(f"nobody plays {', '.join(self.unheard)}")
        if self.silent:
            out.append(f"no note for {', '.join(self.silent)}")
        if self.moved:
            out.append("moved to fit the instrument: " + ", ".join(f"{who} {n:+d} semitones" for who, n in self.moved.items()))
        if self.slurred:
            out.append(f"{self.slurred} glissando{'s' * (self.slurred > 1)} slurred instead")
        if self.remarks:
            out.append(f"not played as written: {', '.join(self.remarks)}")
        if self.tempo:
            out.append(self.tempo)
        return "; ".join(out)


class Renderer:
    """Keeps the last performance: another room, other places or levels only cost a new mix, and a file after a listening costs no more than the writing."""

    def __init__(self, bank=None):
        self.bank, self.key, self.kept = bank or Bank(), None, None

    def render(self, request, tell=lambda step: None):
        """`Result`. ScoreError or PresetError if it cannot be played."""
        made = {id_: instruments.build(doc) for id_, doc in request.instruments.items()}
        scene = ensembles.build(request.ensemble, made, microphone_presets.build(request.microphones))
        tell("Reading the score")
        performance, result = self._play(request, made, tell)
        rows = request.ensemble["parameters"]["musicians"]
        seats = ensembles.ensemble(request.ensemble, {id_: (i, None) for id_, i in made.items()}).seats
        gains = [10 ** (row["level_db"] / 20) for row in rows]
        players = [replace(p, ahead=np.float32(g) * p.ahead, back=np.float32(g) * p.back, seat=seat) for p, g, seat in zip(performance.players, gains, seats)]
        if not any(p.ahead.any() for p in players):
            raise ScoreError("no musician plays: check the instruments, the channels and the bars")
        size = max(len(p.ahead) for p in players)

        def blocks(only=None):
            """The sound of all, or of one musician: [channel, sample], block after block."""
            if not request.dry:
                return on_stage_in_blocks(scene.room, scene.microphones, scene.conductor, players, min(TAIL, 1.1 * scene.room.rt60().max()), only)
            total = np.zeros((1, size), np.float32)
            for k, p in enumerate(players):
                if only is None or only == k:
                    total[0, :len(p.ahead)] += np.float32(10 ** (p.bell.dry_db / 20)) * p.ahead
            return iter([total])

        tell("Mixing" if request.dry else "Mixing in the room")
        mix = np.concatenate([b.astype(np.float32) for b in blocks()], axis=1)
        top = float(np.abs(mix).max())
        if not np.isfinite(top):
            raise ScoreError("the simulation is not stable with these instruments")
        gain = wav.PEAK / max(top, 1e-30)
        result = replace(result, seconds=mix.shape[1] / wav.RATE)
        if request.target is None:
            return replace(result, sound=np.squeeze(mix * np.float32(gain), 0) if request.dry else (mix * np.float32(gain)).T)
        files = [Path(request.target)]
        _write(files[0], [mix], gain)
        if request.tracks:
            heard = [k for k, p in enumerate(players) if p.ahead.any()]
            names = track_names(request.target, [row["name"] for row in rows])
            with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
                jobs = [pool.submit(_write, names[k], blocks(k), gain) for k in heard]
                try:
                    for done, job in enumerate(jobs, 1):
                        job.result()
                        tell(Step(f"{done} of {len(jobs)} tracks written", done / len(jobs)))
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise
            files += [names[k] for k in heard]
        return replace(result, files=[str(f) for f in files])

    def _play(self, request, made, tell):
        doc = copy.deepcopy(request.ensemble)
        p = doc["parameters"]
        for row in p["musicians"]:                       # what the mix alone needs
            row.update(level_db=0.0)
        stamp = os.stat(request.path) if os.path.exists(request.path) else None
        key = (request.path, stamp and (stamp.st_mtime_ns, stamp.st_size), request.desks, request.reading, repr(p["musicians"]), repr(p["playing"]),
               repr({k: v["parameters"] for k, v in request.instruments.items()}))
        if key == self.key:
            return self.kept
        self.key = self.kept = None                      # its memory is needed
        score = musicxml.read(request.path)
        found = {d.number: d for d in desks(score)}
        if not request.desks or any(n not in found for n in request.desks) or len(set(request.desks)) != len(request.desks):
            raise ScoreError(f"choose lines from 1 to {len(found)}")
        chosen, rows = [found[n] for n in request.desks], p["musicians"]
        # A line is written for the first musician of its channel: its mutes, its slide, its reach. In unison, everyone plays the first line.
        first = {}
        for row in rows:
            first.setdefault(1 if p["playing"]["unison"] else int(row["channel"]), made[row["instrument"]])
        played = interpret(score, chosen, [first.get(c, made[rows[0]["instrument"]]) for c in range(1, len(chosen) + 1)], request.reading, LEAD)
        ready = {}
        for id_ in sorted({row["instrument"] for row in rows}):
            channels = {int(row["channel"]) for row in rows if row["instrument"] == id_}
            notes = [n for c, part in played.parts.items() if p["playing"]["unison"] or c in channels for n in part.notes]
            pitches = {q for n in notes for q in (range(n.pitch % 12, 128, 12) if p["playing"]["unison"] else (n.pitch,))}
            mutes = {n.mute for n in notes} & made[id_].mutes.keys()
            slides = any(n.articulation == "glissando" for n in notes)
            r = self.bank.ready(request.instruments[id_], pitches, tuple(sorted(mutes)), every=slides, tell=tell)
            ready[id_] = r.instrument, r.calibration
        tell(Step("The musicians play", 0.0))
        performance = ensembles.ensemble(doc, ready).play(played.parts, tell=lambda done, count: tell(Step("The musicians play", done / count)))
        names = [row["name"] for row in rows]
        by_channel = {}
        for row in rows:
            by_channel.setdefault(int(row["channel"]), row["name"])
        count = sum(len(part.notes) for part in played.parts.values())
        result = Result(None, 0.0, count, {names[k]: [n.pitch for n in notes] for k, notes in performance.refused.items()}, sum(map(len, performance.broken.values())),
                        {by_channel[c]: n for c, n in played.moved.items() if c in by_channel},
                        [names[k] for k, one in enumerate(performance.players) if not one.ahead.any() and k not in performance.refused],
                        [chosen[c - 1].name for c in performance.unheard], played.remarks, played.tempo)
        self.key, self.kept = key, (performance, result)
        return self.kept


def track_names(target, names):
    """The file of each musician, beside that of the mix."""
    target = Path(target)
    return [target.with_name(f"{target.stem}_{k:02d}_{slug(name)}.wav") for k, name in enumerate(names, 1)]


def _write(path, blocks, gain):
    """48 kHz / 24 bits, block after block. A file is only there once it is whole."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with wave.open(str(temporary), "wb") as file:
            for k, x in enumerate(blocks):
                if k == 0:
                    file.setnchannels(x.shape[0])
                    file.setsampwidth(3)
                    file.setframerate(wav.RATE)
                file.writeframes(wav.samples(x, gain))
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
