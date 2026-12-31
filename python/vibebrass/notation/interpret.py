"""Turns a score into what each player does: when, how loud, tongued or slurred, with which mute and which effect.

Plain rules, not a model of a musician. The time comes from the whole score, never from the staff alone: players computed one by one
stay together. From VibeStrings, by the same author, for the tempo. Rules: docs/ALGORITHMS.md, "Scores".
"""
from __future__ import annotations

import itertools
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from ..performance.ensemble import Part
from ..performance.player import ARTICULATIONS, Note
from . import tempi
from .musicxml import QUARTER, ScoreError

USUAL, TOP = 2.0, 4.0            # dynamics of the engine: 0 is pp, 2 mf, 4 ff
DYNAMICS = {"pppppp": 0.0, "ppppp": 0.0, "pppp": 0.0, "ppp": 0.0, "pp": 0.0, "p": 1.0, "mp": 1.5, "mf": USUAL, "f": 3.0, "ff": 3.7, "fff": TOP, "ffff": TOP, "fffff": TOP, "ffffff": TOP}
ACCENTED = {"sf", "sfz", "sffz", "fz", "rf", "rfz", "sfp", "sfpp", "fp", "pf", "sfzp"}
LOUDER = re.compile(r"\b(cresc|crescendo)\b")
SOFTER = re.compile(r"\b(dim|dimin|diminuendo|decresc|decrescendo|calando|morendo|smorz|smorzando|perdendosi)\b")
STEP = 1.0                       # dynamics that a hairpin adds when the score does not say where it goes
TRILL = 0.10                     # s, for each note of a trill: the lips and the valves need about that
GRACE = 0.09                     # s, of a quick grace note, at most
SHORTEST = 0.05                  # s, of a note
REPEAT = 0.09                    # s, of the notes of a measured tremolo: faster, the tongue flutters
CELL = QUARTER // 8              # ticks: the tempo is taken as constant on this length
WIDEST = 4                       # players on one staff

# What is held in the bell, in English, French, German and Italian. The first that fits is taken.
_MUTE = r"(sord|sord[io]n\w*|surdin\w*|sourdin\w*|mutes?|muted|(ge)?dämpf\w*|dampf\w*)\b"
BARE = re.compile(rf"\b(senza|via|without|no|non|sans|ohne|levare|leva|togliere|oter|otez|enlever|enlevez|retirer|retirez|remove) (il |la |le |les |the )?(\w+ )?{_MUTE}"
                  rf"|\b{_MUTE}\.? (off|out|weg|ab)\b|\bunmuted?\b|\bopen\b(?! (string|horn))|\bouvert|\boffen\b|\baperto\b|\bnaturale? (horn|cor)")
STOPPED = re.compile(r"\b(stopped|hand[- ]?stop\w*|gestopft|gest\b|bouche|chiuso|cuivre bouche)")
KINDS = ((re.compile(r"\b(harmon|wah[- ]?wah mute|wa[- ]?wa mute|bubble)\b"), "harmon"), (re.compile(r"\b(plunger|wa+h?[- ]wa+h?|wah|debouchoir|ventouse)\b"), "plunger"),
         (re.compile(r"\b(cup|bol)\b"), "cup"), (re.compile(r"\b(bucket|velvet|velours|hat|derby|in stand|solotone|practice|whisper)\b"), "cup"),
         (re.compile(r"\b(straight mute|st\. ?mute|seche|sock)\b"), "straight"))
OTHERS = re.compile(r"\b(bucket|velvet|velours|hat|derby|in stand|solotone|practice|whisper)\b")      # played with the cup, and said
PLAYBACK = {"on": "straight", "straight": "straight", "cup": "cup", "harmon-no-stem": "harmon", "harmon-stem": "harmon", "bucket": "cup", "plunger": "plunger", "hat": "cup",
            "solotone": "cup", "practice": "cup", "stop-mute": "stopped", "stop-hand": "stopped", "echo": "stopped", "palm": "straight", "off": ""}
FLUTTER = re.compile(r"\b(flz|flt|flutter\w*|flatter\w*|frull\w*|frullato|growl)\b")
ORDINARY = re.compile(r"\b(ord|ordinario|nat|naturale|modo ord|normale?|norm)\b")
ALONE, TOGETHER = re.compile(r"^(1|i|1o|1st|solo|un solo|one player|1 solo|1er)$"), re.compile(r"\b(a ?[2345]|a due|tutti|unis\w*|all|both|zu ?[234]|1\. ?2|soli)\b")
SWING, STRAIGHT = re.compile(r"\b(swing|swung|shuffle)\b"), re.compile(r"\b(straight(?! mute)|even|binaire|latin)\b")
SWUNG = 2 / 3                    # share of the quarter note that the first eighth takes

# Semitones, see `Note.approach` and `Note.leave`.
EFFECTS = {"scoop": ("approach", -2.0), "plop": ("approach", 4.0), "doit": ("leave", 5.0), "falloff": ("leave", -7.0), "rip": ("approach", -7.0), "smear": ("approach", -1.0)}
SAID = ((re.compile(r"\b(fall|falls|fall[- ]?off|chute)\b"), "falloff"), (re.compile(r"\bdoit\b"), "doit"), (re.compile(r"\bscoop\b"), "scoop"), (re.compile(r"\bplop\b"), "plop"),
        (re.compile(r"\brip\b"), "rip"), (re.compile(r"\bsmear\b"), "smear"))
# Written on notes, and played without.
IGNORED = {"brass-bend": "bends", "flip": "flips", "golpe": "golpe", "thumb-position": "thumb position", "snap-pizzicato": "pizzicato", "harmonic": "harmonics", "up-bow": "bowing",
           "down-bow": "bowing", "arpeggiate": "arpeggios"}


@dataclass(frozen=True)
class Reading:
    """What the person chooses."""
    first: str | None = None     # numbers of the bars, as printed
    last: str | None = None
    transpose: int | None = None # semitones; None: whole octaves, and only for a line that is mostly out of reach of its instrument
    pace: float = 1.0            # 2 is twice as fast
    expression: float = 1.0      # 0: as written; 1: usual; 2: twice as much


class Time:
    """Seconds at a tick. Can be sent to another process."""

    def __init__(self, ticks, seconds):
        self.ticks, self.at = np.asarray(ticks, float), np.asarray(seconds, float)

    def __call__(self, tick):
        t = float(np.interp(tick, self.ticks, self.at))
        if tick > self.ticks[-1]:
            t += (tick - self.ticks[-1]) * (self.at[-1] - self.at[-2]) / (self.ticks[-1] - self.ticks[-2])
        return t

    def later(self, tick, seconds):
        """The tick that comes `seconds` after another one, or before it."""
        k = min(max(1, int(np.searchsorted(self.ticks, tick, "right"))), len(self.ticks) - 1)
        return int(round(tick + seconds * (self.ticks[k] - self.ticks[k - 1]) / (self.at[k] - self.at[k - 1])))


class Line:
    """A value along the score: steps and straight ramps, given in order of time."""

    def __init__(self, value):
        self.starts, self.parts = [-1], [(-1, 0, value, value)]

    def step(self, at, value):
        self.ramp(at, at + 1, value, value)

    def ramp(self, start, end, first, last):
        self.starts.append(start)
        self.parts.append((start, max(end, start + 1), first, last))

    def __call__(self, at):
        start, end, first, last = self.parts[bisect_right(self.starts, at) - 1]
        return first + (last - first) * min(1.0, max(0.0, (at - start) / (end - start)))


def plain(words):
    return words.lower().replace("è", "e").replace("é", "e").replace("ù", "u").replace("ú", "u").replace("ô", "o").strip(" .,:;()")


class Flow:
    """The bars in the order they are played, on one line of time."""

    def __init__(self, score, reading):
        order = score.order()
        self.score, self.whole = score, True
        if reading.first or reading.last:
            numbers = [score.bars[i].number for i in order]
            first = self._find(numbers, reading.first, 0)
            last = self._find(numbers, reading.last, first) if reading.last else len(order) - 1
            self.whole = last == len(order) - 1
            self.lead, order = order[:first], order[first:last + 1]
        else:
            self.lead = []
        # What was said before the first bar chosen still holds: those bars are read, not played.
        self.order = self.lead + order
        lengths = [score.bars[i].length for i in self.order]
        self.starts = [int(x) for x in np.concatenate([[0], np.cumsum(lengths)])]
        self.start, self.end = self.starts[len(self.lead)], self.starts[-1]

    @staticmethod
    def _find(numbers, wanted, start):
        if wanted is None:
            return 0
        found = next((k for k in range(start, len(numbers)) if numbers[k] == str(wanted)), None)
        if found is None:
            raise ScoreError(f"there is no bar {wanted}" + (" after the first one" if start else ""))
        return found

    def items(self, table):
        """(tick, item) of a table of the part: events or directions."""
        for at, i in zip(self.starts, self.order):
            for item in table[i]:
                yield at + item.at, item

    def bars(self):
        return ((at, self.score.bars[i]) for at, i in zip(self.starts, self.order))


def _tempo_signs(flow):
    """What is written about the tempo in any part, by tick: {tick: words}, {tick: (quarter notes a minute, is it printed?)}, {tick: ratio}, {tick: end of its
    dashes}, and the fermatas [(start, end)]."""
    words, marks, relations, dashes, fermatas = {}, {}, {}, {}, []
    for part in flow.score.parts:
        begun, before = {}, None
        for at, d in flow.items(part.directions):
            if d.kind in ("tempo", "playback tempo"):
                shown = d.kind == "tempo"
                if at not in marks or shown and not marks[at][1]:
                    marks[at] = min(tempi.FASTEST, max(tempi.SLOWEST, d.value)), shown
            elif d.kind == "words":
                said = plain(d.value)
                if said not in words.setdefault(at, []):
                    words[at].append(said)
            elif d.kind == "relation":
                relations.setdefault(at, d.value)
            elif d.kind == "dashes":
                way, number = d.value
                if way == "start":
                    # They continue the words written just before them.
                    begun[number] = at if before and before[1].kind == "words" and before[0] == at else None
                elif way == "stop" and begun.get(number) is not None:
                    dashes.setdefault(begun.pop(number), at)
            before = at, d
        fermatas += [(at, at + e.length) for at, e in flow.items(part.events) if "fermata" in e.marks and e.length]
    return {at: " ".join(them) for at, them in words.items()}, marks, relations, dashes, fermatas


def tempo(flow, reading):
    """`Time` of the whole score, and a sentence about it. Every part is read: a sign is often written over the first staff only."""
    words, marks, relations, dashes, fermatas = _tempo_signs(flow)
    bars = list(flow.bars())
    starts = [at for at, _ in bars]

    def bar_at(tick):
        return bars[max(0, bisect_right(starts, tick) - 1)][1]
    said, known = {}, False
    for at in sorted(set(words) | set(marks) | set(relations)):
        found = tempi.understand(words.get(at, ""), bar_at(at).beat / QUARTER, not known and at not in marks)
        if found.kind or at in marks or at in relations:
            said[at] = found
            known = known or at in marks or found.kind in ("mark", "set")
    # A bar played again has the tempo of the first time, whatever came in between, and "piu mosso" does not add up.
    visits = {}
    for k, (at, i) in enumerate(zip(starts, flow.order)):
        visits.setdefault(i, at)
        if k and i <= flow.order[k - 1]:
            said.setdefault(at, tempi.Said("again"))

    def first_time(tick):
        k = bisect_right(starts, tick) - 1
        return tick - starts[k] + visits[flow.order[k]]
    changes = sorted(said)
    usual = first = tempi.MIDDLE
    line, bending, story, movement = Line(usual), False, [(0, usual, "")], 0
    for k, at in enumerate(changes):
        what, after = said[at], changes[k + 1] if k + 1 < len(changes) else flow.end
        mark, printed = marks.get(at, (None, False))
        if mark is None and what.kind == "mark":
            mark, printed = what.value, True
        # A new movement has its own first tempo.
        opens = max((start for (start, _), (_, last) in zip(bars[1:], bars) if last.final and start <= at), default=0)
        new = opens > movement or len(story) == 1
        if what.kind == "bend" and (mark is None or abs(mark / line(at) - 1) < 0.03):
            end = flow.end if what.until_end else dashes.get(at) or (after if what.long else at + 2 * bar_at(at).nominal)
            end = min(end, flow.end, after)
            now = line(at)
            line.ramp(at, end, now, now * what.value if bending else usual * what.value)
            bending = True
            if end < after:
                line.step(end, usual)
                bending = False
            continue
        if mark is not None:
            line.step(at, mark)
            # Programs write a ritardando as a run of playback tempos: the usual tempo is still the one before.
            if what.kind == "bend" or bending and not printed and not what.kind:
                bending = True
                continue
            usual, why = mark, "written" if printed else "set for playback"
        elif what.kind == "again" or first_time(at) < at and (at in relations or what.kind in ("scale", "same")):
            value = [x for x in story if x[0] <= first_time(at)][-1][1]
            if value == usual and not bending:
                continue
            usual, why = value, "as the first time"
        elif at in relations:
            usual, why = usual * relations[at], "from the relation of two notes"
        elif what.kind == "set":
            # Slow music is counted in short beats: an adagio in 6/8 or 2/2 is not in dotted quarters or halves.
            beat = bar_at(at).beat
            usual, why = what.value * (min(beat, QUARTER) if what.value < 90 else beat) / QUARTER, f'from "{words[at]}"'
        elif what.kind == "scale":
            usual, why = usual * what.value, f'from "{words[at]}"'
        elif what.kind == "same":
            usual, why = usual * bar_at(at).beat / bar_at(max(0, at - 1)).beat, f'from "{words[at]}"'
        elif what.kind == "first":
            usual, why, new = first, f'from "{words[at]}"', False
        else:
            why = f'from "{words[at]}"'
        usual, bending = min(tempi.FASTEST, max(tempi.SLOWEST, usual)), False
        line.step(at, usual)
        if new:
            first, movement = usual, opens
        story.append((at, usual, why))
    edges = np.unique(np.concatenate([np.arange(0, flow.end + CELL, CELL), changes, *fermatas]).astype(np.int64))
    middles = (edges[1:] + edges[:-1]) / 2
    pace = 60.0 / QUARTER / np.array([line(m) for m in middles]) / reading.pace        # s per tick
    held = np.zeros(len(middles), bool)
    for on, off in fermatas:
        # Only the end of a long note waits.
        held |= (middles > max(on, off - 2 * QUARTER)) & (middles < off)
    pace[held] *= 1.8
    last = bars[-1][1]
    if flow.whole and reading.expression > 0:
        span = min(last.nominal, flow.end - flow.start)
        near = (middles > flow.end - span) & ~held
        if not any(at > flow.end - 2 * last.nominal for at in changes) and not held.any():
            pace[near] *= 1 + 0.3 * reading.expression * ((middles[near] - flow.end + span) / span) ** 2
    told = _tell(story, flow, sum(w.kind == "bend" for at, w in said.items() if at >= flow.start), reading.pace)
    return Time(edges, np.concatenate([[0.0], np.cumsum(np.diff(edges) * pace)])), told


def _tell(story, flow, bends, pace):
    """What the person should know of the tempo, from [(tick, quarter notes a minute, reason)]."""
    _, value, why = [x for x in story if x[0] <= flow.start][-1]
    later = [x for before, x in zip(story, story[1:]) if x[0] > flow.start and round(x[1]) != round(before[1])]
    out = [f"tempo: {value:.0f} quarter notes a minute" + (f", {why}" if why else ", as the score does not say" + (" at the start" if later else ""))]
    if later:
        shown = [f"{v:.0f} in bar {flow.score.bars[flow.order[bisect_right(flow.starts, at) - 1]].number}" for at, v, _ in later[:4]]
        out.append("then " + ", ".join(shown) + (f" and {len(later) - 4} more change{'s' * (len(later) > 5)}" if len(later) > 4 else ""))
    if bends:
        out.append(f"{bends} rit. or accel.")
    if pace != 1:
        out.append(f"all played at {100 * pace:.0f} %")
    return ", ".join(out)


def tempo_of(score, reading=Reading()):
    """A sentence about the tempo of a score."""
    return tempo(Flow(score, reading), reading)[1]


def loudness(flow, part, staff):
    """(dynamic at a tick, {tick: dynamic at the start of the notes that begin there}) for one staff."""
    found = {}
    for at, d in flow.items(part.directions):
        if d.kind in ("dynamic", "wedge", "words"):
            found.setdefault(at, []).append(d)
    steps, hits, wedges, said, open_ = {}, {}, [], {}, {}
    for at in sorted(found):
        mine = [d for d in found[at] if d.staff in (None, staff)]
        dynamics = [d for d in mine if d.kind == "dynamic"] or [d for d in found[at] if d.kind == "dynamic"]
        names = [d.value for d in dynamics]
        for d in mine or found[at]:
            if d.kind == "wedge":
                kind, number = d.value
                if kind in ("crescendo", "diminuendo"):
                    open_[number] = at, 1 if kind == "crescendo" else -1
                elif kind == "stop" and number in open_:
                    start, way = open_.pop(number)
                    if at > start:
                        wedges.append((start, at, way))
            elif d.kind == "words":
                words = plain(d.value)
                names += [w for w in words.split() if w in DYNAMICS and len(words.split()) < 4 and "piu" not in words]
                if LOUDER.search(words) or SOFTER.search(words):
                    said[at] = 1 if LOUDER.search(words) else -1
                elif "mezza voce" in words or "sotto voce" in words:
                    steps[at] = DYNAMICS["p"]
                elif words.startswith("piu ") and words[4:] in ("f", "p", "forte", "piano"):
                    steps[at] = "+" if words[4] == "f" else "-"
        for name in names:
            if name in DYNAMICS:
                steps[at] = DYNAMICS[name]
            elif name in ("fp", "ffp", "sfp", "sfpp", "sfzp"):
                hits[at], steps[at] = DYNAMICS["f"] + 0.4, DYNAMICS["pp" if name.endswith("pp") else "p"]
            elif name in ACCENTED:
                hits[at] = None                          # louder than what is around it
    events = sorted([(at, 0, "step", v) for at, v in steps.items()] + [(a, 1, "wedge", (b, w)) for a, b, w in wedges]
                    + [(at, 2, "said", w) for at, w in said.items()], key=lambda e: e[:2])
    line = Line(USUAL)
    times = sorted(steps)
    limit = 4 * max((b.nominal for b in flow.score.bars[:1]), default=4 * QUARTER)
    for k, (at, _, kind, value) in enumerate(events):
        now = line(at)
        if kind == "step":
            value = now + 0.75 if value == "+" else now - 0.75 if value == "-" else value
            line.step(at, min(TOP, max(0.0, value)))
            continue
        way = value[1] if kind == "wedge" else value
        if kind == "said" and any(a <= at < b for a, b, _ in wedges):
            continue
        after = next((t for t in times if t > at), None)
        if kind == "wedge":
            end = value[0]
            near = after is not None and after <= end + QUARTER
        else:
            others = [e[0] for e in events[k + 1:] if e[0] > at]
            end = min([at + limit, flow.end, *others[:1]])
            near = after is not None and after <= end
        target = now + STEP * way
        if near and isinstance(steps[after], (int, float)) and (steps[after] - now) * way > 0:
            target = steps[after]
        line.ramp(at, end, now, min(TOP, max(0.0, target)))
    for at, value in hits.items():
        hits[at] = value or min(TOP, line(at) + 1.3)
    return line, hits


@dataclass
class _Note:
    """A note while the part is being read."""
    on: int
    off: int
    pitch: int
    voice: str
    marks: dict
    tick: int = 0                # where it is written; a grace note sounds earlier
    joined: bool = False         # slurred to the next one
    under: bool = False          # a slur, which may end here
    place: float | None = None   # 0 to 1 along the slur, the innermost one
    grace: bool = False


class _Staff:
    """Notes of a staff, tied and slurred, with the grace notes in their place. All its voices."""

    def __init__(self, flow, time, part, staff):
        self.flow, self.time, self.notes, self.rests = flow, time, [], []
        self.shared = part.staves == 1       # one line for several players: they join on a lone note. The hands of a pianist do not
        events = sorted(((at, k, e) for k, (at, e) in enumerate(flow.items(part.events)) if e.staff == staff), key=lambda x: x[:2])
        spans, sounding, graces, mine = self._slurs(part, staff), {}, {}, {}
        for at, _, e in events:
            if e.voice in graces and graces[e.voice][0] < at:    # their main note is on another staff
                then, waiting = graces.pop(e.voice)
                self._grace(waiting, mine.setdefault(e.voice, []), then, then + QUARTER // 2)
            if not e.pitches:
                self.rests.append((at, at + e.length, e.voice))
                continue
            if e.grace:
                graces.setdefault(e.voice, (at, []))[1].append(e)
                continue
            before = mine.setdefault(e.voice, [])
            on, off = at, at + max(1, e.length)
            _, waiting = graces.pop(e.voice, (at, []))
            if waiting:
                on = self._grace(waiting, before, at, off)
            for p in e.pitches:
                held = sounding.get((e.voice, p.midi)) or (p.tied and next((n for (_, m), n in sounding.items() if m == p.midi), None))
                if p.tied and held and abs(held.off - at) <= 2:
                    held.off = off
                    held.marks |= {k: v for k, v in e.marks.items() if k in ("slide", "breath-mark", "caesura", "falloff", "doit")}
                else:
                    held = _Note(on, off, p.midi, e.voice, dict(e.marks), tick=at)
                    before.append(held)
                sounding[e.voice, p.midi] = held
        for voice, (then, waiting) in graces.items():
            self._grace(waiting, mine.setdefault(voice, []), then, then + QUARTER // 2)
        for voice, notes in mine.items():
            self._slur(notes, [s for s in spans if s[2] == voice])
            self.notes += notes
        self.voices = sorted(mine, key=lambda v: (len(v), v))

    def _slurs(self, part, staff):
        """[(first tick, last tick, voice, whether it starts on a grace note)] of the slurs that are closed."""
        out, open_ = [], {}
        events = [(at, 0 if e.grace else 1, k, e) for k, (at, e) in enumerate(self.flow.items(part.events)) if e.slurs]
        for at, _, _, e in sorted(events, key=lambda x: x[:3]):
            for kind, number in sorted(e.slurs, reverse=True):                 # "stop" first
                if kind == "stop" and number in open_:
                    start, voice, where, grace = open_.pop(number)
                    if where == staff and (at > start or grace):
                        out.append((start, at, voice, grace))
                elif kind == "start":
                    open_[number] = at, e.voice, e.staff, e.grace
        return sorted(out)

    def _grace(self, waiting, before, at, off):
        """Puts grace notes before the beat, or on it for a single one that is not crossed out. Returns where the main note starts."""
        main = off - at
        if len(waiting) == 1 and not waiting[0].marks.get("slash") and waiting[0].length >= QUARTER // 2 and main > QUARTER // 2:
            size = min(waiting[0].length, main // 2)
            first, on = at, at + size
        else:
            previous = max((n.on for n in before), default=None)
            room = self.time(at) - self.time(previous) if previous is not None else np.inf
            each = min(GRACE, 0.5 * room / len(waiting))
            if at <= self.flow.start or each < SHORTEST:         # nothing to take the time from: on the beat
                size = max(1, min(self.time.later(at, GRACE) - at, main // (2 * len(waiting))))
                first, on = at, at + size * len(waiting)
            else:
                size = max(1, (at - self.time.later(at, -each * len(waiting))) // len(waiting))
                first, on = at - size * len(waiting), at
                for n in before:
                    if n.off > first and n.on < first:
                        n.off = first
        for k, e in enumerate(waiting):
            start = first + k * size
            before += [_Note(start, start + size, p.midi, e.voice, {m: v for m, v in e.marks.items() if m != "slash"}, tick=at, grace=True) for p in e.pitches]
        return on

    @staticmethod
    def _slur(notes, spans):
        for start, end, _, grace in spans:                       # the later one, inside the other, says how it grows
            held = [n for n in notes if start <= n.tick <= end and (grace or not n.grace or n.tick > start)]
            onsets = sorted({n.on for n in held})
            if len(onsets) < 2:
                continue
            for n in held:
                at = onsets.index(n.on)
                n.under, n.joined, n.place = True, n.joined or at < len(onsets) - 1, at / (len(onsets) - 1)

    def players(self):
        """How many it takes to play it: the most notes heard at once."""
        moves = sorted([(n.on, 1) for n in self.notes if not n.grace] + [(max(n.on + 1, n.off - 2), -1) for n in self.notes if not n.grace])
        return min(WIDEST, max([1, *itertools.accumulate(way for _, way in moves)]))


class _Covered:
    """The voices that rest at a tick. Asked in order of time."""

    def __init__(self, spans):
        self.spans, self.now = sorted(spans, reverse=True), []

    def at(self, tick):
        while self.spans and self.spans[-1][0] <= tick:
            self.now.append(self.spans.pop())
        self.now = [x for x in self.now if x[1] > tick]
        return {v for _, _, v in self.now}


def divide(staff, count, words=()):
    """([notes of each player], how many notes are left out). A chord goes from the first player down. When there are fewer notes than players, all play,
    unless another voice has a rest, or the score says "1." or "solo". words: [(tick, text)] of the staff."""
    out, held, lost, first_only, words = [[] for _ in range(count)], [None] * count, 0, None, list(words)
    ordered = sorted(staff.notes, key=lambda n: (n.on, -n.pitch, staff.voices.index(n.voice)))
    onsets = sorted({n.on for n in ordered})
    rests = _Covered([(a, b, v) for a, b, v in staff.rests if v in staff.voices])
    for on, group in itertools.groupby(ordered, key=lambda n: n.on):
        group = list(group)
        while words and words[0][0] <= max(on, max(n.tick for n in group)):
            said = words.pop(0)[1]
            first_only = 0 if ALONE.search(said) else 1 if said in ("2", "ii", "2nd", "2e") and count > 1 else None if TOGETHER.search(said) else first_only
        free = [k for k in range(count) if held[k] is None or held[k][0].off <= on + 2]
        while len(free) < len(group):                    # those who double another player leave them
            double = next((k for k in reversed(range(count)) if k not in free and held[k][1]), None)
            if double is None:
                break
            out[double][-1] = replace(held[double][0], off=on, joined=False)
            free = sorted([*free, double])
        lost += max(0, len(group) - len(free))
        group = group[:len(free)]
        end = max((n.off for n in group), default=on)
        resting = bool(rests.at(on) - {n.voice for n in group})
        later = bisect_right(onsets, on)
        if group and staff.shared and len(free) == count > len(group) and first_only is None and not resting and not (later < len(onsets) and onsets[later] < end - 2):
            taken = [(k, group[k * len(group) // count], True) for k in range(count)]
        elif first_only is not None and len(group) == 1 and first_only in free:
            taken = [(first_only, group[0], False)]
        else:
            def cost(way):
                far = sum(abs(n.pitch - held[k][0].pitch) if held[k] else 0.0 for k, n in zip(way, group)) + 0.01 * sum(way)
                return far + (24 * sum(abs(k - staff.voices.index(n.voice)) for k, n in zip(way, group)) if len(staff.voices) == count else 0)
            way = min(itertools.combinations(free, len(group)), key=cost)
            taken = [(k, n, False) for k, n in zip(way, group)]
        for k, n, shared in taken:
            held[k] = n, shared
            out[k].append(n)
    for k, notes in enumerate(out):                      # one note at a time
        out[k] = [replace(a, off=b.on) if b is not None and a.off > b.on else a for a, b in zip(notes, [*notes[1:], None])]
    return out, lost


@dataclass(frozen=True)
class Desk:
    """One player of the score: a staff, or a share of it. What the list of the editor shows."""
    number: int                  # from 1
    staff: object                # `musicxml.Staff`
    rank: int                    # from 0, inside the staff
    of: int                      # players on this staff
    notes: int
    lowest: int
    highest: int

    @property
    def name(self):
        return f"{self.staff.name}, player {self.rank + 1}" if self.of > 1 else self.staff.name


def _words(flow, part, staff):
    return [(at, plain(d.value)) for at, d in flow.items(part.directions) if d.kind == "words" and d.staff in (None, staff)]


def desks(score):
    """[`Desk`] of the whole score, from top to bottom."""
    flow, out = Flow(score, Reading()), []
    time = tempo(flow, Reading())[0]
    for s in score.staves:
        read = _Staff(flow, time, s.part, s.staff)
        count = read.players()
        for rank, notes in enumerate(divide(read, count, _words(flow, s.part, s.staff))[0]):
            if notes:
                pitches = [n.pitch for n in notes]
                out.append(Desk(len(out) + 1, s, rank, count, len(notes), min(pitches), max(pitches)))
    return out


def _manners(flow, part, staff):
    """[(tick, {mute, said of it, stopped, flutter, short})], from the words of the staff and its hints for playback."""
    state = {"mute": "", "other": "", "stopped": False, "flutter": False, "short": ""}
    out, told = [(-1, dict(state))], False
    found = [(at, d) for at, d in flow.items(part.directions) if d.kind in ("words", "mute") and d.staff in (None, staff)]
    for at, d in sorted(found, key=lambda x: (x[0], x[1].kind == "words")):
        new = {}
        if d.kind == "mute":
            if not told and d.value in PLAYBACK:         # words win over the hints
                name = PLAYBACK[d.value]
                new = {"stopped": name == "stopped", "mute": "" if name == "stopped" else name, "other": ""}
        else:
            w = plain(d.value)
            kind = next((name for sign, name in KINDS if sign.search(w)), None)
            if BARE.search(w):
                new, told = {"mute": "", "other": "", "stopped": False}, True
            elif STOPPED.search(w):
                new, told = {"stopped": True, "mute": "", "other": ""}, True
            elif kind and not (kind == "straight" and "sord" not in w and "mute" not in w and w != "seche"):
                other = OTHERS.search(w)
                new, told = {"mute": kind, "other": other[0] if other else "", "stopped": False}, True
            elif re.search(rf"\b{_MUTE}", w):
                new, told = {"mute": "straight", "other": "", "stopped": False}, True
            if FLUTTER.search(w):
                new["flutter"] = True
            if re.search(r"\bstacc", w):
                new["short"] = "staccato"
            elif re.search(r"\b(legato|legatissimo|slurred)\b", w):
                new["short"] = "" if "non legato" in w else "legato"
            elif re.search(r"\b(ten|tenuto|sostenuto|sost)\b", w):
                new["short"] = "tenuto"
            if ORDINARY.search(w):
                new |= {"flutter": False, "short": ""}
        if new:
            state.update(new)
            out.append((at, dict(state)))
    return out


def _swing(flow):
    """`Line` of the share of a quarter note that the first of two eighths takes. Any part can ask for it."""
    line, found = Line(0.5), {}
    for part in flow.score.parts:
        for at, d in flow.items(part.directions):
            if d.kind == "swing":
                found[at] = d.value
            elif d.kind == "words":
                w = plain(d.value)
                if len(w) <= tempi.LONGEST and (SWING.search(w) or STRAIGHT.search(w)) and at not in found:
                    found[at] = 0.5 if STRAIGHT.search(w) else SWUNG
    for at in sorted(found):
        line.step(at, found[at])
    return line


@dataclass
class Played:
    """What the musicians get."""
    parts: dict                  # MIDI channel, from 1, in the order of the desks -> `Part`, in s
    moved: dict = field(default_factory=dict)        # channel -> semitones
    remarks: list = field(default_factory=list)      # what was seen and is not played as written
    tempo: str = ""              # what was understood, for the person


def interpret(score, chosen, instruments, reading=Reading(), lead=0.0):
    """`Played` for some `Desk`s of a score. instruments: the `Instrument` of each. lead: s before the first bar."""
    flow = Flow(score, reading)
    time, told = tempo(flow, reading)
    swing, out, remarks, staves = _swing(flow), Played({}, tempo=told), Counter(), {}
    bars = list(flow.bars())
    starts = [at for at, _ in bars]
    origin = time(flow.start) - lead

    def when(tick, of=None):
        """Seconds, once swung. of: tick of the note that a grace note goes with."""
        near = tick if of is None else of
        share = swing(near)
        if share > 0.5:
            at, bar = bars[max(0, bisect_right(starts, near) - 1)]
            if bar.beat % QUARTER == 0 and abs((near - at) % QUARTER - QUARTER // 2) <= 2:
                tick += (share - 0.5) * QUARTER
        return time(tick) - origin

    for channel, (desk, instrument) in enumerate(zip(chosen, instruments), 1):
        s = desk.staff
        key = s.part.id, s.staff
        if key not in staves:
            read = _Staff(flow, time, s.part, s.staff)
            words = _words(flow, s.part, s.staff)
            lines, lost = divide(read, desk.of, words)
            staves[key] = lines, loudness(flow, s.part, s.staff), _manners(flow, s.part, s.staff), words, any({"stopped", "open"} & n.marks.keys() for n in read.notes)
            if lost:
                remarks[f"{lost} note{'s' * (lost > 1)} of chords of more than {desk.of}"] += 1
        lines, (line, hits), manners, words, plus = staves[key]
        mine = [n for n in lines[desk.rank] if flow.start <= n.on < flow.end or (n.on < flow.start < n.off and n.grace)]
        if not mine:
            out.parts[channel] = Part([])
            continue
        move = reading.transpose
        if move is None:
            move = _octaves([n.pitch for n in mine], instrument.lowest, instrument.highest)
        if move:
            out.moved[channel] = move
        times, said = [at for at, _ in manners], {}
        for at, w in words:
            for sign, name in SAID:
                if len(w) < 30 and sign.search(w):
                    said.setdefault(at, name)
        middle, notes, curve = np.mean([n.pitch for n in mine]), [], []
        for k, n in enumerate(mine):
            after = mine[k + 1] if k + 1 < len(mine) else None
            manner = manners[bisect_right(times, n.tick) - 1][1]
            bar = bars[max(0, bisect_right(starts, n.on) - 1)]
            marks = dict(n.marks)
            if n.tick in said and not n.grace:
                marks.setdefault(said[n.tick], True)
            start = max(0.0, when(n.on, n.tick if n.grace else None))
            stop = max(start + SHORTEST, when(n.off, n.tick if n.grace else None))
            if after is not None:
                stop = max(start + 0.01, min(stop, when(after.on, after.tick if after.grace else None)))
            level = _level(n, line, hits, bar, middle, reading.expression)
            how = _articulation(n, after, marks, manner)
            bell = _bell(marks, manner, plus, instrument, remarks)
            notes += _sounds(replace(n, marks=marks), after, start, stop, level, how, bell, manner, move)
            curve.append((notes[-1], start, stop, level + ARTICULATIONS[how].layers, _swell(n, line, hits, time, origin, level, start, stop)))
            for name in IGNORED.keys() & marks.keys():
                remarks[IGNORED[name]] += 1
        out.parts[channel] = Part(notes, _breath(curve))
    out.remarks = sorted(remarks)
    if not any(p.notes for p in out.parts.values()):
        raise ScoreError("there is no note to play in these bars")
    return out


def _octaves(pitches, lowest, highest):
    """Semitones, whole octaves, for a line that is mostly out of reach; 0 for the others, whose few notes out of reach are refused and named."""
    pitches = np.array(pitches)
    outside = {12 * k: int(np.sum((pitches + 12 * k < lowest) | (pitches + 12 * k > highest))) for k in range(-4, 5)}
    return min(outside, key=lambda k: (outside[k], abs(k), k)) if outside[0] > len(pitches) / 2 else 0


def _level(n, line, hits, bar, middle, much):
    """The dynamic of a note: what is written, then the bar, the slur, the height of the note."""
    at, bar = bar
    level = hits.get(n.on, line(n.on)) - 0.35 * n.grace
    level += much * (0.2 if n.on == at else 0.08 if (n.on - at) % bar.beat == 0 else -0.08)
    if n.place is not None:
        level += much * (0.4 * np.sin(np.pi * n.place) - 0.15 - 0.15 * (not n.joined))
    level += much * min(0.3, max(-0.3, 0.02 * (n.pitch - middle)))
    level += 0.6 * ("accent" in n.marks and n.under) + 0.5 * ("strong-accent" in n.marks) + 0.15 * ("tenuto" in n.marks)
    return float(min(TOP, max(0.0, level)))


def _articulation(n, after, marks, manner):
    """Name of an articulation of the player. A slur covers the notes that touch; the same note again is tongued, softly."""
    touches = after is not None and after.on <= n.off + 2
    if "slide" in marks and touches and after.pitch != n.pitch:
        return "glissando"
    short = marks.keys() & {"staccatissimo", "staccato", "spiccato", "detached-legato"}
    if n.joined and touches and not short:
        return "legato" if after.pitch != n.pitch else "tenuto"
    if n.under and short:
        return "tenuto"                                  # shortened by `_sounds`
    if marks.keys() & {"strong-accent", "accent"} and not short:
        return "accent"
    if short & {"staccatissimo", "spiccato"}:
        return "staccatissimo"
    if "detached-legato" in short or "tenuto" in marks:
        return "tenuto"
    if short:
        return "staccato"
    if manner["short"] == "legato":
        return "legato" if touches and after.pitch != n.pitch else "tenuto"
    return manner["short"] or "normal"


def _bell(marks, manner, plus, instrument, remarks):
    """{mute, opening, stopped} of a note on this instrument. plus: + and o are written somewhere on this staff."""
    closed, open_, half = "stopped" in marks, "open" in marks or "open-string" in marks, "half-muted" in marks
    if "harmon-mute" in marks:
        closed, half, open_ = marks["harmon-mute"] == "yes", marks["harmon-mute"] == "half", marks["harmon-mute"] == "no"
    mute, stopped = manner["mute"], manner["stopped"]
    if marks.get("mute") in PLAYBACK and not mute and not stopped:
        mute = PLAYBACK[marks["mute"]]
        mute, stopped = ("", True) if mute == "stopped" else (mute, False)
    if instrument.kind == "horn":
        if (closed or stopped) and not open_:
            return {"stopped": True}
    elif stopped and not mute:
        remarks["stopped notes (played with the straight mute)"] += 1
        mute = "straight"
    elif "plunger" in instrument.mutes and (mute == "plunger" or plus and (closed or open_ or half) and mute != "harmon"):
        opening = (0.0, 1.0) if closed and open_ else 0.0 if closed else 1.0 if open_ else 0.5
        return {"mute": "plunger", "opening": opening}
    if mute == "harmon" and (closed or open_ or half):
        remarks["+ and o on a harmon mute"] += 1
    if not mute:
        return {}
    if mute not in instrument.mutes:
        other = next((m for m in ("cup", "straight") if m in instrument.mutes and m != mute), "")
        remarks[f"{manner['other'] or mute} mute" + (f" (played with the {other} mute)" if other else "")] += 1
        return {"mute": other} if other else {}
    if manner["other"]:
        remarks[f"{manner['other']} (played with the cup mute)"] += 1
    return {"mute": mute}


def _sounds(n, after, start, stop, level, how, bell, manner, move):
    """The `Note`s of a written note: one, or those of an ornament or of a measured tremolo."""
    marks, length = n.marks, stop - start
    short = marks.keys() & {"staccatissimo", "staccato", "spiccato"}
    if how == "tenuto" and short:                        # under a slur: soft tongue, a little air between the notes
        length *= 0.7
    elif how == "tenuto" and ("detached-legato" in marks or n.joined):
        length *= 0.9
    elif how == "accent" and "strong-accent" in marks:
        length *= 0.85
    if marks.keys() & {"breath-mark", "caesura"} and stop - start > 0.15:
        length = min(length, stop - start - min(0.25 * (stop - start), 0.15))
    more = {EFFECTS[name][0]: EFFECTS[name][1] for name in EFFECTS if name in marks}
    if "leave" in more and how in ("legato", "glissando"):
        how = "normal"
    one = Note(start, length, n.pitch + move, level, how, flutter=float(manner["flutter"] and not n.grace), **bell, **more)
    if "tremolo" in marks:
        return _tremolo(one, marks["tremolo"], n)
    turns = _ornament(marks, length)
    if len(turns) == 1:
        return [one]
    out = []
    for k, ((at, step), end) in enumerate(zip(turns, [t for t, _ in turns[1:]] + [length])):
        last = k == len(turns) - 1
        out.append(replace(one, start=start + at, duration=end - at, pitch=one.pitch + step, articulation=how if last else "legato",
                           approach=one.approach if k == 0 else 0.0, leave=one.leave if last else 0.0))
    return out


def _tremolo(one, mark, n):
    """Strokes across the stem are repeated notes; when these are too fast for the tongue, it flutters."""
    how, count = mark
    if how == "unmeasured":
        return [replace(one, flutter=1.0)]
    if how != "single" or count < 1:
        return [one]
    if one.flutter:
        return [one]
    written = n.off - n.on
    beams = {QUARTER // 2: 1, QUARTER // 4: 2, QUARTER // 8: 3}.get(written, 0)
    times = round(written * 2 ** (count + beams) / QUARTER)
    if times < 2:
        return [one]
    each = one.duration / times
    if each < REPEAT:
        return [replace(one, flutter=1.0)]
    return [replace(one, start=one.start + k * each, duration=each, articulation="normal" if one.articulation in ("legato", "tenuto") else one.articulation, approach=0.0, leave=0.0)
            for k in range(times)]


def _ornament(marks, length):
    """[(s from the start, semitones)]: the notes that make a trill, a mordent or a turn. The first starts at 0."""
    if "trill-mark" in marks or "trill" in marks:
        up = marks["trill"]["up"]
        count = max(1, int(length / (2 * TRILL)))
        return [(k * length / (2 * count + 1), up * (k % 2)) for k in range(2 * count + 1)] if length > 3 * SHORTEST else [(0.0, 0)]
    name = next((m for m in ("mordent", "inverted mordent", "turn", "inverted turn", "delayed turn", "delayed inverted turn") if m in marks), None)
    if name is None:
        return [(0.0, 0)]
    up, down = marks[name]["up"], marks[name]["down"]
    way = {"mordent": (0, down, 0), "inverted mordent": (0, up, 0), "turn": (up, 0, down, 0), "inverted turn": (down, 0, up, 0)}[name.replace("delayed ", "")]
    if name.startswith("delayed"):
        way = 0, *way
    each = min(TRILL, 0.8 * length / len(way))
    if each < SHORTEST:
        return [(0.0, 0)]
    if not name.startswith("delayed"):
        return [(k * each, x) for k, x in enumerate(way)]
    begin = max(0.3 * length, length - (len(way) + 0.5) * each)
    return [(0.0, 0), *((begin + k * each, x) for k, x in enumerate(way[1:]))]


def _swell(n, line, hits, time, origin, level, start, stop):
    """[(s, dynamics added)] inside a note, under a hairpin or after a hit such as fp. Empty if it is even."""
    out = []
    ticks = np.linspace(n.on, max(n.on, n.off - 1), max(2, int((stop - start) / 0.05)))
    base = line(n.on)
    if n.on in hits:
        fall = min(0.0, base + 0.2 - level)
        t = np.linspace(start, stop, len(ticks))
        out = [(float(x), fall * min(1.0, max(0.0, (x - start - 0.06) / 0.3)) + line(tick) - base) for x, tick in zip(t, ticks)]
    else:
        values = [line(tick) - base for tick in ticks]
        if max(values) - min(values) > 0.05:
            out = [(float(x), v) for x, v in zip(np.linspace(start, stop, len(ticks)), values)]
    return out


def _breath(curve):
    """(times, dynamics) for the player, from [(last note, start, stop, dynamic, swell)]; None if every note is even. The breath changes between the notes."""
    if not any(swell for *_, swell in curve):
        return None
    times, layers = [], []
    for k, (note, start, _, level, swell) in enumerate(curve):
        if k:
            before = curve[k - 1]
            end = before[0].start + before[0].duration * ARTICULATIONS[before[0].articulation].length
            edge = start if before[0].articulation in ("legato", "glissando") or end >= start - 1e-3 else 0.5 * (end + start)
            times += [edge - 1e-3, edge]
            layers += [layers[-1], level]
        points = [(t, level + x) for t, x in swell if not times or t > times[-1]] or [(start, level)]
        times += [t for t, _ in points]
        layers += [x for _, x in points]
    return np.maximum.accumulate(times), np.clip(layers, 0.0, TOP + 0.3)
