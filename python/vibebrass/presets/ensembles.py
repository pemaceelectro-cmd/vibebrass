"""Ensemble presets: `.ensemble.json`. The musicians, their places, their room and their microphones."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..acoustics.microphone import Setup
from ..acoustics.scene import MATERIALS, ROOMS, Room
from ..performance.ensemble import CHANNELS, MOST_HUMAN, Ensemble, Musician
from ..performance.player import Style
from ..performance.stage import BELLS, LAYOUTS, seats
from .fields import Field, PresetError, check_fields, get

SPACES = {"small_room": "Small room", "chamber_hall": "Chamber hall", "concert_hall": "Concert hall", "church": "Church"}
_MATERIAL = dict(kind="choice", choices=tuple(MATERIALS), names=tuple(m.replace("_", " ").capitalize() for m in MATERIALS))
SPACE = Field(("room", "space"), "Start from", kind="choice", choices=tuple(ROOMS), names=tuple(SPACES[r] for r in ROOMS),
              help="Gives its size and its materials, which can then be changed.")
ROOM = (
    *(Field(("room", "size_m", i), text, "m", low, 150.0) for i, (text, low) in enumerate((("Width", 3.0), ("Length", 4.0), ("Height", 2.2)))),
    Field(("room", "walls"), "Walls", **_MATERIAL), Field(("room", "ceiling"), "Ceiling", **_MATERIAL), Field(("room", "floor"), "Floor", **_MATERIAL),
    Field(("room", "scattering"), "Scattering", "%", 0.0, 1.0, 100.0, help="Share of the sound that rough surfaces send everywhere."),
)
CONDUCTOR = (
    Field(("room", "conductor_m", 0), "From the left wall", "m", 0.3, 150.0),
    Field(("room", "conductor_m", 1), "From the stage wall", "m", 0.3, 150.0),
)
PLACES = (
    Field(("layout", "kind"), "Layout", kind="choice", choices=tuple(LAYOUTS), names=("Line", "Square", "Arc", "Two rows")),
    Field(("layout", "spacing_m"), "Between two players", "m", 0.8, 4.0),
)
TOGETHER = (
    Field(("playing", "unison"), "All in unison", kind="flag", help="Everyone plays the same part, octaves away where an instrument does not reach it."),
    Field(("playing", "human"), "Humanisation", low=0.0, high=MOST_HUMAN, help="How freely each musician plays, on their own, in unison or not. 0: exactly together. 1: usual. 3: the most."),
    Field(("playing", "seed"), "Seed", kind="whole", low=0, high=9999, help="The same number gives the same performance."),
)
MUSICIAN = (
    Field(("name",), "Name", kind="text"),
    Field(("instrument",), "Instrument", kind="text"),
    Field(("channel",), "Channel", kind="whole", low=1, high=CHANNELS, help="Musicians who share a channel play in unison."),
    Field(("level_db",), "Level", "dB", -40.0, 12.0),
)
STYLE = (
    Field(("style", "equal"), "Equal temperament", "%", 0.0, 1.0, 100.0, help="0 %: the pitch of the instrument, slightly out of tune as a real one. 50 %: a player who listens to the others."),
    Field(("style", "tuning"), "Tuning", "cents", -50.0, 50.0),
    Field(("style", "brightness"), "Brightness", "%", -1.0, 1.0, 100.0, help="-100 % is dark, 100 % brilliant."),
    Field(("style", "automatic_vibrato"), "Vibrato on long notes", kind="flag"),
    Field(("style", "vibrato_cents"), "Vibrato depth", "cents", 0.0, 60.0),
    Field(("style", "vibrato_hz"), "Vibrato rate", "Hz", 2.0, 9.0),
    Field(("style", "breath_noise"), "Breath noise", "%", 0.0, 4.0, 100.0, help="Of that of the instrument."),
    Field(("style", "valve_noise_db"), "Valves and slide", "dB", -40.0, 20.0, help="Added to the noise of the instrument."),
)


@dataclass(frozen=True)
class Seated:
    name: str
    kind: str                           # of `BELLS`
    channel: int
    level_db: float
    position: tuple                     # m in the room, of the bell
    yaw: float                          # degrees, of the bell, as a microphone: 0 faces the back of the stage


@dataclass(frozen=True)
class Scene:
    """What a plan shows."""
    room: Room
    conductor: tuple
    microphones: Setup
    players: tuple                      # `Seated`


def room_values(space):
    """The `room` block of a space, with the conductor at its usual place."""
    r = ROOMS[space]
    return dict(space=space, size_m=list(r.size), walls=r.walls, ceiling=r.ceiling, floor=r.floor, scattering=r.scattering,
                conductor_m=[round(r.width / 2, 2), round(max(0.3 * r.length, 2.4), 2)])


def _inside(at, room):
    """Whether a bell has its place in a room."""
    return all(0.2 < u < d - 0.2 for u, d in zip(at, room.size))


def fitted(space, layout, count, spacing):
    """(the `room` block of a space, m between two players) for so many of them: as asked if they have their places so. Otherwise they stand closer, 0.8 m apart at least,
    then the conductor moves towards the hall, to its middle at most. As asked too if nothing does: `build` then says who is outside."""
    values, room, height = room_values(space), ROOMS[space], max(b.height for b in BELLS.values())
    x, y = values["conductor_m"]
    for at in (y, *np.arange(y + 0.1, room.length / 2, 0.1)):
        for apart in (spacing, *np.arange(spacing - 0.05, 0.799, -0.05)):
            if all(_inside((x + s.x, at + s.y, height), room) for s in seats(layout, count, apart)):
                return {**values, "conductor_m": [x, round(float(at), 2)]}, round(float(apart), 2)
    return values, spacing


def new_musician(name, instrument, channel, **style):
    usual = Style(equal=0.5)
    return dict(name=name, instrument=instrument, channel=channel, level_db=0.0, style={f.path[1]: style.get(f.path[1], getattr(usual, f.path[1])) for f in STYLE})


def instruments_of(doc):
    """Ids of the instrument presets that an ensemble needs."""
    rows = get(doc, ("parameters", "musicians"), [])
    return sorted({str(row.get("instrument")) for row in rows if isinstance(row, dict)}) if isinstance(rows, list) else []


def microphones_of(doc):
    id_ = get(doc, ("references", "microphones"))
    if not isinstance(id_, str):
        raise PresetError("this ensemble has no microphones")
    return id_


def room_of(doc):
    p = doc["parameters"]["room"]
    return replace(ROOMS[p["space"]], **dict(zip(("width", "length", "height"), map(float, p["size_m"]), strict=True)),
                   **{k: p[k] for k in ("walls", "ceiling", "floor", "scattering")})


def build(doc, instruments, setup):
    """`Scene`. instruments: `Instrument` by id. setup: of the microphones."""
    try:
        return _build(doc, instruments, setup)
    except PresetError:
        raise
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise PresetError(f"this ensemble is not complete: {error}") from error
    except ValueError as error:
        raise PresetError(str(error)) from error


def _build(doc, instruments, setup):
    p = doc["parameters"]
    check_fields((SPACE, *ROOM, *CONDUCTOR, *PLACES, *TOGETHER), p)
    rows = p["musicians"]
    if not rows:
        raise PresetError("an ensemble has at least one musician")
    for row in rows:
        check_fields((*MUSICIAN, *STYLE), row)
    room, (x, y) = room_of(doc), p["room"]["conductor_m"]
    players = []
    for row, seat in zip(rows, seats(p["layout"]["kind"], len(rows), p["layout"]["spacing_m"])):
        kind = instruments[row["instrument"]].kind
        at = x + seat.x, y + seat.y, BELLS[kind].height
        if not _inside(at, room):
            raise PresetError(f"{row['name']} does not fit in the room: the place is at ({at[0]:.1f}, {at[1]:.1f}) m. Choose another layout or a larger room")
        players.append(Seated(row["name"], kind, int(row["channel"]), row["level_db"], at, 180.0 - seat.yaw - BELLS[kind].yaw))
    for mic in setup.microphones((x, y)):
        if not all(0.1 < u < d - 0.1 for u, d in zip(mic.position, room.size)):
            raise PresetError(f"the microphones do not fit in the room: {mic.name} is at ({', '.join(f'{u:.1f}' for u in mic.position)}) m")
    return Scene(room, (x, y), setup, tuple(players))


def ensemble(doc, ready):
    """The `Ensemble` that plays. ready: (instrument, calibration) by id."""
    p = doc["parameters"]
    musicians = [Musician(*ready[row["instrument"]], channel=int(row["channel"]), level_db=row["level_db"], style=Style(**{f.path[1]: row["style"][f.path[1]] for f in STYLE}))
                 for row in p["musicians"]]
    return Ensemble(musicians, p["layout"]["kind"], p["layout"]["spacing_m"], p["playing"]["human"], int(p["playing"]["seed"]), p["playing"]["unison"])
