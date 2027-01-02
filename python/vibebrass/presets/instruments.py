"""Instrument presets: `.instrument.json`. The bore, the lips and what is heard; the calibration is computed from them."""
from __future__ import annotations

from dataclasses import fields as members

from ..model.bore import Bore
from ..model.instrument import LAYERS, HornInstrument, Instrument, Lips, SlideInstrument, TubaInstrument
from ..model.mutes import NAMES as MUTE_NAMES
from ..model.mutes import Cup, Harmon, Plunger, Straight
from .fields import Field, PresetError, check_fields, get, put


def _mm(path, label, low, high, help=""):
    return Field(path, label, "mm", low, high, 1000.0, help=help)


BORE = (
    Field(("bore", "cup_volume_m3"), "Cup volume", "cm³", 0.3e-6, 40e-6, 1e6),
    _mm(("bore", "throat_radius_m"), "Throat radius", 1e-3, 6e-3),
    _mm(("bore", "throat_length_m"), "Throat length", 1e-3, 0.03, "Its narrowest part. With the cup it makes a resonance, which decides what the high notes are like."),
    _mm(("bore", "backbore_length_m"), "Backbore length", 0.02, 0.15),
    _mm(("bore", "entry_radius_m"), "Leadpipe, radius at the start", 2e-3, 0.015),
    _mm(("bore", "leadpipe_length_m"), "Leadpipe length", 0.05, 1.5),
    _mm(("bore", "tube_radius_m"), "Tube radius", 3e-3, 0.02),
    _mm(("bore", "tube_length_m"), "Tube length, tuning slide included", 0.3, 5.0),
    _mm(("bore", "bell_length_m"), "Bell length", 0.2, 4.0),
    _mm(("bore", "bell_radius_m"), "Bell radius", 0.03, 0.3),
    Field(("bore", "bell_flare"), "Bell flare", low=0.3, high=1.5, help="Small: the end opens abruptly."),
)
LIPS = (
    Field(("lips", "ratio_soft"), "Lip frequency, pp", "% of the note", 0.6, 0.95, 100.0, help="Lower: brighter."),
    Field(("lips", "ratio_loud"), "Lip frequency, ff", "% of the note", 0.6, 0.95, 100.0, help="Lower: brighter."),
    Field(("lips", "mass_kg_per_m2"), "Lip mass at B flat 3", "kg/m²", 0.5, 20.0),
    Field(("lips", "tension"), "Opening at rest", low=0.02, high=2.0, help="Against the displacement that the breath gives."),
    Field(("lips", "quality"), "Lip quality factor", low=3.0, high=40.0),
    _mm(("lips", "width_m"), "Lip width", 5e-3, 0.03),
    Field(("lips", "mass_slope"), "Lip mass against the pitch", low=0.5, high=2.0, help="1: as the wavelength. More: heavier for the low notes."),
    Field(("lips", "roundness_m"), "Lip roundness at B flat 3", "mm", 0.0, 2e-3, 1000.0, optional=True,
          help="A smaller opening is also narrower: soft notes get smoother and darker. 0: the opening is always as wide."),
)
PLAYING = (
    Field(("playing", "open_note"), "Fundamental of the open tube", kind="note", low=12, high=72),
    Field(("playing", "lowest"), "Lowest note", kind="note", low=12, high=108),
    Field(("playing", "highest"), "Highest note", kind="note", low=12, high=108),
    Field(("playing", "a4_hz"), "A4", "Hz", 400.0, 480.0),
    Field(("playing", "slide_use"), "Third slide", "%", 0.0, 1.0, 100.0,
          help="Share of the error of the fingerings 1+3 and 1+2+3 that the player corrects."),
    Field(("playing", "level_slope_db"), "Louder in the high notes", "dB per octave", -12.0, 12.0),
    *(Field(("playing", "levels_db", k), f"Level at 1 m, {name}", "dB", 50.0, 120.0) for k, name in enumerate(LAYERS)),
)
SOUND = (
    Field(("sound", "brassiness"), "Brassiness", "%", 0.0, 2.0, 100.0, help="How much the wave gets steeper in the tube. 100 % is that of air."),
    Field(("sound", "breath_noise"), "Breath noise", "%", 0.0, 0.5, 100.0),
    Field(("sound", "valve_noise_db"), "Valve noise at 1 m", "dB", 0.0, 80.0),
)
FIELDS = (("Bore", BORE), ("Lips", LIPS), ("Playing", PLAYING), ("Sound", SOUND))
SLIDE = (
    _mm(("slide", "slide_length_m"), "Tube given by the slide, all the way out", 0.5, 3.0, "Twice the travel."),
    Field(("slide", "first_valve"), "Thumb valve", "semitones", 0.0, 7.0, help="0: none."),
    Field(("slide", "second_valve"), "Second thumb valve", "semitones", 0.0, 7.0, help="0: none. With the first one down, both lengths add up."),
    Field(("slide", "slide_noise_db"), "Slide noise at 1 m", "dB", 0.0, 80.0),
)
HORN = (
    Field(("horn", "long_note"), "Fundamental of the F side", kind="note", low=12, high=72),
    _mm(("horn", "long_tube_m"), "Tube added by the F side", 0.2, 3.0),
    Field(("horn", "short_low"), "B flat side in the low notes, from", kind="note", low=12, high=108),
    Field(("horn", "short_high"), "to", kind="note", low=12, high=108),
    Field(("horn", "short_above"), "B flat side in the high notes, from", kind="note", low=12, high=108),
    Field(("horn", "stopped_lowest"), "Lowest stopped note", kind="note", low=12, high=108),
    Field(("horn", "stopped_highest"), "Highest stopped note", kind="note", low=12, high=108),
    Field(("horn", "stopped_db"), "Level of the stopped notes", "dB", -24.0, 6.0, help="Against the open ones."),
    Field(("horn", "stopped_brassiness"), "Brassiness of the stopped notes", "%", 0.0, 2.0, 100.0, optional=True,
          help="What makes them metallic. When it is not given, that of the open notes."),
)
HAND = (
    _mm(("hand", "hand_distance_m"), "Hand, distance from the open end", 0.03, 0.3),
    _mm(("hand", "hand_length_m"), "Hand, length", 0.03, 0.3),
    _mm(("hand", "hand_open_radius_m"), "Opening beside the hand, radius", 0.01, 0.1, "Of a circle of the same area."),
    _mm(("hand", "hand_stopped_radius_m"), "Leak of the stopped bell, radius", 5e-4, 0.01, "Larger: louder and duller."),
)
# Only in the presets of the second, third... instrument of a kind.
HARMONICS = ("Harmonics", tuple(Field(("playing", "harmonic_cents", k), f"Harmonic {k + 2}", "cents", -50.0, 50.0,
                                      help="Out of tune by so much on this instrument, besides what whole harmonics are.") for k in range(11)))
KINDS = {"valved": (Instrument, FIELDS), "slide": (SlideInstrument, (*FIELDS, ("Slide", SLIDE))),
         "horn": (HornInstrument, (*FIELDS, ("Horn", HORN), ("Hand", HAND))),
         "tuba": (TubaInstrument, FIELDS)}


def _mute(name, *more):
    label = name.capitalize()
    group = [Field(("mutes", name, "level_db"), f"{label}, level", "dB", -40.0, 12.0, help="Against the open instrument, in the middle of the range."),
             Field(("mutes", name, "level_slope_db"), f"{label}, louder in the high notes", "dB per octave", -24.0, 24.0)]
    for key, what, low, high in more:
        path = ("mutes", name, key)
        group.append(Field(path, f"{label}, {what}", "cm³", low, high, 1e6) if key.endswith("_m3") else
                     _mm(path, f"{label}, {what}", low, high) if key.endswith("_m") else Field(path, f"{label}, {what}", low=low, high=high))
    return tuple(group)


CONE = (("length_m", "length in the bell", 0.03, 1.0), ("inner_radius_m", "radius of the open end", 4e-3, 0.1), ("outer_radius_m", "radius of the shut end", 0.01, 0.4),
        ("gap_m", "gap left by the corks", 5e-4, 0.03))
RIM = (("cup_radius_m", "radius of the cup", 0.02, 0.4), ("cup_volume_m3", "volume of the cup", 1e-5, 0.02), ("rim_m", "width of the rim", 1e-3, 0.1))
MUTES = {
    "straight": (Straight, _mute("straight", *CONE)),
    "cup": (Cup, _mute("cup", *CONE, *RIM, ("cup_gap_m", "gap between the cup and the bell", 5e-4, 0.05))),
    "harmon": (Harmon, _mute("harmon", ("length_m", "length of the chamber", 0.03, 1.0), ("depth_m", "depth in the bell", 0.02, 0.5),
                             ("inner_radius_m", "radius of the entry", 4e-3, 0.1), ("chamber_radius_m", "radius of the chamber", 0.01, 0.3),
                             ("hole_radius_m", "radius of the hole", 2e-3, 0.05), ("hole_length_m", "length of the hole", 1e-3, 0.2))),
    "plunger": (Plunger, _mute("plunger", *RIM, ("closed_gap_m", "gap when closed", 5e-4, 0.05), ("open_gap_m", "gap when open", 0.02, 0.5),
                               ("absorption", "absorption", 0.0, 1.0)))}
assert tuple(MUTES) == MUTE_NAMES
# Instruments of VibeBrass that differ a little, for the players of an ensemble.
FAMILIES = (("trumpet_bb", "trumpet_bb_2", "trumpet_bb_3"), ("trombone_tenor", "trombone_tenor_2"), ("horn_double", "horn_double_2", "horn_double_3", "horn_double_4"))
UNITS = ("_kg_per_m2", "_m3", "_m", "_hz")


def another(id_, taken):
    """The instrument for one more player of `id_`: one of its family that few play. taken: ids of those that are played."""
    family = next((f for f in FAMILIES if id_ in f), (id_,))
    return min(family, key=list(taken).count)


def _plain(name):
    return next((name[:-len(u)] for u in UNITS if name.endswith(u)), name)


def _mutes(p):
    """[(name, class, fields)] of the mutes of a preset."""
    mutes = p.get("mutes", {})
    if not isinstance(mutes, dict) or (unknown := set(mutes) - set(MUTES)):
        raise PresetError(f"unknown mute: {', '.join(sorted(unknown))}" if isinstance(mutes, dict) else "the mutes must be given by name")
    return [(name, *MUTES[name]) for name in MUTES if name in mutes]


def _own_harmonics(p):
    return (HARMONICS,) if get(p, ("playing", "harmonic_cents")) is not None else ()


def fields(doc):
    """[(title, fields)] of the form."""
    p = doc["parameters"]
    return (*KINDS[p["kind"]][1], *_own_harmonics(p), *((f"{name.capitalize()} mute", group) for name, _, group in _mutes(p)))


def build(doc):
    """`Instrument`, not calibrated."""
    p = doc["parameters"]
    if p.get("kind") not in KINDS:
        raise PresetError(f"instruments of kind {p.get('kind')!r} are not supported by this version")
    make, groups = KINDS[p["kind"]]
    mutes = _mutes(p)
    for _, group in (*groups, *_own_harmonics(p), *(m[1:] for m in mutes)):
        check_fields(group, p)
    play, sound = p["playing"], p["sound"]
    if play["lowest"] > play["highest"]:
        raise PresetError("the lowest note is above the highest one")
    if any(b <= a for a, b in zip(play["levels_db"], play["levels_db"][1:])):
        raise PresetError("the levels must grow from pp to ff")

    def values(group):
        return {_plain(f.path[-1]): int(get(p, f.path)) if f.kind == "note" else float(get(p, f.path)) for f in group if get(p, f.path) is not None}

    def part(kind, group):
        return kind(**values(group))

    if p["kind"] == "slide" and p["slide"]["second_valve"] and not p["slide"]["first_valve"]:
        raise PresetError("a second thumb valve needs a first one")
    if p["kind"] == "horn" and p["horn"]["stopped_lowest"] > p["horn"]["stopped_highest"]:
        raise PresetError("the lowest stopped note is above the highest one")
    more = {name: value for _, group in groups[len(FIELDS):] for name, value in values(group).items()}
    made = make(doc["id"], doc["name"], part(Bore, BORE), part(Lips, LIPS), play["open_note"], play["lowest"], play["highest"],
                      play["a4_hz"], play["slide_use"], sound["brassiness"], tuple(play["levels_db"]), play["level_slope_db"],
                      sound["breath_noise"], sound["valve_noise_db"], mutes={name: part(kind, group) for name, kind, group in mutes},
                harmonic_cents=tuple(map(float, play.get("harmonic_cents", ()))), **more)
    try:
        made.ways
    except ValueError as error:
        raise PresetError(str(error)) from error
    return made


def document(instrument, provenance, description=""):
    """The preset of an instrument."""
    p = {"kind": instrument.kind, "playing": {"levels_db": list(instrument.levels_db)}}
    if instrument.harmonic_cents:
        p["playing"]["harmonic_cents"] = list(instrument.harmonic_cents)
    sources = {"bore": instrument.bore, "lips": instrument.lips}
    for _, group in KINDS[instrument.kind][1]:
        for f in group:
            if f.path[-2:-1] == ("levels_db",):
                continue
            if (value := getattr(sources.get(f.path[0], instrument), _plain(f.path[-1]))) is not None:
                put(p, f.path, value)
    for name, _, group in ((name, *MUTES[name]) for name in MUTES if name in instrument.mutes):
        for f in group:
            put(p, f.path, getattr(instrument.mutes[name], _plain(f.path[-1])))
    return {"schema_version": 1, "type": "instrument", "id": instrument.id, "name": instrument.name, "description": description,
            "provenance": provenance, "parameters": p}


assert {_plain(f.path[-1]) for f in BORE} == {m.name for m in members(Bore)}
