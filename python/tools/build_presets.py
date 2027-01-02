"""Writes the presets of the instruments and of the ensembles from their definitions here."""
from dataclasses import replace

from vibebrass.model.bore import Bore
from vibebrass.model.instrument import HornInstrument, Instrument, Lips, SlideInstrument, TubaInstrument
from vibebrass.model.mutes import Cup, Harmon, Plunger, Straight
from vibebrass.presets import ensembles, instruments, library

# Mutes of a trumpet, of usual sizes, set so that they let through the bands that are measured on real ones: above 1.8 kHz (straight), 0.8 to 1.2 kHz (cup), and
# 1.5 kHz and more (harmon without its stem). Those of the trombones are the same for a larger bell. The levels are what the breath of the open notes gives.
MUTES = {
    "straight": Straight(length=0.12, inner_radius=0.0095, outer_radius=0.05, gap=0.003, level_db=-9.0, level_slope_db=0.5),
    "cup": Cup(length=0.12, inner_radius=0.0105, outer_radius=0.045, gap=0.0025, cup_radius=0.05, cup_volume=1.2e-4, cup_gap=0.005, rim=0.01, level_db=-7.0, level_slope_db=0.5),
    "harmon": Harmon(length=0.13, depth=0.078, inner_radius=0.0112, chamber_radius=0.042, hole_radius=0.0088, hole_length=0.048, level_db=-19.0, level_slope_db=-4.0),
    "plunger": Plunger(cup_radius=0.066, cup_volume=1.2e-4, rim=0.01, closed_gap=0.004, open_gap=0.09, absorption=0.3)}


def mutes(bell_radius, **changes):
    """Those of the trumpet for another bell. changes: of each, what is not in proportion."""
    return {name: mute.scaled(bell_radius / 0.0615, **changes.get(name, {})) for name, mute in MUTES.items()}


# The full steepening of the wave (brassiness 1) made the fortissimo of the trumpets and of the horns harsh: too much above 2 to 4 kHz. Theirs was set between two series
# of real notes (docs/ALGORITHMS.md, Timbre). The stopped notes of the horns keep all of it: that is what makes them metallic.
# Cup, leadpipe, tube and bell: fitted so that the resonances 2 to 10 make a harmonic series, starting from usual sizes (tools/tune_bore.py).
# The tube is then 45 mm longer: the lips sound above the resonances, and the player pulls the tuning slide.
TRUMPET = Instrument(
    "trumpet_bb", "Trumpet 1",
    Bore(cup_volume=1.21e-6, throat_radius=1.83e-3, throat_length=6e-3, backbore_length=0.0764, entry_radius=4.15e-3, leadpipe_length=0.2336,
         tube_radius=5.83e-3, tube_length=0.5765, bell_length=0.5332, bell_radius=0.0615, bell_flare=0.577),
    Lips(roundness=2e-4), open_note=46, lowest=52, highest=84, brassiness=0.5, mutes=MUTES)

# Trombones: fitted in the same way, from the usual sizes of a tenor with a bore of 13.9 mm and a bass with one of 14.3 mm.
TENOR = SlideInstrument(
    "trombone_tenor", "Tenor trombone 1",
    Bore(cup_volume=7.17e-6, throat_radius=3.4e-3, throat_length=0.01, backbore_length=0.1, entry_radius=5.47e-3, leadpipe_length=0.182,
         tube_radius=6.95e-3, tube_length=1.4712 + 0.12, bell_length=1.0177, bell_radius=0.108, bell_flare=0.763),
    Lips(ratio_soft=0.81, ratio_loud=0.74, width=0.018, roundness=2.5e-4), open_note=34, lowest=36, highest=74, slide_use=0.8, levels_db=(82.0, 88.0, 94.0, 100.0, 106.0),
    mutes=mutes(0.108, straight=dict(gap=0.0031, level_db=-10.0), cup=dict(gap=0.0028, level_db=-9.0, level_slope_db=1.5),
                harmon=dict(hole_radius=0.0102, level_db=-25.0, level_slope_db=-4.0)))
BASS = SlideInstrument(
    "trombone_bass", "Bass trombone",
    Bore(cup_volume=9.15e-6, throat_radius=3.75e-3, throat_length=0.01, backbore_length=0.0885, entry_radius=5.53e-3, leadpipe_length=0.2248,
         tube_radius=7.14e-3, tube_length=1.3767 + 0.15, bell_length=1.0661, bell_radius=0.1207, bell_flare=0.75),
    Lips(ratio_soft=0.81, ratio_loud=0.74, width=0.020, roundness=2.5e-4), open_note=34, lowest=34, highest=70, slide_use=0.8, levels_db=(83.0, 89.0, 95.0, 101.0, 107.0), second_valve=4.0,
    mutes=mutes(0.1207, straight=dict(gap=0.004), cup=dict(gap=0.003, level_db=-9.0, level_slope_db=1.5),
                harmon=dict(hole_radius=0.0105, level_db=-24.5, level_slope_db=-4.0)))

# Double horn: both sides fitted together, with the hand in the bell, from usual sizes. The hand that stops it was fitted so that each harmonic
# of the F side comes a semitone higher.
HORN = HornInstrument(
    "horn_double", "Horn 1",
    Bore(cup_volume=2.62e-6, throat_radius=2.3e-3, throat_length=8e-3, backbore_length=0.0601, entry_radius=4.3e-3, leadpipe_length=0.4858,
         tube_radius=6e-3, tube_length=0.7603 + 0.09, bell_length=1.5106, bell_radius=0.155, bell_flare=0.831),
    Lips(ratio_soft=0.80, mass=5.9, quality=16.0, width=0.014, mass_slope=1.35, roundness=2e-4), open_note=34, lowest=35, highest=77, levels_db=(80.0, 86.0, 92.0, 98.5, 106.0),
    brassiness=0.42, stopped_brassiness=1.0, long_tube=0.9824 + 0.09,
    mutes={"straight": Straight(length=0.24, inner_radius=0.018, outer_radius=0.09, gap=0.0035, level_db=-9.5, level_slope_db=0.5)})

# Contrabass tuba: fitted in the same way, from the usual sizes of one in B flat with a bore of 19.2 mm. The bell is taken from the end of the valves on.
TUBA = TubaInstrument(
    "tuba_bb", "Contrabass tuba in B flat",
    Bore(cup_volume=18.1e-6, throat_radius=4.1e-3, throat_length=0.012, backbore_length=0.09, entry_radius=7e-3, leadpipe_length=0.8552,
         tube_radius=9.6e-3, tube_length=1.5698 + 0.25, bell_length=3.0964, bell_radius=0.205, bell_flare=0.8243),
    Lips(ratio_soft=0.79, ratio_loud=0.72, mass=2.2, quality=16.0, width=0.025, mass_slope=1.6, roundness=1e-4), open_note=22, lowest=26, highest=60, slide_use=0.8, levels_db=(82.0, 88.0, 94.0, 100.0, 106.0),
    mutes={"straight": MUTES["straight"].scaled(0.205 / 0.0615, level_db=-8.5, level_slope_db=1.0)})

# The other instruments of an ensemble: no two are alike. Smaller changes are not heard, as the calibration brings every note back to the same level and pitch: with a few
# per cent the timbre only moved by 1 dB. The tube was fitted again, so that its harmonics stay where those of the first are in the middle case. `harmonic_cents` is about the mean
# of what each harmonic then asks the player for, against the first instrument: at most 20 cents, half as much for the trombone, whose slide corrects most of it.
def another(first, number, harmonic_cents, bore, lips, **more):
    """number: of the instrument, 2 or more. bore, lips, more: what differs from the first."""
    return replace(first, id=f"{first.id}_{number}", name=f"{first.name[:-1]}{number}", bore=replace(first.bore, **bore), lips=replace(first.lips, **lips),
                   harmonic_cents=tuple(map(float, harmonic_cents)), **more)


# Dark: larger cup and bell, rounder lips; that of the trumpet and of the horn opens more slowly. Bright: the opposite, with lighter lips.
TRUMPET_2 = another(TRUMPET, 2, (0, 0, -3, -4, 6, 0, 0, 5, 0, 0, 0), slide_use=0.7, brassiness=0.45,
                    bore=dict(cup_volume=1.331e-6, tube_length=0.5735, bell_radius=0.06273, bell_flare=0.6001),
                    lips=dict(width=0.0116, roundness=3.1e-4))
TRUMPET_3 = another(TRUMPET, 3, (-3, -5, 2, 6, 7, 0, 2, 0, 0, 0, 0), slide_use=0.3, brassiness=0.55,
                    bore=dict(cup_volume=9.92e-7, tube_length=0.5823, bell_radius=0.05965, bell_flare=0.5193),
                    lips=dict(mass=3.48, quality=13.2, width=0.013, roundness=9e-5))
TENOR_2 = another(TENOR, 2, (-1, -1, 0, 1, 0, 0, 4, 3, 5, 0, 0), brassiness=0.9,
                  bore=dict(cup_volume=7.529e-6, tube_length=1.5826, bell_radius=0.1102, bell_flare=0.7401),
                  lips=dict(roundness=3.75e-4),
                  mutes=TENOR.mutes | {"straight": replace(TENOR.mutes["straight"], gap=0.0034)})      # else C2 does not speak with it
HORN_2 = another(HORN, 2, (-2, 1, -1, 2, 6, 0, -2, 7, 0, 0, 5), slide_use=0.7, brassiness=0.4, stopped_brassiness=0.9, long_tube=1.0791,
                 bore=dict(cup_volume=2.934e-6, tube_length=0.8395, bell_radius=0.1581, bell_flare=0.8726),
                 lips=dict(mass=5.2, width=0.0136, roundness=3.1e-4))       # with the mass of the first, C sharp 5 does not speak ff
HORN_3 = another(HORN, 3, (-3, -3, 0, 2, 0, 0, -3, 2, 0, 0, -2), slide_use=0.3, brassiness=0.5, stopped_brassiness=1.1, long_tube=1.0601,
                 bore=dict(cup_volume=2.148e-6, tube_length=0.8614, bell_radius=0.1503, bell_flare=0.7479),
                 lips=dict(mass=5.13, quality=17.6, width=0.0151, roundness=9e-5))
# The hand closes the bell more, with a longer leadpipe and a narrower throat.
HORN_4 = another(HORN, 4, (2, 4, 4, 1, -12, 0, -10, -7, 0, 0, 1), brassiness=0.45, long_tube=1.0715, hand_open_radius=0.0301,
                 bore=dict(cup_volume=2.882e-6, throat_radius=2.185e-3, backbore_length=0.0691, leadpipe_length=0.5344, tube_length=0.7565, bell_flare=0.8061),
                 lips=dict(roundness=1.7e-4))
TRUMPETS, TENORS, HORNS = (TRUMPET, TRUMPET_2, TRUMPET_3), (TENOR, TENOR_2), (HORN, HORN_2, HORN_3, HORN_4)

PROVENANCE = "Bore of usual sizes, fitted to a harmonic series; lips and levels set by measurement on this model"
CHARACTERS = {TRUMPET_2.id: "Darker than the first", TRUMPET_3.id: "Brighter than the first", TENOR_2.id: "Darker than the first",
              HORN_2.id: "Darker than the first", HORN_3.id: "Brighter than the first", HORN_4.id: "With the hand further in the bell than on the first"}


def documents(family, description):
    """The presets of the first instrument of a family and of the others."""
    return tuple(instruments.document(i, PROVENANCE, description + (f" {CHARACTERS[i.id]}." if i.id in CHARACTERS else "")) for i in family)


DOCUMENTS = (
    *documents(TRUMPETS, "Trumpet in B flat, three valves. Notes as they sound."),
    *documents(TENORS, "Slide, and a thumb valve that lowers by a fourth."),
    *documents((BASS,), "Slide, and two thumb valves: F, G flat, and D with both."),
    *documents(HORNS, "Double horn in F and B flat: three valves and a thumb valve between the two sides, right hand in the bell. Notes as they sound."),
    *documents((TUBA,), "Four valves. Notes as they sound."))


def ensemble(id_, name, rows, layout, spacing, space, description):
    """rows: (name, instrument, channel) of each musician, in the order of the seats."""
    return {"schema_version": 1, "type": "ensemble", "id": id_, "name": name, "description": description, "provenance": "Own arrangement of the instruments of VibeBrass",
            "references": {"microphones": "chamber_ortf" if space == "chamber_hall" else "hall_ortf"},
            "parameters": {"musicians": [ensembles.new_musician(*row) for row in rows], "layout": {"kind": layout, "spacing_m": spacing},
                           "playing": {"unison": False, "human": 1.0, "seed": 1}, "room": ensembles.room_values(space)}}


ENSEMBLES = (
    ensemble("four_horns", "Four horns", [(f"Horn {k}", i.id, k) for k, i in enumerate(HORNS, 1)], "square", 1.3, "chamber_hall", "In a square. Four different horns."),
    ensemble("three_trumpets", "Three trumpets", [(f"Trumpet {k}", i.id, k) for k, i in enumerate(TRUMPETS, 1)], "line", 1.2, "chamber_hall", "Side by side. Three different trumpets."),
    ensemble("two_tenor_trombones", "Two tenor trombones", [(f"Trombone {k}", i.id, k) for k, i in enumerate(TENORS, 1)], "line", 1.6, "chamber_hall",
             "Side by side. Two different trombones."),
    ensemble("two_trombones", "Two trombones", [("Tenor trombone", TENOR.id, 1), ("Bass trombone", BASS.id, 2)], "line", 1.6, "chamber_hall", "Side by side."),
    ensemble("brass_quintet", "Brass quintet", [("Trumpet 1", TRUMPET.id, 1), ("Trumpet 2", TRUMPET_2.id, 2), ("Tuba", TUBA.id, 5), ("Trombone", TENOR.id, 4),
                                                ("Horn", HORN.id, 3)], "arc", 1.3, "chamber_hall", "In an arc. The channels go from the highest part to the lowest."),
    ensemble("brass_octet", "Eight brass players", [("Trumpet 1", TRUMPET.id, 1), ("Trumpet 2", TRUMPET_2.id, 2), ("Trumpet 3", TRUMPET_3.id, 3), ("Horn 1", HORN.id, 4),
                                                    ("Trombone 1", TENOR.id, 6), ("Trombone 2", BASS.id, 7), ("Tuba", TUBA.id, 8), ("Horn 2", HORN_2.id, 5)],
             "two_rows", 1.4, "concert_hall", "In two rows. The channels go from the highest part to the lowest."))

if __name__ == "__main__":
    for doc in (*DOCUMENTS, *ENSEMBLES):
        path = library.FACTORY / library.FOLDERS[doc["type"]] / f"{doc['id']}.{doc['type']}.json"
        library.write(path, library.text_of(doc))
        print(path)
