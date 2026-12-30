"""Writes the presets of the instruments from their definitions here."""
from vibebrass.model.bore import Bore
from vibebrass.model.instrument import HornInstrument, Instrument, Lips, SlideInstrument, TubaInstrument
from vibebrass.model.mutes import Cup, Harmon, Plunger, Straight
from vibebrass.presets import instruments, library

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


# Cup, leadpipe, tube and bell: fitted so that the resonances 2 to 10 make a harmonic series, starting from usual sizes (tools/tune_bore.py).
# The tube is then 45 mm longer: the lips sound above the resonances, and the player pulls the tuning slide.
TRUMPET = Instrument(
    "trumpet_bb", "Trumpet in B flat",
    Bore(cup_volume=1.21e-6, throat_radius=1.83e-3, throat_length=6e-3, backbore_length=0.0764, entry_radius=4.15e-3, leadpipe_length=0.2336,
         tube_radius=5.83e-3, tube_length=0.5765, bell_length=0.5332, bell_radius=0.0615, bell_flare=0.577),
    Lips(), open_note=46, lowest=52, highest=84, mutes=MUTES)

# Trombones: fitted in the same way, from the usual sizes of a tenor with a bore of 13.9 mm and a bass with one of 14.3 mm.
TENOR = SlideInstrument(
    "trombone_tenor", "Tenor trombone",
    Bore(cup_volume=7.17e-6, throat_radius=3.4e-3, throat_length=0.01, backbore_length=0.1, entry_radius=5.47e-3, leadpipe_length=0.182,
         tube_radius=6.95e-3, tube_length=1.4712 + 0.12, bell_length=1.0177, bell_radius=0.108, bell_flare=0.763),
    Lips(width=0.018), open_note=34, lowest=36, highest=74, slide_use=0.8, levels_db=(82.0, 88.0, 94.0, 100.0, 106.0),
    mutes=mutes(0.108, straight=dict(gap=0.0031, level_db=-10.0), cup=dict(gap=0.0028, level_db=-9.0, level_slope_db=1.5),
                harmon=dict(hole_radius=0.0102, level_db=-25.0, level_slope_db=-4.0)))
BASS = SlideInstrument(
    "trombone_bass", "Bass trombone",
    Bore(cup_volume=9.15e-6, throat_radius=3.75e-3, throat_length=0.01, backbore_length=0.0885, entry_radius=5.53e-3, leadpipe_length=0.2248,
         tube_radius=7.14e-3, tube_length=1.3767 + 0.15, bell_length=1.0661, bell_radius=0.1207, bell_flare=0.75),
    Lips(width=0.020), open_note=34, lowest=34, highest=70, slide_use=0.8, levels_db=(83.0, 89.0, 95.0, 101.0, 107.0), second_valve=4.0,
    mutes=mutes(0.1207, straight=dict(gap=0.004), cup=dict(gap=0.003, level_db=-9.0, level_slope_db=1.5),
                harmon=dict(hole_radius=0.0105, level_db=-24.5, level_slope_db=-4.0)))

# Double horn: both sides fitted together, with the hand in the bell, from usual sizes. The hand that stops it was fitted so that each harmonic
# of the F side comes a semitone higher.
HORN = HornInstrument(
    "horn_double", "Double horn in F and B flat",
    Bore(cup_volume=2.62e-6, throat_radius=2.3e-3, throat_length=8e-3, backbore_length=0.0601, entry_radius=4.3e-3, leadpipe_length=0.4858,
         tube_radius=6e-3, tube_length=0.7603 + 0.09, bell_length=1.5106, bell_radius=0.155, bell_flare=0.831),
    Lips(mass=5.9, quality=16.0, width=0.014, mass_slope=1.35), open_note=34, lowest=35, highest=77, levels_db=(80.0, 86.0, 92.0, 98.5, 106.0),
    long_tube=0.9824 + 0.09,
    mutes={"straight": Straight(length=0.24, inner_radius=0.018, outer_radius=0.09, gap=0.0035, level_db=-9.5, level_slope_db=0.5)})

# Contrabass tuba: fitted in the same way, from the usual sizes of one in B flat with a bore of 19.2 mm. The bell is taken from the end of the valves on.
TUBA = TubaInstrument(
    "tuba_bb", "Contrabass tuba in B flat",
    Bore(cup_volume=18.1e-6, throat_radius=4.1e-3, throat_length=0.012, backbore_length=0.09, entry_radius=7e-3, leadpipe_length=0.8552,
         tube_radius=9.6e-3, tube_length=1.5698 + 0.25, bell_length=3.0964, bell_radius=0.205, bell_flare=0.8243),
    Lips(ratio_soft=0.78, ratio_loud=0.71, mass=2.2, quality=16.0, width=0.025, mass_slope=1.6), open_note=22, lowest=26, highest=60, slide_use=0.8, levels_db=(82.0, 88.0, 94.0, 100.0, 106.0),
    mutes={"straight": MUTES["straight"].scaled(0.205 / 0.0615, level_db=-8.5, level_slope_db=1.0)})

PROVENANCE = "Bore of usual sizes, fitted to a harmonic series; lips and levels set by measurement on this model"
DOCUMENTS = (
    instruments.document(TRUMPET, PROVENANCE, "Three valves. Notes as they sound."),
    instruments.document(TENOR, PROVENANCE, "Slide, and a thumb valve that lowers by a fourth."),
    instruments.document(BASS, PROVENANCE, "Slide, and two thumb valves: F, G flat, and D with both."),
    instruments.document(HORN, PROVENANCE, "Three valves and a thumb valve between the F and B flat sides, right hand in the bell. Notes as they sound."),
    instruments.document(TUBA, PROVENANCE, "Four valves. Notes as they sound."))

if __name__ == "__main__":
    for doc in DOCUMENTS:
        path = library.FACTORY / library.FOLDERS[doc["type"]] / f"{doc['id']}.{doc['type']}.json"
        library.write(path, library.text_of(doc))
        print(path)
