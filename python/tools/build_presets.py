"""Writes the presets of the instruments from their definitions here."""
from vibebrass.model.bore import Bore
from vibebrass.model.instrument import Instrument, Lips
from vibebrass.presets import instruments, library

# Cup, leadpipe, tube and bell: fitted so that the resonances 2 to 10 make a harmonic series, starting from usual sizes (tools/tune_bore.py).
# The tube is then 45 mm longer: the lips sound above the resonances, and the player pulls the tuning slide.
TRUMPET = Instrument(
    "trumpet_bb", "Trumpet in B flat",
    Bore(cup_volume=1.21e-6, throat_radius=1.83e-3, throat_length=6e-3, backbore_length=0.0764, entry_radius=4.15e-3, leadpipe_length=0.2336,
         tube_radius=5.83e-3, tube_length=0.5765, bell_length=0.5332, bell_radius=0.0615, bell_flare=0.577),
    Lips(), open_note=46, lowest=52, highest=84)

DOCUMENTS = (
    instruments.document(TRUMPET, "Bore of usual sizes, fitted to a harmonic series; lips and levels set by measurement on this model",
                         "Three valves. Notes as they sound."),)

if __name__ == "__main__":
    for doc in DOCUMENTS:
        path = library.FACTORY / library.FOLDERS[doc["type"]] / f"{doc['id']}.{doc['type']}.json"
        library.write(path, library.text_of(doc))
        print(path)
