"""Share of one core that a player takes: python python/tools/measure_load.py [horn_double]"""
import sys
import time

from vibebrass.dsp.air_column import FS
from vibebrass.dsp.voice import Voice
from vibebrass.performance.player import Note, Player
from vibebrass.plugin import container, instrument_file

if __name__ == "__main__":
    _, instrument, calibration = instrument_file.read(container.FOLDER / f"{(sys.argv[1:] or ['trumpet_bb'])[0]}.vbinst")
    controls, route, _, _ = Player(instrument, calibration).controls([Note(0.25 * k, 0.25, instrument.highest - 26 + k % 24, 3, "legato") for k in range(80)])
    voice = Voice(instrument.air, instrument.lips.width, instrument.brassiness, roundness=instrument.lips.roundness, stopped=instrument.stopped_brassiness)
    voice.render(controls[:, :10], route[:, :10])
    begin = time.perf_counter()
    out = voice.render(controls, route)[0]
    print(f"{100 * (time.perf_counter() - begin) / (len(out) / FS):.1f} % of a core, engine alone")
