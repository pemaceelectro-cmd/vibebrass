"""How notes start, against those of real players (see "Attacks" in docs/ALGORITHMS.md)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vibebrass.dsp.air_column import FS
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file

CALM = Style(life=0.0, breath_noise=0.0, valve_noise_db=-200.0)


def rise(player, pitch, articulation):
    """ms from 20 dB below the level of the note to 6 and to 1 dB below."""
    x = player.render([Note(0.1, 0.7, pitch, 2, articulation)])[0]
    n = int(FS * max(0.010, 2 / player.instrument.frequency(pitch)))
    window = np.hanning(n + 2)[1:-1]
    level = 10 * np.log10(np.convolve(x * x, window / window.sum(), "same")[::48] + 1e-16)
    first = np.argmax(level > np.percentile(level, 90) - 20)
    held = np.median(level[first + int(0.12 * FS / 48):first + int(0.35 * FS / 48)])
    at = [np.argmax(level > held - below) * 48e3 / FS for below in (20, 6, 1)]
    return at[1] - at[0], at[2] - at[0]


# ms to 1 dB below the level: around what was measured on real notes, mf, in the middle case. The low notes of the tuba are slower than real ones.
@pytest.mark.parametrize("file, least, most", [("trumpet_bb", 55, 130), ("horn_double", 65, 130), ("trombone_tenor", 60, 110),
                                               ("trombone_bass", 60, 110), ("tuba_bb", 60, 125)])
def test_notes_bloom_like_those_of_real_players_but_staccatos_are_there_at_once(file, least, most):
    player = Player(*instrument_file.read(container.FOLDER / f"{file}.vbinst")[1:], CALM)
    names, pitches = ("normal", "tenuto", "legato", "accent", "staccato", "staccatissimo"), player.instrument.notes[::4]
    with ThreadPoolExecutor(4) as pool:
        found = np.array(list(pool.map(lambda item: rise(player, *item), [(p, a) for a in names for p in pitches])))
    soon, whole = np.median(found.reshape(len(names), -1, 2), axis=1).T
    assert np.all(soon[:3] < 75) and np.all((whole[:3] > least) & (whole[:3] < most))
    assert whole[3] < whole[0] + 5 and np.all(whole[4:] < whole[0] - 5)
