"""Fits a bore to a harmonic series: python python/tools/tune_bore.py trumpet_bb. Prints the bore; nothing is written.

The preset holds a tube already made longer for the player (build_presets.py); --slide says by how much."""
import argparse
from dataclasses import asdict, replace

import numpy as np
from scipy.optimize import minimize

from vibebrass.model import bore as acoustics
from vibebrass.model.instrument import equal_frequency
from vibebrass.presets.library import Library

FREE = ("cup_volume", "entry_radius", "tube_length", "bell_length", "bell_flare", "backbore_length", "leadpipe_length")
WEIGHTS = {2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 7: 1.5, 8: 2, 9: 1, 10: 1}


def offsets(bore, fundamental, step=1.5):
    """{harmonic: cents} of the nearest resonances."""
    f = np.arange(0.4 * fundamental, 12.5 * fundamental, step)
    found, _ = acoustics.resonances(f, acoustics.input_impedance(bore, f))
    return {n: float(1200 * np.log2(found[np.argmin(abs(found - n * fundamental))] / (n * fundamental))) for n in WEIGHTS}


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("instrument")
    ask.add_argument("--slide", type=float, default=0.045, help="m")
    ask.add_argument("--trials", type=int, default=300)
    chosen = ask.parse_args()
    library = Library()
    made = library.build(library.load("instrument", chosen.instrument))
    start = replace(made.bore, tube_length=made.bore.tube_length - chosen.slide)
    fundamental = float(equal_frequency(made.open_note, made.a4))
    ratio = lambda x: replace(start, **{n: getattr(start, n) * float(r) for n, r in zip(FREE, x)})

    def cost(x):
        if np.any(np.abs(x - 1) > 0.5):
            return 1e6
        return sum(WEIGHTS[n] * c * c for n, c in offsets(ratio(x), fundamental).items()) + 300 * np.sum(((x - 1) / 0.25) ** 2)

    one = np.ones(len(FREE))
    best = minimize(cost, one, method="Nelder-Mead", options=dict(maxfev=chosen.trials, initial_simplex=np.vstack([one, one + 0.05 * np.eye(len(one))])))
    for bore in (start, ratio(best.x)):
        print({k: round(v, 9) for k, v in asdict(bore).items()}, {n: round(c) for n, c in offsets(bore, fundamental).items()}, sep="\n")
