"""Bore, filters and audio loop against the transfer matrices they come from."""
import numpy as np
import pytest

from vibebrass.dsp import brass_kernel as kernel
from vibebrass.dsp.air_column import FS
from vibebrass.dsp.voice import Voice
from vibebrass.model.bore import input_impedance, radiation_impedance, resonances, through
from vibebrass.presets.library import Library


@pytest.fixture(scope="module")
def trumpet():
    library = Library()
    return library.build(library.load("instrument", "trumpet_bb"))


def test_a_closed_tube_resonates_at_odd_quarter_waves():
    f = np.arange(20.0, 1000.0, 0.5)
    p, u = through(np.ones_like(f, complex), np.zeros_like(f, complex), f, 0.02, 1.0)       # closed far end: the peaks are half waves
    found, _ = resonances(f, p / u)
    assert found[0] == pytest.approx(347.2 / 2, rel=0.01)


def test_radiation_is_that_of_a_small_piston_at_low_frequency():
    f, a = np.array([20.0]), 0.06
    z = radiation_impedance(f, a) * np.pi * a * a / (1.177 * 347.2)
    ka = 2 * np.pi * f / 347.2 * a
    assert z.real == pytest.approx(ka ** 2 / 2, rel=0.01) and z.imag == pytest.approx(8 * ka / 3 / np.pi, rel=0.01)


def test_resonances_make_a_harmonic_series(trumpet):
    f = np.arange(60.0, 1300.0, 1.0)
    found, height = resonances(f, input_impedance(trumpet.bore, f))
    cents = 1200 * np.log2(found[1:10] / np.arange(2, 11))
    assert np.ptp(cents) < 35
    # As on a real trumpet: the first is far too low, and the highest peaks are around the resonance of the mouthpiece.
    assert 1200 * np.log2(found[0] * 2 / found[1]) < -400
    assert 600 < found[np.argmax(height)] < 1000


@pytest.mark.parametrize("drop", [0, 6])
def test_the_loop_has_the_impedance_of_the_bore(trumpet, drop):
    """Lips shut, a little air is put in the cup: the pressure that follows is the impulse response of the tube."""
    air, n = trumpet.air, FS
    voice = Voice(air, 0.012, 0.0)
    voice.state[1][4] = 1.0
    controls = np.zeros((kernel.CONTROLS, n // kernel.HOP + 1))
    controls[kernel.LIP_FREQUENCY], controls[kernel.LIP_MASS], controls[kernel.LIP_Q], controls[kernel.LIP_OPENING] = 100, 1, 5, -1e-3
    voice.state[1][kernel.Y] = -1e-3
    controls[kernel.DELAY_A] = air.delays[drop]
    cup = voice.render(controls, np.full((2, controls.shape[1]), drop, np.int64))[1]
    f = np.fft.rfftfreq(n, 1 / FS)[60:1500]
    measured = np.abs(np.fft.rfft(cup)[60:1500]) / FS / trumpet.bore.compliance
    expected = np.abs(input_impedance(trumpet.bore, f, trumpet.valve_lengths[drop]))
    (a, high_a), (b, high_b) = resonances(f, measured), resonances(f, expected)
    assert len(a) == len(b)
    assert np.max(np.abs(1200 * np.log2(a / b))) < 12
    assert np.max(np.abs(20 * np.log10(high_a / high_b))) < 1.5


def test_blocks_of_any_size_give_the_same_sound(trumpet):
    from vibebrass.calibration.notes import held_controls
    controls, route = held_controls(trumpet, 70 - trumpet.lowest, 2, 2500.0, -30.0, 0.05, noise=0.02)
    voice = Voice(trumpet.air, 0.012, 1.0)
    whole = voice.render(controls, route)[0]
    voice.reset()
    out, cup = np.zeros_like(whole), np.zeros_like(whole)
    at = 0
    for size in (1, 7, 16, 100, 333, 4096, len(whole)):
        end = min(at + size, len(whole))
        voice.process(out[at:end], cup[at:end], controls, route, at)
        at = end
    assert np.max(np.abs(out - whole)) < 1e-6 * np.max(np.abs(whole))


def test_silence_without_breath(trumpet):
    from vibebrass.calibration.notes import held_controls
    controls, route = held_controls(trumpet, 70 - trumpet.lowest, 2, 2500.0, -30.0, 0.1, noise=0.02)
    controls[kernel.MOUTH] = 0
    assert np.max(np.abs(Voice(trumpet.air, 0.012, 1.0).render(controls, route)[0])) < 1e-9
