"""Presets, instrument files, WAV files and the stage."""
import copy
import wave

import numpy as np
import pytest

from vibebrass import wav
from vibebrass.acoustics.scene import ROOMS
from vibebrass.performance.stage import all_around, in_room
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.fields import PresetError
from vibebrass.presets.library import Library, check_envelope, text_of

TRUMPET = container.FOLDER / "trumpet_bb.vbinst"


@pytest.fixture
def library(tmp_path):
    return Library(user=tmp_path / "presets")


def test_presets_load_and_are_in_canonical_form(library):
    assert library.problems == []
    for type_ in ("instrument", "microphones"):
        for entry in library.list(type_):
            doc = library.load(type_, entry.id)
            assert entry.path.read_text(encoding="utf-8") == text_of(doc)
            library.build(doc)


@pytest.mark.parametrize("path, value, message", [
    (("bore", "cup_volume_m3"), -1.0, "Cup volume"), (("bore", "bell_flare"), None, "missing"), (("lips", "tension"), "a lot", "number"),
    (("playing", "lowest"), 90, "above the highest"), (("playing", "lowest"), 51, "no fingering"), (("kind",), "keys", "not supported"),
    (("playing", "levels_db"), [80, 86, 85, 98, 104, 110], "must grow")])
def test_a_wrong_preset_is_refused(library, path, value, message):
    doc = library.load("instrument", "trumpet_bb")
    tree = doc["parameters"]
    for key in path[:-1]:
        tree = tree[key]
    tree[path[-1]] = value
    with pytest.raises(PresetError, match=message):
        library.build(doc)


def test_a_preset_of_before_the_round_lips_is_as_it_was(library):
    doc = library.load("instrument", "trumpet_bb")
    assert library.build(doc).lips.roundness > 0
    del doc["parameters"]["lips"]["roundness_m"]
    assert library.build(doc).lips.roundness == 0


def test_a_preset_of_before_fff_gets_it(library):
    doc = library.load("instrument", "trumpet_bb")
    whole = copy.deepcopy(doc)
    del doc["parameters"]["playing"]["levels_db"][-1]
    assert check_envelope(doc) == whole


def test_saving_a_copy_but_never_over_the_factory(library):
    doc = library.load("instrument", "trumpet_bb")
    with pytest.raises(PresetError, match="protected"):
        library.save(doc)
    mine = {**copy.deepcopy(doc), "id": library.free_id("instrument", "My trumpet"), "name": "My trumpet"}
    library.save(mine)
    assert Library(user=library.user).load("instrument", "my_trumpet") == mine


def test_the_container_keeps_everything():
    x = np.arange(12.0).reshape(3, 4)
    data = container.pack({"b": x, "a": 3, "c": "é", "d": x.copy(), "e": np.zeros((0, 5)), "g": 0.5})
    e = container.unpack(data)
    assert np.array_equal(e["b"], x) and int(e["a"]) == 3 and e["c"] == "é" and e["e"].shape == (0, 5) and float(e["g"]) == 0.5
    assert len(data) < len(container.pack({"b": x, "a": 3, "c": "é", "d": x + 1, "e": np.zeros((0, 5)), "g": 0.5}))
    with pytest.raises(container.FileError):
        container.pack({"a": np.nan})


def test_damaged_files_are_refused(tmp_path):
    data = TRUMPET.read_bytes()
    for bad in (b"", data[:-1], data[:40], b"X" + data[1:], data[:5000] + bytes([data[5000] ^ 1]) + data[5001:]):
        with pytest.raises(container.FileError):
            container.unpack(bad)
    (tmp_path / "other.vbinst").write_bytes(container.pack({"a": 1}))
    with pytest.raises(container.FileError, match="not complete"):
        instrument_file.read(tmp_path / "other.vbinst")


def test_an_instrument_goes_through_its_file(tmp_path):
    doc, instrument, calibration = instrument_file.read(TRUMPET)
    instrument_file.write(tmp_path / "again.vbinst", doc, instrument, calibration)
    assert (tmp_path / "again.vbinst").read_bytes() == TRUMPET.read_bytes()


def test_wav_files(tmp_path):
    x = np.array([[0.0, 0.5, -1.0], [0.25, 0.0, 1.0]])
    wav.write(tmp_path / "a.wav", x, gain=1.0)
    with wave.open(str(tmp_path / "a.wav")) as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate(), file.getnframes()) == (2, 3, 48000, 3)
        raw = np.frombuffer(file.readframes(3), np.uint8).reshape(-1, 3)
    whole = (raw[:, 0].astype(int) | raw[:, 1].astype(int) << 8 | raw[:, 2].astype(int) << 16)
    whole = np.where(whole >= 1 << 23, whole - (1 << 24), whole).reshape(3, 2).T / (2 ** 23 - 1)
    assert np.allclose(whole, x, atol=1e-6)
    with pytest.raises(ValueError):
        wav.write(tmp_path / "b.wav", np.array([np.nan]))


def test_around_the_bell_the_sound_is_duller():
    n = 1 << 12
    h = np.zeros(n)
    h[0] = 1
    db = 20 * np.log10(np.abs(np.fft.rfft(all_around(np.roll(h, 200), 0.0615))))
    f = np.fft.rfftfreq(n, 1 / 48000)
    assert abs(db[f < 100]).max() < 1 and db[(f > 5000) & (f < 15000)] == pytest.approx(-10, abs=1)


def test_a_player_on_the_right_is_heard_on_the_right():
    library, room = Library(), ROOMS["chamber_hall"]
    x = np.random.default_rng(0).standard_normal(9600)
    out = in_room(room, library.build(library.load("microphones", "chamber_ortf")), (room.width / 2, 7.0), [(x, 0.06, (3.0, -2.0))], 0.5)
    energy = np.sum(out ** 2, axis=1)
    assert out.shape == (2, 9600 + 24000) and energy[1] > 1.2 * energy[0]
