"""The C++ engine of the plug-in: the sound of the Python one from the same file, and what must hold on the thread of the sound. The Python program
never uses it: only these tests compile it and compare the two."""
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vibebrass.acoustics.microphone import stereo_array
from vibebrass.acoustics.scene import ROOMS
from vibebrass.calibration import measure
from vibebrass.live import player as live
from vibebrass.live.kit import OPEN, Kit
from vibebrass.live.midi import usual_switches
from vibebrass.performance import player as performance
from vibebrass.performance.stage import BELLS, Placed, behind, on_stage, seats
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.library import Library

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("trumpet_bb", "trombone_tenor", "trombone_bass", "horn_double", "tuba_bb", "trumpet_bb_2", "trombone_tenor_2", "horn_double_4")
KINDS = ("valved", "slide", "horn", "tuba")
RATE = 48000
EACH = ("channel", "level", "articulation", "mute", "breath", "vibrato", "automatic", "rate", "brightness", "hand")
WHOLE = ("volume", "bend", "human", "unison", "variation", "equal", "noise", "layout", "spacing", "hall", "room", "array", "back", "height")
DRY = {"hall": 0, "human": 0, "variation": 0, "noise": -40, "equal": 0}
FF = 0.6 + 0.4 * 2 / 3                  # of the breath
CONTROLS = {"breath": "breath", "vibrato": "vibrato", "automatic": "automatic vibrato", "rate": "vibrato rate", "brightness": "brightness", "hand": "hand"}


def path(name):
    return container.FOLDER / f"{name}.vbinst"


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Runs a program, compiled with the usual options or `checked`: it then stops at a wrong access or an undefined result."""
    if not shutil.which("cmake") or not (shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")):
        pytest.skip("no CMake or no C++ compiler")
    out = tmp_path_factory.mktemp("cpp")

    def build(folder, *options):
        subprocess.run(["cmake", "-S", ROOT / "cpp", "-B", out / folder, *options], check=True, capture_output=True)
        done = subprocess.run(["cmake", "--build", out / folder, "--config", "Release", "-j2"], capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]

    checked = ("-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DCMAKE_CXX_FLAGS=-Werror -fsanitize=address,undefined -fno-sanitize-recover=undefined")
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda a: build(*a), (("fast", "-DCMAKE_BUILD_TYPE=Release"), ("checked", *checked))))

    def run(name, *a, kind="fast"):
        done = subprocess.run([out / kind / name, *map(str, a)], capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return done.stdout
    return run


# --- one player

def script(instrument):
    """[(hop, message)]: every articulation, slurs, all the controls, a panic, every mute, and a note after a long silence."""
    low, high, middle, t = instrument.lowest, instrument.highest, (instrument.lowest + instrument.highest) // 2, 0
    out = []
    for name in ("normal", "tenuto", "accent", "staccato", "staccatissimo", "flutter", "scoop", "rip", "fall", "doit"):
        out += [(t, "articulation", name), (t, "on", middle, 100), (t + 1500, "on", middle + 3, 80), (t + 2600, "off", middle + 3), (t + 3300, "off", middle)]
        t += 5000
    out += [(t, "articulation", "normal")]
    before = None
    for k, note in enumerate((low + 2, low + 4, middle, middle + 1, high - 3, high - 5, middle - 2)):
        out += [(t, "on", note, 90)] + [(t + 200, "off", before)] * bool(before) + [(t + 800, "control", "breath", 0.35 + 0.1 * k)]
        before, t = note, t + 1500
    # Other keys before the slur has begun, then the first note again.
    out += [(t, "on", middle, 90), (t + 50, "off", before), (t + 900, "on", middle + 2, 90), (t + 940, "on", middle + 5, 90), (t + 960, "off", middle + 5),
            (t + 970, "off", middle + 2), (t + 1800, "off", middle)]
    t += 3000
    out += [(t, "off", before), (t + 1500, "control", "vibrato", 0.5), (t + 1500, "control", "automatic", 1.0), (t + 1500, "control", "rate", 0.8)]
    t += 1500
    out += [(t, "control", "brightness", 0.9), (t, "bend", 0.7), (t, "on", middle, 64), (t + 1500, "bend", 2.0), (t + 3000, "bend", -2.0), (t + 3100, "control", "breath", 0.0),
            (t + 4000, "control", "breath", 0.9), (t + 5000, "panic")]
    t += 6000
    out += [(t, "control", name, value) for name, value in (("vibrato", 0.0), ("automatic", 0.0), ("breath", 0.5))] + [(t, "bend", 0.0)]
    for mute in (*instrument.mutes, *(["stopped"] if instrument.kind == "horn" else [])):
        out += [(t, "mute", mute), (t, "on", middle, 64), (t + 1200, "on", middle + 2, 64), (t + 1500, "control", "hand", 0.8), (t + 2500, "off", middle + 2),
                (t + 2800, "off", middle), (t + 3000, "control", "hand", 0.0)]
        t += 4000
    return [*out, (t, "mute", "open"), (t + 9200, "on", middle, 64), (t + 11000, "off", middle), (t + 12500, "end")]


def in_python(name, messages, equal, chunk=32):
    _, instrument, calibration = instrument_file.read(path(name))
    player = live.LivePlayer(Kit(instrument, calibration, (OPEN, *instrument.mutes), frozenset(), ()))
    player.player.style = performance.Style(equal=equal)
    out, now = [], 0
    for at, what, *rest in messages:
        while now < at:
            n = min(chunk, at - now)
            out.append(player.run(n))
            now += n
        if what == "control":
            player.control(CONTROLS[rest[0]], rest[1])
        elif what == "articulation":
            player.articulation = rest[0]
        elif what == "mute":
            player.bell = rest[0]
        elif what != "end":
            {"on": player.note_on, "off": player.note_off, "bend": player.bend, "panic": player.panic}[what](*rest)
    return np.concatenate(out)


@pytest.mark.parametrize("name", NAMES)
def test_a_player_sounds_as_in_python(built, tmp_path, monkeypatch, name):
    for module in (live, performance):
        monkeypatch.setattr(module, "_wander", lambda rng, n, hz: np.zeros(n))
        monkeypatch.setattr(module, "_chance", lambda rng: np.zeros(4))
    monkeypatch.setattr(performance.Player, "_valves", lambda *a, **k: None)
    monkeypatch.setattr(live.LivePlayer, "_breeze", lambda *a: None)
    messages = script(instrument_file.read(path(name))[1])
    (tmp_path / "in").write_text("\n".join(" ".join(map(str, m)) for m in messages))
    built("play_performer", path(name), tmp_path / "in", tmp_path / "out", 0.5)
    a, b = in_python(name, messages, 0.5), np.fromfile(tmp_path / "out")
    assert len(a) == len(b) and np.std(a) > 0.1
    worst = np.sqrt(np.max(np.mean((a - b)[:len(a) // 4800 * 4800].reshape(-1, 4800) ** 2, axis=1)))
    assert 20 * np.log10(worst / np.std(a)) < -80


# --- the room

@pytest.mark.parametrize("layout, hall, array", [("arc", "chamber_hall", "ORTF"), ("two_rows", "concert_hall", "AB")])
def test_the_room_and_the_bells_are_those_of_python(built, tmp_path, layout, hall, array):
    names, kinds = list(ROOMS), ("valved", "horn", "tuba", "slide")
    room, rng = ROOMS[hall], np.random.default_rng(0)
    conductor = (room.width / 2, round(max(0.3 * room.length, 2.4), 2))
    players = []
    for seat, kind in zip(seats(layout, 4, 1.4), kinds):
        x = np.r_[rng.standard_normal(4000), np.zeros(44000)]
        players.append(Placed(x, behind(x, 0.1), seat, BELLS[kind]))
    centre = (conductor[0], conductor[1] + 2.8, 1.8)
    setup = SimpleNamespace(microphones=lambda _: stereo_array(centre, array))
    expected = on_stage(room, setup, conductor, players, 0.0)
    np.array([row for p in players for row in (p.ahead, p.back)]).tofile(tmp_path / "in")
    number = {"small_room": 1, "chamber_hall": 2, "concert_hall": 3, "church": 4}[hall]
    assert hall in names
    built("stage", tmp_path / "in", tmp_path / "out", RATE, number, ("AB", "XY", "ORTF").index(array), 2.8, 1.8, ("line", "square", "arc", "two_rows").index(layout), 1.4,
          *(KINDS.index(k) for k in kinds))
    found = np.fromfile(tmp_path / "out").reshape(-1, 2).T
    assert np.abs(found - expected).max() < 1e-6 * np.abs(expected).max()


def test_what_goes_behind_a_bell_is_as_dull_as_in_python(built, tmp_path):
    for radius in (0.0615, 0.2):
        built("stage", "filter", tmp_path / "h", RATE, radius, 256)
        h, click = np.fromfile(tmp_path / "h", np.float32)[::-1], np.zeros(2048)
        click[1024] = 1.0
        a, b = (np.abs(np.fft.rfft(x, 2048))[8:] for x in (h, behind(click, radius)))
        assert np.max(np.abs(20 * np.log10(a / b))) < 1.0


# --- the ensemble and MIDI

def setting(name, chair=None):
    return 80 + WHOLE.index(name) if chair is None else 10 * chair + EACH.index(name)


@pytest.fixture
def play(built, tmp_path):
    """(sound [2, sample], what the program says) of musicians. messages: (s, 0x90...) for MIDI, or (s, setting, value)."""
    def run(names, messages, seconds, block=128, rate=RATE, **settings):
        lines = [f"0 set {setting(k)} {v}" for k, v in {**DRY, **settings}.items()]
        for at, *m in messages:
            sample = int(at * rate)
            lines.append((sample, f"{sample} midi {' '.join(map(str, m))}" if isinstance(m[0], int) else f"{sample} set {setting(*m[0])} {m[1]}"))
        lines = lines[:len({**DRY, **settings})] + [text for _, text in sorted(lines[len({**DRY, **settings}):], key=lambda x: x[0])]
        (tmp_path / "in").write_text("\n".join([*lines, f"{int(seconds * rate)} end"]))
        said = built("play_band", tmp_path / "in", tmp_path / "out", rate, block, *map(path, names))
        return np.fromfile(tmp_path / "out").reshape(-1, 2).T, said
    return run


def heard(x, f, a=0.3, b=0.6, rate=RATE):
    """Cents between what sounds and a frequency."""
    found, _ = measure.pitch(x[int(a * rate):int(b * rate)], rate, f)
    return measure.cents(found, f)


def frequency(name, note):
    return instrument_file.read(path(name))[1].frequency(note)


def moved(said):
    return {int(k): float(v) for k, v in re.findall(r"moved (\d+) (\S+)", said)}


@pytest.mark.parametrize("rate", [44100, 48000, 96000, 192000])
def test_any_rate_plays_in_tune(play, rate):
    x, said = play(["trumpet_bb"], [(0.05, 0x90, 70, 100)], 0.7, rate=rate)
    assert abs(heard(x[0], frequency("trumpet_bb", 70), rate=rate)) < 8 and "faults 0" in said
    assert abs(int(re.search(r"latency (\d+)", said)[1]) / rate - 0.0015 - (0 if rate == 96000 else 0.00025)) < 0.0003        # 1.5 ms: the limiter


def test_the_size_of_the_blocks_changes_nothing(play):
    messages = [(0.05, 0x90, 60, 100), (0.4, 0x90, 64, 100), (0.41, 0x80, 60, 0), (0.7, 0x80, 64, 0)]
    a, b = (play(["horn_double"], messages, 1.0, block=n)[0][:, :45000] for n in (64, 1000))
    assert np.abs(a - b).max() < 0.02 * np.abs(a).max()


def test_each_musician_listens_to_its_channel(play):
    x, _ = play(["trumpet_bb", "tuba_bb"], [(0.0, 0x91, 41, 100)], 0.8, layout=0)
    assert abs(heard(x[1], frequency("tuba_bb", 41))) < 10 and np.std(x[1]) > 2 * np.std(x[0])      # the second one, on the right
    x, _ = play(["trumpet_bb", "tuba_bb"], [(0.0, 0x92, 41, 100)], 0.3)
    assert not x.any()


def test_unison_is_that_of_the_first_channel_with_octaves(play):
    x, said = play(["trumpet_bb", "tuba_bb"], [(0.0, 0x90, 72, 100)], 0.8, layout=0, unison=1)
    assert "refused 0" in said
    alone, _ = play(["trumpet_bb", "tuba_bb"], [(0.0, ("level", 1), -40), (0.0, 0x90, 72, 100)], 0.8, unison=1)
    assert abs(heard(alone[0], frequency("trumpet_bb", 72))) < 25
    low = instrument_file.read(path("tuba_bb"))[1].highest
    octave = min(n for n in (72 - 12 * k for k in range(1, 6)) if n <= low and n + 12 > low)
    assert abs(heard(x[1], frequency("tuba_bb", octave))) < 25
    assert not play(["trumpet_bb", "tuba_bb"], [(0.0, 0x91, 41, 100)], 0.3, unison=1)[0].any()


def starts(x):
    """s, when each side begins to sound."""
    return [np.flatnonzero(np.abs(row) > 0.05 * np.abs(row).max())[0] / RATE for row in x]


def test_humanisation_sets_musicians_apart(play):
    notes = [(0.5 * k, 0x90 if on else 0x80, 65, 100 if on else 0) for k in range(8) for on in (1,)] + [(0.5 * k + 0.35, 0x80, 65, 0) for k in range(8)]
    apart = {}
    for human in (0, 1, 3):
        x, _ = play(["trumpet_bb", "trumpet_bb"], notes, 4.0, layout=0, human=human, unison=1)
        apart[human] = np.std([np.subtract(*starts(x[:, int(0.5 * k * RATE):int((0.5 * k + 0.35) * RATE)])) for k in range(8)])
    assert apart[0] < 0.002 < apart[1] < apart[3] < 0.1


def test_the_first_to_play_is_on_time_and_one_alone_is_not_late(play):
    alone = [starts(play(["trumpet_bb"], [(0.1, 0x90, 65, 100)], 0.5, human=h)[0])[0] for h in (0, 3)]
    assert abs(alone[0] - alone[1]) < 1e-4 and 0.1 < alone[0] < 0.2


def test_round_robin(play):
    """No two notes alike, none far from the others."""
    notes = [m for k in range(6) for m in ((0.8 * k, 0x90, 65, 100), (0.8 * k + 0.3, 0x80, 65, 0))]

    def each(share):
        x = play(["trumpet_bb"], notes, 4.8, variation=share)[0][0]
        return np.array([x[int((0.8 * k) * RATE):int((0.8 * k + 0.3) * RATE)] for k in range(6)])

    level = [20 * np.log10(each(share).std(axis=1)) for share in (0, 1)]
    assert np.std(level[1]) > 3 * np.std(level[0]) and np.ptp(level[1]) < 4


def test_without_a_room_the_instruments_have_the_gains_of_python(play):
    """Each one plays alone: its level against that of the sound at 1 m."""
    gains = []
    for name, kind in (("trumpet_bb", "valved"), ("trombone_tenor", "slide"), ("horn_double", "horn"), ("tuba_bb", "tuba")):
        _, instrument, _ = instrument_file.read(path(name))
        pitch = (instrument.lowest + instrument.highest) // 2
        x, _ = play([name], [(0.0, 0x90, pitch, 64)], 0.9)
        gains.append(measure.level_db(x[0, int(0.5 * RATE):]) - instrument.level_db(pitch, 2) - BELLS[kind].dry_db)
    assert np.ptp(gains) < 0.6, gains


@pytest.mark.parametrize("name, pitch", [("trumpet_bb", 54), ("horn_double", 56), ("trombone_bass", 36), ("tuba_bb", 46)])
def test_loud_notes_keep_their_shape(play, name, pitch):
    """At the usual volume nothing is limited up to ff, even without a room; far above, a loud note gets softer but is not distorted."""
    full, loud, soft = (play([name], [(0.0, ("breath", 0), FF), (0.01, 0x90, pitch, 127)], 1.0, volume=v)[0] for v in (0, 12, -20))
    assert 0.3 < np.abs(full).max() < 0.97 and np.allclose(full, 10 * soft, atol=1e-9)
    assert np.abs(10 ** 1.6 * soft).max() > 1.2 and np.abs(loud).max() <= 0.97 + 1e-9
    held, whole = (x[0, int(0.3 * RATE):].reshape(-1, RATE // 20) for x in (loud, soft))      # in each twentieth of a second, the same wave, smaller
    share = np.sum(held * whole, axis=1, keepdims=True) / np.sum(whole ** 2, axis=1, keepdims=True)
    assert 10 * np.log10(np.mean((held - share * whole) ** 2) / np.mean(held ** 2)) < -30


@pytest.mark.parametrize("name", ["trumpet_bb", "horn_double", "trombone_tenor", "tuba_bb"])
def test_the_end_of_the_breath_is_louder_than_ff(play, name):
    _, instrument, _ = instrument_file.read(path(name))
    for pitch in np.linspace(instrument.lowest + 3, instrument.highest - 3, 4).astype(int):
        x, _ = play([name], [(0.0, ("breath", 0), FF), (0.01, 0x90, pitch, 100), (0.8, ("breath", 0), 1.0)], 1.6, volume=-20)
        ff, fff = (x[0, int(a * RATE):int((a + 0.25) * RATE)] for a in (0.5, 1.3))
        assert 20 * np.log10(np.std(fff) / np.std(ff)) == pytest.approx(6, abs=1)
        assert abs(heard(x[0], instrument.frequency(pitch), 1.3, 1.55)) < 8


def test_a_file_of_before_fff_stays_at_ff(built, tmp_path):
    old = {k: np.array(v) if isinstance(v, np.ndarray) else v for k, v in container.read(path("trumpet_bb")).items() if k != "notes/sink"}
    for k in ("pressure", "trim", "error_cents", "error_db", "centroid", "rise"):
        old[f"notes/{k}"] = old[f"notes/{k}"][:, :5]
    container.write(tmp_path / "old.vbinst", old)
    with pytest.raises(container.FileError, match="stops at ff"):
        instrument_file.read(tmp_path / "old.vbinst")
    out = []
    for file, breath in ((path("trumpet_bb"), FF), (tmp_path / "old.vbinst", FF), (tmp_path / "old.vbinst", 1.0)):
        (tmp_path / "in").write_text(f"0 control breath {breath}\n4800 on 65 100\n14000 end")
        built("play_performer", file, tmp_path / "in", tmp_path / "out", 0.5)
        out.append(np.std(np.fromfile(tmp_path / "out")[-20000:]))
    assert out[1] == pytest.approx(out[0], rel=0.05) and out[2] == pytest.approx(out[0], rel=0.05)


def test_controllers(play):
    x, said = play(["trumpet_bb"], [(0.0, 0x90, 65, 100), (0.6, 0xB0, 2, 127), (1.2, 0xB0, 2, 20), (1.8, 0xB0, 7, 0)], 2.4)
    loud = [np.std(x[0, int(t * RATE):int((t + 0.2) * RATE)]) for t in (0.35, 0.95, 1.55, 2.15)]
    assert loud[2] < loud[0] < loud[1] and loud[3] < 1e-6
    assert moved(said) == {setting("breath", 0): pytest.approx(20 / 127, abs=1e-5), setting("level", 0): -40}
    x, said = play(["trumpet_bb"], [(0.0, 0xB0, 2, 127), (0.1, 0xB0, 1, 60), (0.2, 0xB0, 121, 0)], 0.3)
    assert not x.any() and moved(said) == {setting("breath", 0): 0.6, setting("vibrato", 0): 0}         # the breath alone plays nothing


def test_the_wheel_bends(play):
    x, _ = play(["trumpet_bb"], [(0.0, 0xE0, 127, 127), (0.0, 0x90, 65, 100)], 0.8, bend=1)
    assert abs(heard(x[0], frequency("trumpet_bb", 65)) - 100) < 10


def test_key_switches(play):
    _, instrument, calibration = instrument_file.read(path("horn_double"))
    switches = usual_switches(Kit(instrument, calibration, (OPEN, *instrument.mutes, "stopped"), frozenset(), ()))
    x, said = play(["horn_double"], [(0.0, 0x90, switches["fall"], 100), (0.0, 0x90, switches["stopped"], 100), (0.05, 0x80, switches["fall"], 0)], 0.3)
    assert not x.any() and moved(said) == {setting("articulation", 0): 8, setting("mute", 0): 5}
    x, said = play(["horn_double", "trumpet_bb"], [(0.0, 0x90, switches["staccato"], 100)], 0.1, unison=1)
    assert moved(said) == {setting("articulation", 0): 3, setting("articulation", 1): 3}


def test_what_an_instrument_does_not_have_is_refused(play):
    x, said = play(["trumpet_bb"], [(0.0, 0x90, 100, 100)], 0.2)
    assert not x.any() and "refused 1 last 100 by 0" in said


@pytest.mark.parametrize("seed", [1, 2])
def test_the_thread_of_the_sound_takes_no_memory(built, seed):
    names = ("trumpet_bb", "horn_double", "trombone_tenor", "tuba_bb", "trombone_bass")
    with ThreadPoolExecutor() as pool:
        slow = pool.submit(built, "stress", 3, seed + 10, 44100, *map(path, names), kind="checked") if sys.platform == "linux" else None
        built("stress", 20, seed, 48000, *map(path, names))
        if slow:
            slow.result()


def test_python_never_uses_it():
    assert not [p for p in (ROOT / "python").rglob("*.py") if re.search(r"ctypes\.(CDLL|cdll)|pybind|cffi", p.read_text(encoding="utf-8"))]


def test_the_plugin_finds_the_instruments_and_offers_the_ensembles(built, tmp_path):
    shutil.copy(path("tuba_bb"), tmp_path / "été.vbinst")
    shutil.copy(path("horn_double"), tmp_path)
    (tmp_path / "broken.vbinst").write_bytes(b"nothing")
    lines = [line.split("|") for line in built("library", tmp_path, kind="checked").splitlines()]
    assert [x[1:] for x in lines if x[0] == "file"] == [
        ["été.vbinst", "Contrabass tuba in B flat"], ["horn_double.vbinst", "Horn 1"], ["broken.vbinst", "broken"]]
    library = Library()
    known = {}
    for name in [e.id for e in library.list("ensemble")]:
        preset = library.load("ensemble", name)
        p, seat = preset["parameters"], library.load("microphones", preset["references"]["microphones"])["parameters"]["array"]["position_m"]
        known[preset["name"]] = (p["layout"]["kind"], p["layout"]["spacing_m"], p["room"]["space"], seat[1], seat[2],
                                 [f"{m['instrument']}:{m['channel']}" for m in p["musicians"]])
    offered = {x[1]: (("line", "square", "arc", "two_rows")[int(x[2])], float(x[3]), (None, "small_room", "chamber_hall", "concert_hall", "church")[int(x[4])],
                      float(x[5]), float(x[6]), x[7].split()) for x in lines if x[0] == "ensemble"}
    assert offered.pop("One trumpet")[-1] == ["trumpet_bb:1"]
    assert offered == known
