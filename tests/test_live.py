"""Presets that are listened to, calibrated on demand, and played live."""
import copy
import json

import numpy as np
import pytest

from vibebrass import audition, wav
from vibebrass.audition import EnsembleRequest, Listener, Request
from vibebrass.calibration import measure
from vibebrass.calibration.bank import Bank, digests
from vibebrass.dsp.air_column import FS
from vibebrass.live import engine as engine_module
from vibebrass.live.engine import Engine
from vibebrass.live.limiter import Limiter
from vibebrass.live.kit import ARTICULATIONS, load
from vibebrass.live.midi import CONTROLS, Mapping, Translator, usual_switches
from vibebrass.live.player import LivePlayer, tables
from vibebrass.live.server import Server
from vibebrass.model.instrument import OutOfRange
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import instrument_file
from vibebrass.presets import ensembles
from vibebrass.presets.fields import PresetError
from vibebrass.presets.library import Library

LIBRARY = Library(user="/nonexistent")
KINDS = ("trumpet_bb", "trombone_tenor", "horn_double", "tuba_bb")


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return Bank(tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def kits(bank):
    made = {id_: load(bank, LIBRARY.load("instrument", id_)) for id_ in KINDS}
    return {id_: (kit, tables(kit)) for id_, kit in made.items()}


def changed(id_="trumpet_bb", group="bore", name="bell_radius_m", by=1.02):
    doc = LIBRARY.load("instrument", id_)
    doc["parameters"][group][name] *= by
    return doc


# --- calibration on demand

def test_the_given_instruments_need_no_calibration(bank):
    for entry in LIBRARY.list("instrument"):
        doc = LIBRARY.load("instrument", entry.id)
        told = []
        ready = bank.ready(doc, mutes=tuple(doc["parameters"]["mutes"]), every=True, tell=told.append)
        assert not told and not ready.silent
        assert np.array_equal(ready.calibration.trim, instrument_file.read(bank.files / f"{entry.id}.vbinst")[2].trim)


def test_only_what_changes_the_sound_of_the_tube_asks_for_a_new_calibration():
    doc = LIBRARY.load("instrument", "trumpet_bb")
    quiet = copy.deepcopy(doc)
    quiet["name"], quiet["parameters"]["sound"]["valve_noise_db"] = "Mine", 10.0
    assert digests(quiet) == digests(doc)
    cup = copy.deepcopy(doc)
    cup["parameters"]["mutes"]["cup"]["cup_gap_m"] *= 1.1
    assert [k for k, v in digests(cup).items() if v != digests(doc)[k]] == ["cup"]
    assert not set(digests(changed()).values()) & set(digests(doc).values())


def test_a_changed_instrument_is_calibrated_once_and_plays_in_tune(tmp_path):
    doc, told = changed(), []
    ready = Bank(tmp_path).ready(doc, {60, 67}, tell=told.append)
    assert told[-1].share == 1 and not ready.silent
    for note in (60, 67):
        out, refused = Player(ready.instrument, ready.calibration).render([Note(0, 1.2, note)], tail=0.1)
        f = ready.instrument.frequency(note)
        assert not refused and abs(measure.cents(measure.pitch(out[int(0.6 * FS):int(1.0 * FS)], FS, f)[0], f)) < 12
    with pytest.raises(OutOfRange):                         # it was not asked for
        Player(ready.instrument, ready.calibration)._row(Note(0, 1, 62))
    told.clear()
    again = Bank(tmp_path).ready(doc, {60, 67}, tell=told.append)
    assert not told and np.array_equal(again.calibration.pressure, ready.calibration.pressure)


def test_a_damaged_cache_is_made_again(tmp_path):
    doc = changed(by=1.01)
    Bank(tmp_path).ready(doc, {60})
    for path in tmp_path.glob("*.npz"):
        path.write_bytes(b"nothing")
    assert Bank(tmp_path).ready(doc, {60}).calibration.pressure.max() > 0


# --- listening

def test_notes_and_phrases_of_each_instrument(bank):
    listener = Listener(bank)
    for id_ in KINDS:
        doc = LIBRARY.load("instrument", id_)
        for request in (Request(doc), Request(doc, "phrase", layer=3.0, mute="straight")):
            sound, remark = listener.render(request)
            assert sound.ndim == 1 and np.max(np.abs(sound)) == pytest.approx(audition.PEAK) and not remark
    horn = LIBRARY.load("instrument", "horn_double")
    sound, _ = listener.render(Request(horn, "note", mute="stopped", space="church", microphones=LIBRARY.load("microphones", "chamber_ortf")))
    assert sound.shape[1] == 2
    with pytest.raises(PresetError, match="out of reach"):
        listener.render(Request(horn, "note", note=100))


def test_notes_are_heard_without_vibrato(bank):
    sound, _ = Listener(bank).render(Request(LIBRARY.load("instrument", "trumpet_bb")))
    t = np.arange(1.0, 1.85, 0.01)
    cents = [measure.cents(measure.pitch(sound[int(x * wav.RATE):int((x + 0.05) * wav.RATE)], wav.RATE, 233.0)[0], 233.0) for x in t]
    assert 2 * abs(np.mean((cents - np.mean(cents)) * np.exp(-2j * np.pi * Style().vibrato_hz * t))) < 3


@pytest.mark.parametrize("entry", [e.id for e in LIBRARY.list("ensemble")])
def test_every_ensemble_plays(bank, entry):
    doc = LIBRARY.load("ensemble", entry)
    scene = LIBRARY.build(doc)
    assert len(scene.players) == len(doc["parameters"]["musicians"])
    request = EnsembleRequest(doc, {k: LIBRARY.load("instrument", k) for k in ensembles.instruments_of(doc)}, LIBRARY.load("microphones", ensembles.microphones_of(doc)), "note")
    sound, remark = Listener(bank).render(request)
    assert sound.shape[1] == 2 and not remark


def test_another_mix_does_not_play_again(bank):
    doc = LIBRARY.load("ensemble", "two_trombones")
    request = lambda d, **kw: EnsembleRequest(d, {k: LIBRARY.load("instrument", k) for k in ensembles.instruments_of(d)}, LIBRARY.load("microphones", "chamber_ortf"), "note", **kw)
    listener, told = Listener(bank), []
    one, _ = listener.render(request(doc), told.append)
    louder = copy.deepcopy(doc)
    louder["parameters"]["musicians"][0].update(level_db=6.0, name="Other")
    louder["parameters"]["layout"]["spacing_m"] = 2.5
    told.clear()
    two, _ = listener.render(request(louder), told.append)
    listener.render(request(doc, only=1), told.append)
    assert len(listener.kept) == 1 and not any("play" in t for t in told) and not np.array_equal(one, two)
    louder["parameters"]["playing"]["unison"] = True
    listener.render(request(louder), told.append)
    assert len(listener.kept) == 2


@pytest.mark.parametrize("change, words", [
    (lambda p: p["musicians"].clear(), "at least one"), (lambda p: p["musicians"].extend(p["musicians"] * 20), "larger room"), (lambda p: p["room"]["size_m"].__setitem__(0, 3.0), "fit"),
    (lambda p: p["playing"].update(human=9), "Humanisation"), (lambda p: p["musicians"][0].update(channel=0), "Channel"), (lambda p: p["layout"].update(kind="star"), "Layout"),
    (lambda p: p.pop("room"), "missing"), (lambda p: p["musicians"][0].pop("style"), "missing")])
def test_an_ensemble_that_cannot_be_says_why(change, words):
    doc = LIBRARY.load("ensemble", "two_trombones")
    change(doc["parameters"])
    with pytest.raises(PresetError, match=words):
        LIBRARY.build(doc)


# --- the live player

def live(kit, events, seconds):
    """Pressure at 1 m. events: (s, method, arguments...)."""
    player, out = LivePlayer(*kit), []
    for at, what, *rest in events:
        if int(at * 6000) > player.t:
            out.append(player.run(int(at * 6000) - player.t))
        setattr(player, what, *rest) if what in ("bell", "articulation") else getattr(player, what)(*rest)
    out.append(player.run(int(seconds * 6000) - player.t))
    return np.concatenate(out), player


def pitch(x, start, stop, f):
    found, steady = measure.pitch(x[int(start * FS):int(stop * FS)], FS, f)
    return measure.cents(max(found, 1.0), f) if steady > 0.8 else np.inf


def level(x, start, stop):
    return measure.level_db(x[int(start * FS):int(stop * FS)])


@pytest.mark.parametrize("id_", KINDS)
def test_live_notes_are_those_of_the_reference(kits, id_):
    kit, _ = kits[id_]
    i = kit.instrument
    for note in np.linspace(i.lowest, i.highest, 5).astype(int):
        x, _ = live(kits[id_], [(0, "note_on", int(note), 64)], 1.3)
        y, _ = Player(i, kit.calibration).render([Note(0, 1.4, int(note), 2.0)])
        assert abs(pitch(x, 0.8, 1.2, i.frequency(int(note)))) < 20
        assert level(x, 0.8, 1.2) == pytest.approx(level(y, 0.8, 1.2), abs=1.0)


@pytest.mark.parametrize("id_", KINDS)
def test_two_keys_that_overlap_are_slurred_and_the_first_comes_back(kits, id_):
    i = kits[id_][0].instrument
    low = (i.lowest + i.highest) // 2
    x, player = live(kits[id_], [(0, "note_on", low, 90), (0.6, "note_on", low + 3, 90), (1.3, "note_off", low + 3)], 2.0)
    assert abs(pitch(x, 0.9, 1.25, i.frequency(low + 3))) < 25 and abs(pitch(x, 1.6, 1.95, i.frequency(low))) < 25
    assert min(level(x, t, t + 0.03) for t in np.arange(0.4, 1.9, 0.03)) > level(x, 0.4, 0.55) - 25
    assert player.sounding
    player.note_off(low)
    tail = player.run(3000)
    assert not player.sounding and np.max(np.abs(tail[-2000:])) < 0.02 * np.max(np.abs(x))


def test_the_breath_is_medium_until_it_moves(kits):
    kit = kits["trumpet_bb"]
    soft, loud = (live(kit, [(0, "note_on", 65, v)], 1.2)[0] for v in (20, 120))
    assert level(soft, 0.8, 1.1) == pytest.approx(level(loud, 0.8, 1.1), abs=0.3) and level(soft, 0.8, 1.1) == pytest.approx(kit[0].instrument.level_db(65, 2), abs=2.5)
    x, player = live(kit, [(0, "note_on", 65, 90), (0.8, "control", "breath", 1.0), (1.6, "control", "breath", 0.0)], 2.4)
    assert level(x, 1.3, 1.55) > level(x, 0.5, 0.75) + 8 and level(x, 2.2, 2.35) < level(x, 0.5, 0.75) - 40
    player.forget_breath()                                  # as a controller that is reset
    back = player.run(6000)
    assert level(back, 0.7, 1.0) == pytest.approx(level(x, 0.5, 0.75), abs=1.0)
    silence, _ = live(kit, [(0, "control", "breath", 1.0)], 0.5)
    assert not silence.any()                                # the breath never starts a note


def test_a_loud_sound_keeps_its_shape():
    """The limiter makes it softer, just before the peaks and on both sides at once; below the ceiling it only delays."""
    t = np.arange(48000) / 48000
    wave = np.sin(2 * np.pi * 110 * t) * np.interp(t, [0, 0.3, 0.301, 0.6, 0.601, 1], [0.5, 0.5, 3, 3, 0.5, 0.5])
    x, limiter = np.stack([wave, 0.5 * wave]), Limiter(48000)
    out = x.copy()
    softer = sum(limiter.process(part) for part in np.split(out, [100, 5000, 20000], axis=1))
    late = len(limiter.gains)
    assert np.allclose(out[:, late:14000], x[:, :14000 - late]) and np.abs(out).max() <= 0.97 + 1e-9 and softer > 14000
    assert np.allclose(out[1], 0.5 * out[0])
    held, whole = out[0, 20000 + late:28000], x[0, 20000:28000 - late]
    assert np.sqrt(np.mean((held - whole * (held @ whole) / (whole @ whole)) ** 2)) < 0.01 * np.std(held)
    assert np.allclose(out[0, -1000:], x[0, -1000 - late:-late], atol=0.05)


def test_vibrato_is_off_until_it_is_asked_for(kits):
    kit = kits["trumpet_bb"]
    f = kit[0].instrument.frequency(69)

    def swing(events):
        x, _ = live(kit, [(0, "note_on", 69, 90), *events], 2.0)
        return np.ptp([pitch(x, t, t + 0.05, f) for t in np.arange(1.0, 1.9, 0.02)])
    still, wheel, automatic = swing([]), swing([(0.3, "control", "vibrato", 1.0)]), swing([(0.0, "control", "automatic vibrato", 1.0)])
    assert still < 15 and wheel > 45 and still + 8 < automatic < wheel


def test_short_and_bent_notes(kits):
    kit, _ = kits["trumpet_bb"]
    i, note = kit.instrument, 67
    f = i.frequency(note)
    for name, longest in (("staccato", 0.35), ("staccatissimo", 0.30)):       # however long the key is held
        x, player = live(kits["trumpet_bb"], [(0, "articulation", name), (0, "note_on", note, 90)], 1.0)
        assert level(x, 0.05, 0.12) > 70 and level(x, longest, 0.9) < level(x, 0.05, 0.12) - 30 and not player.sounding
    x, _ = live(kits["trumpet_bb"], [(0, "articulation", "scoop"), (0, "note_on", note, 90)], 1.2)
    assert pitch(x, 0.05, 0.09, f * 2 ** (-2 / 12)) < 80 and abs(pitch(x, 0.8, 1.1, f)) < 20
    x, player = live(kits["trumpet_bb"], [(0, "articulation", "fall"), (0, "note_on", note, 90), (0.8, "note_off", note)], 1.6)
    assert abs(pitch(x, 0.5, 0.75, f)) < 20 and level(x, 0.85, 0.95) > 70 and not player.sounding


@pytest.mark.parametrize("id_, note, semitones, least", [
    ("trumpet_bb", 62, -2, 3.0), ("trumpet_bb", 74, 2, 3.0), ("horn_double", 60, -2, 3.0), ("horn_double", 68, 2, 3.0), ("tuba_bb", 41, -2, 3.0),
    ("trombone_tenor", 58, -2, None), ("trombone_tenor", 58, 2, 3.0), ("trombone_tenor", 56, 2, None), ("trombone_tenor", 36, -2, 1.5)])
def test_the_wheel_moves_the_slide_or_else_the_lips(kits, id_, note, semitones, least):
    """Bent by the lips, a note is softer, by `least` dB or more. The slide does not go further than it can."""
    kit, _ = kits[id_]
    f = kit.instrument.frequency(note)
    x, player = live(kits[id_], [(0, "note_on", note, 80), (0.8, "bend", semitones)], 1.6)
    heard = pitch(x, 1.2, 1.55, f * 2 ** (semitones / 12)) - pitch(x, 0.45, 0.75, f)
    assert abs(heard) < 25
    softer = level(x, 0.45, 0.75) - level(x, 1.2, 1.55)
    assert abs(softer) < 2 if least is None else least < softer < 11
    if kit.kind == "slide":
        assert -1e-9 <= kit.instrument.slide(player.held[0]) + player.travel <= kit.instrument.slide_length + 1e-9


def test_mutes_and_notes_out_of_reach(kits):
    trumpet, horn = kits["trumpet_bb"], kits["horn_double"]
    open_, muted = (live(trumpet, [(0, "bell", b), (0, "note_on", 67, 90)], 1.2)[0] for b in ("open", "straight"))
    assert level(muted, 0.8, 1.1) < level(open_, 0.8, 1.1) - 4
    player = LivePlayer(*trumpet)
    assert not player.note_on(30, 90) and not player.sounding and player.note_on(60, 90)
    player = LivePlayer(*horn)
    player.bell = "stopped"
    assert not player.note_on(40, 90) and player.note_on(60, 90)


def test_blocks_of_any_size_give_the_same_sound(kits):
    events = [("on", 65, 90)]
    whole = []
    for sizes in ((480,), (64, 480, 33, 7)):
        engine, out = Engine(kits["trumpet_bb"][0], 96000), []
        engine.tell(events[0])
        while sum(map(len, out)) < 24000:
            block = np.zeros((sizes[len(out) % len(sizes)], 2))
            engine.process(block)
            out.append(block.copy())
        whole.append(np.concatenate(out)[:24000, 0])
        assert not engine.faults
    # The controls are smoothed by block, so they differ a little.
    assert np.sqrt(np.mean((whole[0] - whole[1]) ** 2)) < 0.1 * np.sqrt(np.mean(whole[0] ** 2))


@pytest.mark.parametrize("id_", KINDS)
def test_keys_struck_at_random_never_break_the_player(kits, id_):
    kit, rng = kits[id_][0], np.random.default_rng(4)
    engine, block, top = Engine(kit, 48000), np.zeros((256, 2)), 0.0
    names = [("articulation", a) for a in ARTICULATIONS] + [("bell", b) for b in kit.bells]
    for _ in range(700):
        now = []
        for _ in range(rng.integers(0, 3)):
            note = int(rng.integers(kit.lowest - 1, kit.highest + 2))
            now.append((int(rng.integers(256)), [("on", note, int(rng.integers(1, 128))), ("off", note), names[rng.integers(len(names))],
                                                 ("control", kit.controls[rng.integers(len(kit.controls))], float(rng.random())), ("bend", float(rng.uniform(-2, 2)))][rng.integers(5)]))
        engine.process(block, now)
        top = max(top, float(np.abs(block).max()))
    assert not engine.faults, engine.failure
    assert 0.05 < top <= 1.0
    engine.tell(("panic",))
    for _ in range(400):
        engine.process(block)
    assert not engine.sounding and np.abs(block).max() < 1e-4


def test_the_sound_goes_on_after_a_fault(kits, monkeypatch):
    engine, block = Engine(kits["trumpet_bb"][0], 48000), np.zeros((256, 2))
    engine.tell(("control", "breath", 0.9))
    engine.tell(("on", 65, 90))
    engine.process(block)
    monkeypatch.setattr(engine.player, "run", lambda hops: np.full(16 * hops, np.nan))
    engine.process(block)
    assert engine.faults == 1 and not block.any() and engine.player.want["breath"] == 0.9
    engine.tell(("on", 65, 90))
    for _ in range(20):
        engine.process(block)
    assert engine.faults == 1 and block.any()


# --- MIDI

def test_every_controller_can_be_changed(kits):
    kit = kits["trumpet_bb"][0]
    t = Translator(Mapping(), kit)
    for name, number in CONTROLS.items():
        if number is not None and name != "volume":
            assert t.feed(0xB0, number, 127) == [("control", name, 1.0)]
    for k, name in enumerate(kit.controls):
        t.assign("control", name, 20 + k)
        assert t.feed(0xB3, 20 + k, 0) == [("control", name, 0.0)]
    assert not t.feed(0xB0, CONTROLS["breath"], 64)
    t.learn("control", "breath")
    assert not t.feed(0xB0, 11, 64) and t.learned == ("control", "breath", 11) and t.feed(0xB0, 11, 127) == [("control", "breath", 1.0)]
    again = Translator(Mapping.from_dict(json.loads(json.dumps(t.mapping.as_dict()))), kit)
    assert again.feed(0xB0, 11, 127) == [("control", "breath", 1.0)] and again.feed(0xB0, 121, 0) == [("bend", 0.0), ("reset",)]


@pytest.mark.parametrize("id_", KINDS)
def test_silent_keys_are_beside_the_range(kits, id_):
    kit = kits[id_][0]
    switches = usual_switches(kit)
    assert len(set(switches.values())) == len(kit.articulations) + len(kit.bells) and not set(switches.values()) & set(range(kit.lowest, kit.highest + 1))
    assert all(24 <= n <= 108 for n in switches.values())
    t = Translator(Mapping(channel=2), kit)
    assert t.feed(0x91, switches["fall"], 90) == [("articulation", "fall")] and t.feed(0x91, switches["straight"], 90) == [("bell", "straight")]
    assert not t.feed(0x81, switches["fall"], 0) and t.feed(0x91, kit.lowest, 90) == [("on", kit.lowest, 90)] and not t.feed(0x90, kit.lowest, 90)


def test_damaged_preferences_are_left_out():
    m = Mapping.from_dict({"channel": 99, "bend": "x", "controls": {"breath": 11, "vibrato": 200, "other": 3}, "switches": {"valved": {"fall": 30, "doit": "x"}, "slide": 4}})
    assert (m.channel, m.bend, m.controls, m.switches) == (0, 2.0, {"breath": 11}, {"valved": {"fall": 30}})


# --- the process that plays

class Pipe:
    def __init__(self):
        self.sent = []

    def send(self, answer):
        self.sent.append(answer)

    def of(self, what):
        return [a for a in self.sent if a["what"] == what]


class Midi:
    problem = ""

    def names(self):
        return ["Keys"]

    def open(self, name):
        self.name = name

    close = names


class Sound:
    """As much of sounddevice as the server uses."""
    class default:
        device = (0, 0)

    @staticmethod
    def query_hostapis():
        return [{"name": "Test", "default_output_device": 0}]

    @staticmethod
    def query_devices(number=None):
        device = {"name": "Speakers", "hostapi": 0, "max_output_channels": 2}
        return [device] if number is None else device

    class OutputStream:
        def __init__(self, callback, **kw):
            self.callback, self.latency, self.active = callback, 0.01, False

        def start(self):
            self.active = True

        stop = close = lambda self: setattr(self, "active", False)


def test_the_server_plays_what_the_window_and_the_keyboard_ask(bank, tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "warm", lambda *a: None)
    pipe = Pipe()
    server = Server(pipe, Sound, Midi())
    server.bank = bank
    doc = LIBRARY.load("instrument", "trumpet_bb")
    server.do("load", doc)
    assert not pipe.of("loaded")[0]["error"] and set(pipe.of("loaded")[0]["ready"]) == {"open", "straight", "cup", "harmon", "plunger"}
    assert pipe.of("audio")[0]["error"] == "" and pipe.of("table")[0]["controls"]["breath"] == 2
    json.dumps(pipe.sent)                                   # plain values only
    out = np.zeros((256, 2), np.float32)
    status = type("S", (), {"output_underflow": False})
    server.do("play", "on", 65, 90)
    for _ in range(30):
        server.stream.callback(out, 256, None, status)
    assert np.abs(out).max() > 0.01 and server.status()["sounding"]
    server.heard(0x90, 30, 90, 0.0)
    server.stream.callback(out, 256, None, status)
    assert ("refused", 30) in server.status()["recent"]
    server.do("export", str(tmp_path / "x.vbinst"), doc)
    assert not pipe.of("exported")[0]["error"] and instrument_file.read(tmp_path / "x.vbinst")[0] == doc
    server.do("unload")
    assert server.stream is None and server.kit is None
