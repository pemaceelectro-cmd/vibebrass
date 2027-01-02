"""The editors, driven like a person would. Needs a display: `xvfb-run python -m pytest tests/test_gui.py`."""
import gc
import copy
import json
from pathlib import Path

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

from vibebrass import audition  # noqa: E402
from vibebrass.acoustics.scene import ROOMS  # noqa: E402
from vibebrass.gui import editor as editor_module  # noqa: E402
from vibebrass.gui import play_tab as play_tab_module  # noqa: E402
from vibebrass.gui import widgets  # noqa: E402
from vibebrass.gui.app import App  # noqa: E402
from vibebrass.gui.history import History  # noqa: E402
from vibebrass.gui.sound import Worker  # noqa: E402
from vibebrass.gui.theme import ZOOMS  # noqa: E402
from vibebrass.presets import ensembles, fields, instruments  # noqa: E402
from vibebrass.presets.library import Library  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ("breath", "vibrato", "automatic vibrato", "vibrato rate", "brightness", "hand")


class FakeWorker:
    def __init__(self):
        self.requests, self.result = [], None

    def ask(self, request):
        self.requests.append(request)

    def answer(self):
        return self.result

    def forget(self):
        pass

    def close(self):
        pass


class FakeOutput:
    def __init__(self):
        self.played = []

    def play(self, sound):
        self.played.append(sound)

    def stop(self):
        pass


class FakeRemote:
    """The process that plays, for an instrument with two articulations."""

    def __init__(self):
        self.asked, self.pending, self.closed = [], [], False

    def ask(self, *request):
        self.asked.append(request)
        return True

    def answers(self):
        out, self.pending = self.pending, []
        return out

    def close(self):
        self.closed = True

    def ready(self, ready=("cup", "open", "straight")):
        table = {"what": "table", "mapping": {"channel": 0, "bend": 2.0, "controls": {}, "switches": {}},
                 "controls": {**dict.fromkeys(CONTROLS, 1), "volume": 7}, "switches": {"normal": 36, "fall": 37, "open": 38, "straight": 39, "cup": 40, "harmon": 41}}
        self.pending += [table, {"what": "loaded", "error": "", "id": "trumpet_bb", "kind": "valved", "lowest": 52, "highest": 84, "silent": (),
                                 "articulations": ("normal", "fall"), "bells": ("open", "straight", "cup", "harmon"), "ready": list(ready), "controls": CONTROLS},
                         {"what": "audio", "error": "", "device": "Speakers", "rate": 48000, "block": 256, "output_latency": 0.01, "latency": 0.016}]

    def last(self, name):
        return [r for r in self.asked if r[0] == name][-1]


@pytest.fixture
def swept():
    """Closed windows are collected here: in a thread of a later test, each variable of Tk would wait a second for a main loop."""
    yield
    gc.collect()


@pytest.fixture
def app(swept, tmp_path, monkeypatch):
    def unexpected(*a, **k):
        raise AssertionError("a dialog was opened")
    monkeypatch.setattr(editor_module.simpledialog, "askstring", unexpected)
    for name in ("askyesnocancel", "askyesno", "showerror"):
        monkeypatch.setattr(editor_module.messagebox, name, unexpected)
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    problems = []
    root.report_callback_exception = lambda *error: problems.append(error)
    app = App(root, Library(user=tmp_path / "presets"), FakeWorker(), FakeOutput(), zoom=100, remote=FakeRemote())
    root.geometry("800x600")
    settle(app)
    yield app
    try:
        root.destroy()
    except tk.TclError:                              # closed by the test
        pass
    assert not problems, problems


def settle(app):
    """Let the delayed drawings happen."""
    done = []
    app.root.after(editor_module.DELAY + 40, lambda: done.append(1))
    while not done:
        app.root.update()
    app.root.update()


def turn(app, k, id_=None):
    app.book.select(k)
    editor = app.editors[k]
    if id_:
        editor.open(app.library.load(editor.type, id_))
    settle(app)
    return editor


def row(form, *path):
    return next(r for f, r in form.rows.items() if f.path == path)


def type_in(form, path, text):
    r = row(form, *path)
    r.form.current = r                                      # as the focus does, which needs a window manager
    r.var.set(text)
    return r.commit()


# --- history, without a window

def test_history_undoes_redoes_and_merges_a_slider():
    h = History({"a": 0})
    for k in range(1, 5):
        h.change("a", {"a": k}, merge="a")
    assert h.doc == {"a": 4} and h.undo() == "a" and h.doc == {"a": 0}
    assert h.redo() == "a" and h.doc == {"a": 4} and h.redo() is None
    h.mark_saved()
    h.change("a", {"a": 5}, merge="a")
    assert h.dirty and h.undo() == "a" and not h.dirty              # the saved state is a step of its own
    h.undo()
    h.change("b", {"a": 9})
    assert h.dirty and h.undo() and h.dirty                        # the saved state is gone
    assert not h.change("same", {"a": 0})


def test_history_states_do_not_share_anything():
    doc = {"a": [1]}
    h = History(doc)
    doc["a"].append(2)
    changed = copy.deepcopy(h.doc)
    changed["a"].append(3)
    h.change("x", changed)
    changed["a"].append(4)
    assert h.doc == {"a": [1, 3]}
    h.undo()
    assert h.doc == {"a": [1]}


# --- values

def every_field(lib):
    for entry in lib.list("instrument"):
        doc = lib.load("instrument", entry.id)
        for _, group in instruments.fields(doc):
            for field in group:
                yield field, fields.get(doc["parameters"], field.path)
    for entry in lib.list("ensemble"):
        p = lib.load("ensemble", entry.id)["parameters"]
        for field in (*ensembles.ROOM, *ensembles.CONDUCTOR, *ensembles.PLACES, *ensembles.TOGETHER):
            yield field, fields.get(p, field.path)
        for row in p["musicians"]:
            for field in (*ensembles.MUSICIAN, *ensembles.STYLE):
                yield field, fields.get(row, field.path)


def test_every_value_can_be_typed_back_and_has_a_slider_place(tmp_path):
    count = 0
    for field, value in every_field(Library(user=tmp_path)):
        if value is None or field.kind in ("choice", "flag"):
            continue
        back = widgets.understood(field, widgets.written(field, value))
        if field.kind == "text":
            assert back == value
            continue
        assert back == pytest.approx(value, rel=1e-5, abs=1e-12)
        if np.isfinite(field.high):
            assert widgets.at_fraction(field, widgets.fraction(field, value)) == pytest.approx(value, rel=0.02, abs=0.51 if field.kind in ("whole", "note") else 1e-9)
            for end, limit in ((0, field.low), (100, field.high)):
                assert widgets.at_fraction(field, end) == pytest.approx(limit, rel=0.01, abs=1e-12)
                assert widgets.understood(field, widgets.written(field, limit)) == pytest.approx(limit, rel=1e-5, abs=1e-12)
        count += 1
    assert count > 300


def test_a_comma_is_a_decimal_point_and_nonsense_is_refused():
    f = instruments.BORE[1]
    assert widgets.understood(f, " 1,85 ") == pytest.approx(0.00185)
    for text in ("", "abc", "nan", "inf", "1e9", "-3"):
        with pytest.raises(fields.PresetError):
            widgets.understood(f, text)


@pytest.mark.parametrize("text, midi", [("A4", 69), ("c-1", 0), ("F#3", 54), ("Bb2", 46), ("60", 60)])
def test_note_names(text, midi):
    assert audition.note_number(text) == midi
    assert audition.note_number(audition.note_name(midi)) == midi


# --- the window

RADIUS = ("bore", "bell_radius_m")


def test_typing_undo_and_redo(app):
    e = turn(app, 0, "trumpet_bb")
    assert type_in(e.form, RADIUS, "65")
    settle(app)
    assert e.doc["parameters"]["bore"]["bell_radius_m"] == pytest.approx(0.065) and e.made.bore.bell_radius == pytest.approx(0.065)
    app.undo()
    assert e.made.bore.bell_radius == 0.0615 and row(e.form, *RADIUS).var.get() == "61.5"
    app.redo()
    assert e.made.bore.bell_radius == pytest.approx(0.065)


def test_a_refused_value_changes_nothing_and_says_why(app):
    e = turn(app, 0, "trumpet_bb")
    before = copy.deepcopy(e.doc)
    assert not type_in(e.form, RADIUS, "9999")
    assert "outside" in app.status.cget("text") and e.doc == before and e.history.at == 0
    assert not e.save()                                     # the wrong text is still in the entry
    row(e.form, *RADIUS).commit(leaving=True)
    assert row(e.form, *RADIUS).var.get() == "61.5"
    assert not type_in(e.form, ("playing", "lowest"), "C7") and "lowest note is above" in app.status.cget("text")


def test_a_slider_drag_is_one_step(app):
    e = turn(app, 0, "trumpet_bb")
    r = row(e.form, *RADIUS)
    r.form.new_gesture()
    for x in (12, 14, 16, 18):
        r._slid(str(x))
    settle(app)
    assert e.history.at == 1 and e.doc != app.library.load("instrument", "trumpet_bb")
    app.undo()
    assert e.doc == app.library.load("instrument", "trumpet_bb")


def test_a_factory_preset_is_saved_as_a_copy_and_then_in_place(app, monkeypatch):
    e = turn(app, 0, "trumpet_bb")
    type_in(e.form, RADIUS, "62")
    monkeypatch.setattr(editor_module.simpledialog, "askstring", lambda *a, **k: k["initialvalue"])
    assert e.save() and not e.history.dirty and e.doc["id"] not in ("", "trumpet_bb")
    type_in(e.form, RADIUS, "63")
    assert e.history.dirty and e.save()
    again = Library(user=app.library.user)
    assert again.load("instrument", e.doc["id"]) == e.doc
    # At once in the list of the ensembles
    other = turn(app, 1, "three_trumpets")
    choice = row(other.row, "instrument")
    choice.form.changed(choice.field, e.doc["id"])
    assert other.musicians[0]["instrument"] == e.doc["id"]
    app.play("phrase")
    assert set(app.worker.requests[-1].instruments) == {"trumpet_bb_2", "trumpet_bb_3", e.doc["id"]}


def test_leaving_unsaved_changes_asks(app, monkeypatch):
    e = turn(app, 0, "trumpet_bb")
    type_in(e.form, RADIUS, "62")
    asked = []
    monkeypatch.setattr(editor_module.messagebox, "askyesnocancel", lambda *a, **k: asked.append(1))
    e.menu.current(0)
    e._chosen(None)
    assert asked and e.doc["id"] == "trumpet_bb" and e.history.dirty
    app.close()                                             # cancelled too: the window stays
    assert app.root.winfo_exists() and len(asked) == 2


def test_a_click_on_the_intonation_chooses_a_note(app):
    for id_, said in (("trumpet_bb", "valves"), ("trombone_tenor", "position"), ("horn_double", "side"), ("tuba_bb", "valves")):
        e = turn(app, 0, id_)
        e._clicked(e.made.lowest + 0.3)
        assert said in e.facts.cget("text") and app.note.get() == audition.note_name(e.made.lowest)
        app.play("note")
        assert app.worker.requests[-1].note == e.made.lowest


def test_the_mutes_offered_are_those_of_the_instrument(app):
    e = turn(app, 0, "trumpet_bb")
    assert app.mute_ids == ["", "straight", "cup", "harmon", "plunger"]
    for name in app.mute_ids:                               # each has its drawing
        app.mute.current(app.mute_ids.index(name))
        app.mute.event_generate("<<ComboboxSelected>>")
        settle(app)
        app.play("phrase")
        assert app.worker.requests[-1].mute == name and e.bore.mute == name
    turn(app, 0, "horn_double")
    assert app.mute_ids == ["", "straight", "stopped"] and app.muted() == ""


@pytest.mark.parametrize("zoom", [100, ZOOMS[-1]])
def test_everything_can_be_reached_at_800_by_600(app, zoom):
    """Bars are inside the window without overlap, and the rest is inside scrolled frames."""
    app.set_zoom(zoom)
    for k in range(3):
        turn(app, k)
        assert (app.root.winfo_width(), app.root.winfo_height()) == (800, 600)
        for bar in (app.tools, app.listen):
            boxes = [(c.winfo_x(), c.winfo_y(), c.winfo_x() + c.winfo_width(), c.winfo_y() + c.winfo_height()) for c in bar.winfo_children()]
            assert all(0 <= a and c <= bar.winfo_width() and d <= bar.winfo_height() for a, _, c, d in boxes)
            for i, p in enumerate(boxes):
                assert all(p[2] <= q[0] or q[2] <= p[0] or p[3] <= q[1] or q[3] <= p[1] for q in boxes[i + 1:])
        book, listen = app.book, app.listen
        assert book.winfo_y() + book.winfo_height() <= listen.winfo_y() and app.status.winfo_y() + app.status.winfo_height() <= 600
        for pane in app.editors[k].panes.panes():
            frame = app.root.nametowidget(pane)
            assert frame.winfo_height() >= 60
            region = [float(v) for v in frame.canvas.cget("scrollregion").split()]
            assert region[2] >= frame.inside.winfo_reqwidth() and region[3] >= frame.inside.winfo_reqheight()


def test_every_preset_opens(app):
    for k, type_ in enumerate(("instrument", "ensemble", "microphones")):
        for entry in app.library.list(type_):
            editor = turn(app, k, entry.id)
            assert not editor.history.dirty
            assert app.status.cget("text") == ""


def test_files_given_to_someone_and_opened(app, tmp_path):
    e = turn(app, 1, "brass_quintet")
    assert e.write_file(tmp_path / "x.ensemble.json")
    given = json.loads((tmp_path / "x.ensemble.json").read_text(encoding="utf-8"))
    assert {d["type"] for d in given["embedded"]} == {"instrument", "microphones"}
    assert e.load_file(tmp_path / "x.ensemble.json") and e.doc == app.library.load("ensemble", "brass_quintet")
    next(d for d in given["embedded"] if d["id"] == "horn_double")["parameters"]["lips"]["quality"] = 15.0
    (tmp_path / "y.ensemble.json").write_text(json.dumps(given), encoding="utf-8")
    assert e.load_file(tmp_path / "y.ensemble.json")            # another horn under the same name: it gets its own
    horn = next(m["instrument"] for m in e.musicians if m["name"] == "Horn")
    assert horn != "horn_double" and app.library.load("instrument", horn)["parameters"]["lips"]["quality"] == 15.0
    (tmp_path / "bad.ensemble.json").write_text("[]")
    assert not e.load_file(tmp_path / "bad.ensemble.json") and "Cannot open" in app.status.cget("text")


# --- listening

def test_unsaved_changes_are_heard(app):
    e = turn(app, 0, "trumpet_bb")
    type_in(e.form, RADIUS, "60")
    app.layer.current(4)
    app.host.current(2)
    app.play("phrase")
    r = app.worker.requests[-1]
    assert r.instrument["parameters"]["bore"]["bell_radius_m"] == pytest.approx(0.06) and (r.layer, r.space, r.what) == (4.0, "concert_hall", "phrase")


def test_two_sounds_are_compared(app):
    turn(app, 0)
    for k in (1, 2):
        app.worker.result = (np.full(4, k), "one thing" if k == 2 else ""), None
        app.play("note")
        settle(app)
    assert app.status.cget("text") == "Playing. one thing"
    app.previous()
    app.previous()
    assert [int(x[0]) for x in app.output.played] == [1, 2, 1, 2]
    app.worker.result = None, "no luck"
    app.play("note")
    settle(app)
    assert app.status.cget("text") == "No luck" and len(app.output.played) == 4


def test_the_worker_answers_the_newest_request(app):
    import time
    e = turn(app, 0, "trumpet_bb")
    worker = Worker()
    try:
        worker.ask(e.request(None, "note", 200, 2.0, ""))
        worker.ask(e.request(None, "note", None, 2.0, "cup"))
        end = time.monotonic() + 90
        while (answer := worker.answer()) is None and time.monotonic() < end:
            time.sleep(0.05)
        (sound, remark), error = answer
        assert error is None and not remark and sound.dtype == np.float32 and np.max(np.abs(sound)) == pytest.approx(audition.PEAK)
        type_in(e.form, ("lips", "quality"), "11")                 # to be calibrated: it can be stopped, then the next one is answered
        worker.ask(e.request(None, "phrase", None, 2.0, ""))
        while worker.answer() is None and not worker.news and time.monotonic() < end:
            time.sleep(0.02)
        worker.forget()
        worker.ask(e.request(None, "note", 200, 2.0, ""))
        while (answer := worker.answer()) is None and time.monotonic() < end:
            time.sleep(0.05)
        assert "out of reach" in answer[1]
    finally:
        worker.close()


# --- ensembles and microphones

class At:
    """A place on a plan, for the mouse."""

    def __init__(self, plan, x, y):
        self.x, self.y = plan.at(x, y)


def drag(app, plan, start, end):
    plan._press(At(plan, *start))
    for part in (0.3, 0.6, 1.0):
        plan._drag(At(plan, *(a + part * (b - a) for a, b in zip(start, end))))
        app.root.update()
    plan._release(None)


def test_the_conductor_is_moved_on_the_plan(app):
    e = turn(app, 1, "four_horns")
    (x, y), before = e.scene.conductor, e.scene.players[0].position
    drag(app, e.plan, (x, y), (x + 1, y + 0.5))
    assert e.scene.conductor == pytest.approx((x + 1, y + 0.5), abs=0.03) and e.scene.players[0].position[0] == pytest.approx(before[0] + 1, abs=0.03)
    app.undo()                                       # the whole drag is one step
    assert not e.history.dirty
    seat = e.scene.players[2].position
    e.plan._press(At(e.plan, *seat[:2]))
    e.plan._release(None)
    assert e.at == 2 and row(e.row, "name").value == "Horn 3"


def test_musicians_are_added_changed_and_removed(app):
    e = turn(app, 1, "four_horns")
    for _ in range(4):
        e.buttons["Add"].invoke()
    assert len(e.scene.players) == 8 and sorted(m["channel"] for m in e.musicians) == list(range(1, 9))
    assert len({m["name"] for m in e.musicians}) == 8
    assert sorted(m["instrument"] for m in e.musicians) == sorted(["horn_double", "horn_double_2", "horn_double_3", "horn_double_4"] * 2)     # never one more often than another
    e.buttons["One channel each"].invoke()
    assert [m["channel"] for m in e.musicians] == list(range(1, 9))
    first = e.musicians[e.at]["name"]
    e.buttons["▲"].invoke()
    assert e.musicians[e.at]["name"] == first
    e.buttons["Remove"].invoke()
    assert len(e.musicians) == 7 and first not in [m["name"] for m in e.musicians]
    instrument = row(e.row, "instrument")
    instrument.form.changed(instrument.field, "tuba_bb")
    assert e.scene.players[e.at].kind == "tuba" and type_in(e.row, ("level_db",), "-3") and type_in(e.row, ("style", "vibrato_cents"), "12")
    assert type_in(e.row, ("channel",), "17") and not type_in(e.row, ("channel",), "0")


def test_an_ensemble_has_as_many_musicians_as_wanted(app):
    e = turn(app, 1, "four_horns")
    kind = row(e.form, "layout", "kind")
    kind.form.changed(kind.field, "arc")
    for _ in range(14):
        e.buttons["Add"].invoke()
    assert len(e.scene.players) == 18 and [m["channel"] for m in e.musicians].count(17) == 1
    settle(app)
    assert int(str(e.tree.cget("height"))) == 8 and e.tree.bbox(str(e.at))               # the list scrolls to the one that is selected


def test_the_way_of_playing_together(app):
    e = turn(app, 1, "three_trumpets")
    kind = row(e.form, "layout", "kind")
    kind.form.changed(kind.field, "arc")
    unison = row(e.form, "playing", "unison")
    unison.form.changed(unison.field, True)
    assert type_in(e.form, ("playing", "human"), "2")
    app.play("phrase")
    p = app.worker.requests[-1].ensemble["parameters"]
    assert p["layout"]["kind"] == "arc" and p["playing"]["unison"] is True and p["playing"]["human"] == 2


def test_the_room_can_be_changed(app):
    e = turn(app, 1, "four_horns")
    size = row(e.form, "room", "size_m", 2)
    assert type_in(e.form, ("room", "size_m", 2), "6") and e.scene.room.height == 6.0
    type_in(e.form, ("room", "size_m", 0), "3")
    assert "fit" in app.status.cget("text") and e.scene.room.width == 12.3 and size.value == 6
    space = row(e.form, "room", "space")
    space.entry.current(2)
    space._chosen(None)
    assert e.scene.room == ROOMS["concert_hall"]


def test_microphones_are_moved_turned_and_mixed(app):
    e = turn(app, 2, "hall_ortf")
    turn(app, 1, "brass_octet")
    turn(app, 2)
    assert len(e.scene.players) == 8 and not e.problem
    x, y = e.scene.conductor
    drag(app, e.plan, (x, y + 3), (x + 1, y + 2))
    assert e.array["position_m"] == pytest.approx([1.0, 2.0, 3.0], abs=0.05)
    next(b for b in e.buttons.winfo_children() if "each" in b.cget("text")).invoke()
    assert [s["name"] for s in e.spots] == [s.name for s in e.scene.players] and all(0 < s["delay_s"] < 0.03 for s in e.spots)
    e.tree.selection_set("3")
    settle(app)
    assert e.selected == 3 and type_in(e.row, ("gain_db",), "-3") and e.spots[1]["gain_db"] == -3
    mark = next(m for m in e.plan.marks if m.key == 1)
    u, v = e.plan._handle(mark)
    e.plan._press(type("E", (), {"x": u, "y": v}))
    a = e.plan.at(mark.x, mark.y)
    e.plan._drag(type("E", (), {"x": a[0] + 50, "y": a[1]}))
    e.plan._release(None)
    assert e.spots[1]["yaw_deg"] == 90
    kind = row(e.form, "array", "kind")
    kind.entry.current(6)
    kind._chosen(None)
    assert e.array["kind"] == "Mid-Side" and len(e.array["channels"]) == 2 and len(e.spots) == 8 and row(e.form, "array", "width")
    assert e.remove.instate(["!disabled"])
    e.remove.invoke()
    assert len(e.spots) == 7


def test_an_ensemble_is_heard_through_the_microphones_on_the_screen(app):
    turn(app, 1, "four_horns")
    e = turn(app, 2, "chamber_ortf")
    type_in(e.form, ("array", "gain_db"), "-2")
    app.play("phrase")
    r = app.worker.requests[-1]
    assert r.ensemble["id"] == "four_horns" and r.microphones["parameters"]["array"]["gain_db"] == -2 and set(r.instruments) == {"horn_double", "horn_double_2", "horn_double_3", "horn_double_4"}
    e.app.host.current(app.host_ids.index("brass_octet"))
    app.host.event_generate("<<ComboboxSelected>>")
    settle(app)
    assert len(e.scene.players) == 8
    q = turn(app, 1)
    app.host.current(2)
    app.play("note")
    assert app.worker.requests[-1].only == 1 and app.worker.requests[-1].microphones["id"] == q.doc["references"]["microphones"]


def test_microphones_outside_of_the_room_are_told(app):
    turn(app, 1, "four_horns")
    e = turn(app, 2, "chamber_ortf")
    assert type_in(e.form, ("array", "position_m", 2), "12")
    assert "do not fit" in e.problem
    app.play("phrase")
    assert not app.worker.requests and "do not fit" in app.status.cget("text")


# --- live playing

@pytest.fixture
def live(app):
    """The « Play » tab with an instrument that plays."""
    app.book.select(app.live)
    settle(app)
    app.live.remote.pending.append({"what": "devices", "outputs": ["Speakers (WASAPI)", "Speakers (MME)"], "inputs": ["Keys"], "problem": "", "midi_problem": ""})
    settle(app)
    app.live.toggle()
    app.live.remote.ready()
    settle(app)
    return app.live


def test_play_tab_starts_the_instrument_as_it_is_shown(app, live):
    remote = live.remote
    assert remote.asked[0] == ("devices",) and live.input.get() == "Keys"
    names = [r[0] for r in remote.asked]
    assert names.index("audio") < names.index("load") and remote.last("load")[1]["id"] == app.instrument.doc["id"]
    assert remote.last("midi") == ("midi", "Keys") and live.start.cget("text") == "■ Stop"
    app.instrument.edit("name", lambda doc: doc.update(name="Changed"))
    settle(app)
    assert live.start.cget("text") == "▶ Play the changes"
    app.undo()
    live.toggle()
    assert remote.asked[-1] == ("unload",) and live.start.cget("text") == "▶ Start"


def test_play_tab_fits_a_small_window(app, live):
    app.root.update()
    for widget in (live.start, live.keys, live.meter, live.block):
        assert widget.winfo_ismapped() and widget.winfo_rootx() + widget.winfo_width() <= app.root.winfo_rootx() + app.root.winfo_width() + 1
        assert widget.winfo_rooty() + widget.winfo_height() <= app.root.winfo_rooty() + app.root.winfo_height() + 1
    app.set_zoom(150)
    settle(app)
    app.set_zoom(100)


def test_virtual_keyboard(app, live):
    keys, remote = live.keys, live.remote
    assert (keys.low, keys.high) == (36, 84)
    box = keys.coords(keys.items[69])
    x, soft, loud = (box[0] + box[2]) / 2, 0.70 * box[3], 0.98 * box[3]
    assert keys.note_at(x, loud)[0] == 69 and keys.note_at(x, loud)[1] > keys.note_at(x, soft)[1]
    keys.event_generate("<ButtonPress-1>", x=int(x), y=int(loud))
    assert remote.last("play")[1:3] == ("on", 69) and 69 in keys.down
    other = keys.coords(keys.items[71])
    keys.event_generate("<B1-Motion>", x=int((other[0] + other[2]) / 2), y=int(loud))
    assert [r[1:3] for r in remote.asked[-2:]] == [("on", 71), ("off", 69)]
    keys.event_generate("<ButtonRelease-1>")
    assert remote.last("play")[1:] == ("off", 71) and not keys.down
    live.press(37, 90)                               # a silent key
    assert remote.last("play")[1:] == ("articulation", "fall") and live.chosen["articulation"].get() == "fall"


class Key:
    state = 0

    def __init__(self, widget, keysym):
        self.widget, self.keysym = widget, keysym


def test_keys_of_the_computer(app, live):
    remote = live.remote
    live.octave = 4
    live._key_down(Key(live, "a"))
    live._key_down(Key(live, "a"))                   # the system repeats it
    assert [r for r in remote.asked if r[:2] == ("play", "on")] == [("play", "on", 60, 90)]
    live._key_up(Key(live, "a"))
    live._key_down(Key(live, "a"))                   # as X11 repeats it
    settle(app)
    assert not [r for r in remote.asked if r[:2] == ("play", "off")]
    live._key_up(Key(live, "a"))
    settle(app)
    assert remote.last("play") == ("play", "off", 60)
    live._key_down(Key(live, "Prior"))
    live._key_down(Key(live, "q"))                   # the same key on a French keyboard
    assert remote.last("play")[2] == 72
    app.stop()
    assert remote.last("play") == ("play", "panic") and not live.typed
    count = len(remote.asked)
    live._key_down(Key(live.rows["control", "volume"][1], "a"))          # typing in an entry plays nothing
    app.book.select(0)
    settle(app)
    live._key_down(Key(app.editors[0], "a"))
    assert not [r for r in remote.asked[count:] if r[:2] == ("play", "on")]


def test_controls_learn_and_typed_controllers(app, live):
    remote = live.remote
    slider, entry, learn = live.rows["control", "breath"]
    slider.set(0.9)
    assert remote.last("play") == ("play", "control", "breath", 0.9)
    learn.invoke()
    assert remote.asked[-1] == ("learn", "control", "breath") and learn.cget("text") == "Waiting…"
    learn.invoke()
    assert remote.asked[-1] == ("learn", None, "breath")
    entry.delete(0, "end")
    entry.insert(0, "11")
    live._typed("control", "breath")
    assert remote.asked[-1] == ("assign", "control", "breath", 11)
    entry.delete(0, "end")
    entry.insert(0, "200")
    live._typed("control", "breath")
    assert remote.asked[-1] == ("assign", "control", "breath", 11) and "0 to 119" in app.status.cget("text")
    remote.pending.append({"what": "status", "playing": True, "load": 0.3, "top": 0.5, "xruns": 2, "late": 0, "peak": 0.1, "sounding": True, "refused": 1,
                           "faults": 0, "failure": "", "limited": 0, "recent": [("refused", 30)],
                           "notes": [("control", "breath", 0.2), ("on", 69, 80), ("articulation", "fall")]})
    count = len(remote.asked)
    live._poll()
    assert slider.get() == pytest.approx(0.2) and len(remote.asked) == count        # moved by the keyboard: not sent back
    assert 69 in live.keys.down and live.chosen["articulation"].get() == "fall"
    assert "Delay 16 ms" in live.meter.cget("text") and "Dropouts 2" in live.meter.cget("text")
    assert "not played" in app.status.cget("text")


def test_live_settings_are_kept(app, live, tmp_path):
    live.device.set("Speakers (MME)")
    live.block.set("128")
    live.channel.current(3)
    live._mapping()
    app.close()
    kept = json.loads((tmp_path / "preferences.json").read_text(encoding="utf-8"))["live"]
    assert (kept["device"], kept["block"], kept["input"], kept["mapping"]["channel"]) == ("Speakers (MME)", 128, "Keys", 3)
    assert live.remote.closed
    again = App(tk.Tk(), app.library, FakeWorker(), FakeOutput(), remote=FakeRemote())
    assert again.live.block.get() == "128" and again.live.mapping.channel == 3
    again.close()


def test_export_to_the_plugin(app, live, monkeypatch, tmp_path):
    asked, path = [], str(tmp_path / "mine.vbinst")
    monkeypatch.setattr(play_tab_module.filedialog, "asksaveasfilename", lambda **kw: asked.append(kw) or path)
    monkeypatch.setattr(play_tab_module, "FOLDER", tmp_path / "instruments")
    remote, doc = live.remote, app.instrument.doc
    live.export.invoke()
    assert asked[0]["initialdir"] == tmp_path / "instruments" and (tmp_path / "instruments").is_dir()
    assert asked[0]["initialfile"] == doc["id"] + ".vbinst"
    assert remote.last("export") == ("export", path, doc) and live.loaded is not None      # it goes on playing
    assert live.export.instate(["disabled"]) and live.start.instate(["disabled"])
    remote.pending.append({"what": "exported", "path": path, "error": "", "size": 560000})
    settle(app)
    assert live.export.instate(["!disabled"]) and live.start.instate(["!disabled"]) and "0.6 MB" in app.status.cget("text")
    app.instrument.edit("name", lambda doc: doc.update(name="Changed"))
    settle(app)
    live.export.invoke()                             # not the one that plays: it is prepared in silence
    assert remote.asked[-2:-1] == [("unload",)] and remote.last("export")[2]["name"] == "Changed" and live.loaded is None
    remote.pending.append({"what": "exported", "path": path, "error": "no room on the disk"})
    settle(app)
    assert "no room on the disk" in app.status.cget("text") and not live.exporting
    monkeypatch.setattr(play_tab_module.filedialog, "asksaveasfilename", lambda **kw: "")
    count = len(remote.asked)
    live.export.invoke()
    assert not any(r[0] == "export" for r in remote.asked[count:]) and not live.exporting


def test_play_tab_says_what_went_wrong(app, live):
    live.remote.pending += [{"what": "audio", "error": "the audio output cannot be opened: busy"}]
    settle(app)
    assert "busy" in app.status.cget("text") and live.meter.cget("text") == "No sound"
    live.remote.pending += [{"what": "gone"}]
    settle(app)
    assert live.loaded is None and live.start.cget("text") == "▶ Start"


def test_a_mute_that_is_not_ready_is_prepared_first(app, live):
    remote = live.remote
    live.press(40, 90)
    assert remote.last("play")[1:] == ("bell", "cup")
    live.press(41, 90)
    assert remote.last("load")[2] == ("harmon",) and live.loaded is None
    remote.ready(("cup", "open", "straight", "harmon"))
    settle(app)
    assert remote.last("play")[1:] == ("bell", "harmon") and live.chosen["bell"].get() == "harmon"


def test_the_breath_starts_in_the_middle(app, live):
    assert live.rows["control", "breath"][0].get() == pytest.approx(0.6) and ("play", "control", "breath", 0.6) in live.remote.asked
    assert all(live.rows["control", name][1] is not None for name in (*CONTROLS, "volume"))         # each has its controller


def test_a_bar_shows_how_far_the_work_is(app):
    from vibebrass.progress import Step
    assert not app.bar.winfo_manager()
    app.play("phrase")
    assert app.bar.winfo_manager() and str(app.bar.cget("mode")) == "indeterminate"
    app.worker.news = Step("Passage 2 of 5 played", 0.4)
    settle(app)
    assert str(app.bar.cget("mode")) == "determinate" and app.bar.cget("value") == pytest.approx(40) and app.percent.cget("text") == "40 %"
    assert app.status.cget("text") == "Passage 2 of 5 played…"
    app.stop()
    assert not app.bar.winfo_manager() and not app.percent.winfo_manager()
    app.live.wanted = "x"                            # an instrument being prepared
    app.live._on_progress({"what": "progress", "text": "1 of 6 notes", "share": 0.1})
    assert app.bar.cget("value") == pytest.approx(10) and "1 of 6 notes" in app.status.cget("text")
    app.live.wanted = None
    app.error("No room")
    assert not app.bar.winfo_manager()
    app.live._on_progress({"what": "progress", "text": "late", "share": 0.2})
    assert app.status.cget("text") == "No room"


# --- the score

@pytest.fixture
def score_tab(app):
    app.score.worker = FakeWorker()
    app.book.select(app.score)
    app.score.load(ROOT / "scores" / "quintet_fanfare.musicxml")
    settle(app)
    return app.score


def test_a_score_gives_one_musician_per_line(app, score_tab):
    tab = score_tab
    assert "12 bars" in app.status.cget("text") and tab.title.cget("text").startswith("Fanfare for five")
    asked = tab.request()
    assert asked.desks == (1, 2, 3, 4, 5) and not asked.tracks and not asked.dry
    assert [m["instrument"] for m in asked.ensemble["parameters"]["musicians"]] == ["trumpet_bb", "trumpet_bb_2", "horn_double", "trombone_tenor", "tuba_bb"]
    tab.toggle([1])
    tab.tree.selection_set("2")
    settle(app)
    tab.instrument.current([e.id for e in tab.entries].index("horn_double"))
    tab._instrument_chosen()
    tab.room.set("No room (dry)")
    tab.first.insert(0, "5")
    asked = tab.request("x.wav")
    assert asked.desks == (2, 3, 4, 5) and asked.dry and asked.tracks and asked.reading.first == "5"
    assert [(m["instrument"], m["channel"]) for m in asked.ensemble["parameters"]["musicians"]][0] == ("horn_double", 1)
    tab.speed.delete(0, "end")
    tab.speed.insert(0, "5000")
    tab.play()
    assert "Speed" in app.status.cget("text") and not tab.worker.requests
    tab.toggle([2, 3, 4, 5])
    assert tab.listen.instate(["disabled"]) and tab.wav.instate(["disabled"])


def test_a_whole_brass_section_plays(app, score_tab, tmp_path):
    names = [*(f"Trompette {k}" for k in (1, 2, 3)), *(f"Cor {k}" for k in (1, 2, 3, 4)), "Trombone ténor 1", "Trombone ténor 2", "Trombone basse", "Tuba", "Flûte"]
    listed = "".join(f'<score-part id="P{k}"><part-name>{name}</part-name></score-part>' for k, name in enumerate(names))
    bar = '<measure number="1"><note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration></note></measure>'
    path = tmp_path / "orchestra.musicxml"
    path.write_text(f"<score-partwise><part-list>{listed}</part-list>" + "".join(f'<part id="P{k}">{bar}</part>' for k in range(len(names))) + "</score-partwise>", encoding="utf-8")
    tab = score_tab
    tab.load(path)
    assert len(tab.request().desks) == 11
    tab.toggle([12])
    assert len(tab.request().ensemble["parameters"]["musicians"]) == 12
    tab.toggle([12])
    tab.to_ensemble()
    settle(app)
    assert len(app.ensemble.scene.players) == 11
    app.ensemble.history.mark_saved(app.ensemble.doc)


def test_the_ensemble_tab_can_play_the_score(app, score_tab):
    tab = score_tab
    tab.to_ensemble()
    settle(app)
    assert app.current is app.ensemble and app.ensemble.doc["name"] == "Fanfare for five" and app.ensemble.history.dirty
    app.ensemble.edit("Level", lambda doc: doc["parameters"]["musicians"][0].update(level_db=-6.0))
    app.book.select(tab)
    settle(app)
    assert tab.request().ensemble["parameters"]["musicians"][0]["level_db"] == -6.0
    assert tab.room.instate(["disabled"]) and tab.give.instate(["disabled"])
    app.ensemble.history.mark_saved(app.ensemble.doc)


def test_a_score_is_heard_then_written(app, score_tab, monkeypatch, tmp_path):
    from vibebrass.gui import score_tab as module
    from vibebrass.notation.render import Result
    tab = score_tab
    tab.play()
    assert tab.asked and tab.listen.instate(["disabled"]) and app.bar.winfo_manager()
    tab.worker.result = Result(np.zeros((10, 2)), 3.0, 12, {"Tuba": [24]}), None
    settle(app)
    settle(app)
    assert len(app.output.played) == 1 and "Tuba C1" in app.status.cget("text") and not tab.asked
    monkeypatch.setattr(module.filedialog, "asksaveasfilename", lambda **kw: str(tmp_path / "f.wav"))
    tab.worker.result = Result(None, 3.0, 12, files=["f.wav", "a.wav", "b.wav"]), None
    tab.create()
    assert tab.worker.requests[-1].target == str(tmp_path / "f.wav") and tab.worker.requests[-1].tracks
    settle(app)
    settle(app)
    assert "f.wav written with 2 tracks" in app.status.cget("text")
    tab.worker.result = None
    tab.play()
    app.stop()
    assert not tab.asked and tab.listen.instate(["!disabled"])
    tab.load(tmp_path / "missing.xml")
    assert "was not opened" in app.status.cget("text") and len(tab.desks) == 5
