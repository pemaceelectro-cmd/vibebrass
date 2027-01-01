"""Ensembles: who plays, on which channel, where they stand, in which room, and how freely."""
from __future__ import annotations

import copy
import math
from dataclasses import replace
from tkinter import ttk

from ..acoustics.microphone import members
from ..audition import EnsembleRequest
from ..performance.ensemble import CHANNELS
from ..performance.stage import BELLS
from ..presets import ensembles, instruments
from ..presets.fields import Field, PresetError, get, put
from .editor import Editor
from .plan import COLOURS, Mark, Plan, yaw_of
from .theme import ACCENT
from .widgets import Form, Tip

LISTED = 8                       # musicians seen at once in the list


def request(library, doc, microphones=None, **kw):
    """The ensemble with all that it needs. microphones: a preset to use instead of its own."""
    parts = {id_: library.load("instrument", id_) for id_ in ensembles.instruments_of(doc)}
    return EnsembleRequest(copy.deepcopy(doc), parts, copy.deepcopy(microphones) or library.load("microphones", ensembles.microphones_of(doc)), **kw)


def seat_marks(scene, chosen=None):
    """Marks of the players. chosen: number of the one that is selected."""
    return [Mark(k, *p.position[:2], COLOURS[k % len(COLOURS)], p.name, k == chosen, bell=(p.yaw, math.cos(math.radians(BELLS[p.kind].tilt))))
            for k, p in enumerate(scene.players)]


class EnsembleEditor(Editor):
    type = "ensemble"
    closed = ("Conductor",)

    def make(self, frame):
        px = self.theme.px
        self.at = 0                                      # musician chosen
        self.plan = Plan(frame, self.theme, self._picked, self._moved_mark, height=260)
        self.plan.pack(fill="both", expand=True)
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=px(3))
        self.whole = ttk.Button(bar, text="Whole room", command=self._whole)
        self.whole.pack(side="left")
        self.facts = ttk.Label(bar, style="DimBack.TLabel")
        self.facts.pack(side="left", padx=px(8))
        box = ttk.Frame(frame)
        box.pack(fill="x")
        self.tree = ttk.Treeview(box, show="headings", height=LISTED, selectmode="browse", columns=("name", "instrument", "channel", "level"))
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="x", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._selected)
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=px(3))
        self.buttons = {}
        for text, command, help in (
                ("Add", self._add, "One more musician: a copy of the one that is selected, on the next free channel, with another trumpet, horn or tenor trombone if there is one."),
                ("Remove", self._remove, "Removes the musician that is selected."),
                ("▲", lambda: self._shift(-1), "One seat earlier. The seats go from the left of the first row, as the hall sees them."),
                ("▼", lambda: self._shift(1), "One seat later."),
                ("One channel each", self._apart, "Channels 1, 2, 3... in the order of the list.")):
            self.buttons[text] = button = ttk.Button(buttons, text=text, command=command)
            button.pack(side="left", padx=(0, px(4)))
            Tip(button, help, self.theme)
        self.row = Form(frame, self.theme, self._set_musician, self.app.error, ("Way of playing",))
        self.row.pack(fill="x")

    def forms(self):
        return [*super().forms(), self.row]

    def zoomed(self):
        self.plan.zoomed()
        self._columns()

    def _columns(self):
        for c, text, width in (("name", "Musician", 130), ("instrument", "Instrument", 170), ("channel", "Channel", 60), ("level", "Level, dB", 65)):
            self.tree.heading(c, text=text)
            self.tree.column(c, width=self.theme.px(width), minwidth=self.theme.px(40), anchor="e" if c in ("channel", "level") else "w")

    @property
    def musicians(self):
        return self.doc["parameters"]["musicians"]

    def groups(self):
        entries = self.library.list("microphones")
        mics = Field(("microphones",), "Microphones", kind="choice", choices=tuple(e.id for e in entries), names=tuple(e.name for e in entries),
                     help="Made in the Microphones tab.")
        return [("Playing together", ensembles.TOGETHER), ("Places", ensembles.PLACES), ("Room", (ensembles.SPACE, *ensembles.ROOM)),
                ("Conductor", ensembles.CONDUCTOR), ("Microphones", (mics,))]

    def refresh(self, slow=True):
        super().refresh(slow)
        for field, row in self.form.rows.items():        # kept with the references, not the parameters
            if field.path == ("microphones",):
                row.show(get(self.doc, ("references", "microphones")))

    def set_field(self, field, value, merge=None):
        if field.path == ("microphones",):
            return self.edit("Microphones", lambda doc: doc.setdefault("references", {}).update(microphones=value))
        if field.path == ("room", "space"):
            return self.edit("Room", lambda doc: doc["parameters"]["room"].update(ensembles.room_values(value)))
        return super().set_field(field, value, merge)

    def check(self, doc):
        self.library.scene(doc)

    # Right side
    def display(self):
        self.at = min(self.at, len(self.musicians) - 1)
        self.scene = scene = self.library.scene(self.doc)
        self._columns()
        self.tree.delete(*self.tree.get_children())
        self.tree.configure(height=min(max(3, len(self.musicians)), LISTED))
        for k, m in enumerate(self.musicians):
            entry = self.library.entries["instrument"].get(m["instrument"])
            self.tree.insert("", "end", iid=str(k), values=(m["name"], entry.name if entry else m["instrument"], m["channel"], f"{m['level_db']:g}"), tags=(str(k),))
            self.tree.tag_configure(str(k), foreground=COLOURS[k % len(COLOURS)])
        self.tree.selection_set(str(self.at))
        self.tree.see(str(self.at))
        count = len(self.musicians)
        for name, possible in (("Add", count < CHANNELS), ("Remove", count > 1), ("▲", self.at > 0), ("▼", self.at < count - 1)):
            self.buttons[name].state(["!disabled" if possible else "disabled"])
        t60 = scene.room.rt60()[2:4].mean()
        self.facts.configure(text=f"{count} musician{'s' * (count > 1)}     {scene.room.volume:.0f} m³     reverberation {t60:.1f} s")
        self._musician_form()
        self._plan()

    def _plan(self):
        scene, setup = self.scene, self.scene.microphones
        x, y = scene.conductor
        marks = [*seat_marks(scene, self.at), Mark("conductor", x, y, ACCENT, "conductor")]
        main = members(setup.kind)
        for m in setup.microphones(scene.conductor):
            marks.append(Mark(None, *m.position[:2], ACCENT, yaw=yaw_of(m), pattern=m.pattern, dim=m.name not in main))
        self.plan.show(scene.room, marks)

    def _musician_form(self):
        entries = self.library.list("instrument")
        name, instrument, *others = ensembles.MUSICIAN
        instrument = replace(instrument, kind="choice", choices=tuple(e.id for e in entries), names=tuple(e.name for e in entries))
        self.row.show([("Musician", (name, instrument, *others)), ("Way of playing", ensembles.STYLE)], self.musicians[self.at])

    def _whole(self):
        self.plan.set_whole(not self.plan.whole)
        self.whole.configure(text="Musicians only" if self.plan.whole else "Whole room")

    def _choose(self, k):
        if k != self.at and self.row.flush():
            self.at = k
            self.display()

    def _selected(self, _):
        picked = self.tree.selection()
        if picked:
            self._choose(int(picked[0]))

    def _picked(self, key):
        if key != "conductor":
            self._choose(key)

    def _moved_mark(self, key, x, y):
        """Everyone moves with the conductor: their places are those of the layout."""
        if key == "conductor":
            self.edit("Conductor", lambda doc: doc["parameters"]["room"].update(conductor_m=[x, y]), ("place", key, self.plan.gesture))

    # Musicians
    def _set_musician(self, field, value, merge=None):
        at = self.at
        return self.edit(f"{field.label}, {self.musicians[at]['name']}", lambda doc: put(doc["parameters"]["musicians"][at], field.path, value), merge and (*merge, at))

    def _add(self):
        def apply(doc):
            rows = doc["parameters"]["musicians"]
            new = copy.deepcopy(rows[self.at])
            names, taken = {r["name"] for r in rows}, {r["channel"] for r in rows}
            base = new["name"].rstrip("0123456789 ")
            new["name"] = next(f"{base} {k}" for k in range(2, 1000) if f"{base} {k}" not in names)
            new["channel"] = next(c for c in range(1, CHANNELS + 1) if c not in taken)
            new["instrument"] = instruments.another(new["instrument"], [r["instrument"] for r in rows])
            rows.insert(self.at + 1, new)
        if self.edit("Add a musician", apply):
            self.at += 1
            self.refresh(slow=False)

    def _remove(self):
        def apply(doc):
            rows = doc["parameters"]["musicians"]
            if len(rows) == 1:
                raise PresetError("an ensemble keeps at least one musician")
            rows.pop(self.at)
        self.edit("Remove a musician", apply)

    def _shift(self, by):
        to = self.at + by
        if not 0 <= to < len(self.musicians):
            return

        def apply(doc):
            rows = doc["parameters"]["musicians"]
            rows[self.at], rows[to] = rows[to], rows[self.at]
        if self.edit("Change seats", apply):
            self.at = to
            self.refresh(slow=False)

    def _apart(self):
        self.edit("One channel each", lambda doc: [row.update(channel=k) for k, row in enumerate(doc["parameters"]["musicians"], 1)])

    def open(self, doc, saved=True):
        self.at = 0
        super().open(doc, saved)

    # Listening
    def hosts(self):
        return [(None, "Everyone"), *((k, m["name"]) for k, m in enumerate(self.musicians))]

    def request(self, host, what, note, layer, mute):
        self.library.scene(self.doc)
        return request(self.library, self.doc, what=what, layer=layer, only=host)
