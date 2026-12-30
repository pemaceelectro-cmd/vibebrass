"""Instruments: bore, lips, playing, sound, slide or hand, mutes; with a drawing, the resonances and the intonation of each note."""
from __future__ import annotations

import copy
from tkinter import ttk

import numpy as np

from ..audition import STOPPED, Request, note_name
from ..model import bore as acoustics
from ..model.instrument import SLIDE_STEPS, THUMB, equal_frequency
from ..presets import ensembles, instruments
from .editor import Editor
from .theme import ACCENT, DARK, DIM, EDGE, PANEL, TEXT
from .widgets import Plot, tk

ROOMS = ("chamber_hall", "concert_hall", "church")      # the microphones are too high for the small one
STEP = 2.0                   # Hz, of the curve of the resonances
HARMONICS = 12


class BoreView(tk.Canvas):
    """The air column unrolled: the mouthpiece on the left, then the tube, whose cylinder is cut, and the bell. Widths are enlarged."""

    def __init__(self, master, theme, height=170):
        super().__init__(master, background=DARK, highlightthickness=0, height=theme.px(height), width=theme.px(200))
        self.theme, self.height, self.made = theme, height, None
        self.bind("<Configure>", lambda e: self.draw())

    def zoomed(self):
        self.configure(height=self.theme.px(self.height), width=self.theme.px(200))
        self.draw()

    def show(self, made, mute=""):
        self.made, self.mute = made, mute
        self.draw()

    def draw(self):
        self.delete("all")
        if self.made is None:
            return
        px, w, h = self.theme.px, max(self.winfo_width(), 100), max(self.winfo_height(), 60)
        self.middle, self.room = h / 2 + px(3), h / 2 - px(26)
        self._mouthpiece(px(12), 0.3 * w - px(10))
        self._tube(0.3 * w + px(10), w - px(46))

    def _shape(self, x, r, **kw):
        """A tube along x (pixels), of radius r (pixels)."""
        x, r = np.asarray(x, float), np.asarray(r, float)
        up, down = np.column_stack([x, self.middle - r]), np.column_stack([x, self.middle + r])[::-1]
        self.create_polygon(*np.vstack([up, down]).ravel().tolist(), **{"fill": PANEL, "outline": ACCENT, **kw})

    def _text(self, x, y, text, colour=DIM, anchor="n"):
        self.create_text(x, y, text=text, fill=colour, anchor=anchor, font=self.theme.fonts["small"])

    def _mouthpiece(self, left, right):
        b, px = self.made.bore, self.theme.px
        rim = (1.5 * b.cup_volume / np.pi) ** (1 / 3)               # of half a ball of this volume
        lengths = np.array([rim, b.throat_length, b.backbore_length])
        k = min((right - left) / lengths.sum(), self.room / rim)
        kr = min(self.room / rim, 3 * k)
        a = np.linspace(0, 1, 20)
        cup = np.maximum(rim * np.sqrt(1 - a ** 2), b.throat_radius)
        back = b.throat_radius + (b.entry_radius - b.throat_radius) * a ** 0.7
        x = left + k * np.r_[a * rim, rim, rim + b.throat_length, rim + b.throat_length + a * b.backbore_length]
        self._shape(x, kr * np.r_[cup, b.throat_radius, b.throat_radius, back])
        low = self.middle + self.room + px(3)
        self._text(left, px(3), "Mouthpiece", ACCENT, "nw")
        self._text(left, low, f"cup {1e6 * b.cup_volume:.3g} cm³, throat Ø {2000 * b.throat_radius:.3g} mm", anchor="nw")

    def _tube(self, left, right):
        i, px = self.made, self.theme.px
        b, hand = i.bore, getattr(i, "hand", None)
        kr = self.room / b.bell_radius
        # Leadpipe and cylinder take a third of the place, the bell the rest at its own scale.
        cut, start = left + 0.33 * (right - left), left + 0.36 * (right - left)
        lead = left + 0.6 * (cut - left)
        least = px(2)                                               # or the tube would be thinner than its walls
        self._shape([left, lead, cut], np.maximum(kr * np.array([b.entry_radius, b.tube_radius, b.tube_radius]), least))
        away = np.linspace(b.bell_length, 0, 160)
        at = lambda distance: right - (right - start) * np.asarray(distance) / b.bell_length
        self._shape(at(away), np.maximum(kr * b.bell(away), least))
        for x in (cut, start):
            self.create_line(x - px(3), self.middle + px(9), x + px(3), self.middle - px(9), fill=TEXT)
        if hand is not None and self.mute in ("", STOPPED):
            there = np.linspace(hand.distance + hand.length / 2, max(hand.distance - hand.length / 2, 0), 40)
            left_open = hand.narrows(b.bell(there), there, self.mute == STOPPED)
            for side in (-1, 1):
                edge = np.r_[np.column_stack([at(there), self.middle + side * kr * b.bell(there)]), np.column_stack([at(there), self.middle + side * kr * left_open])[::-1]]
                self.create_polygon(*edge.ravel().tolist(), fill=EDGE, outline=DIM)
            self._text(float(at(hand.distance)), px(3), "hand")
        if self.mute in i.mutes:
            self._mute(i.mutes[self.mute], at, kr)
            self._text(float(at(0)), px(3), self.mute, anchor="ne")
        low = self.middle + self.room + px(3)
        self._text(left, px(3), "Tube and bell", ACCENT, "nw")
        self._text(left, low, f"{100 * (b.leadpipe_length + b.tube_length):.0f} cm, bore Ø {2000 * b.tube_radius:.3g} mm", anchor="nw")
        self._text(right + px(40), low, f"bell {100 * b.bell_length:.0f} cm, Ø {200 * b.bell_radius:.3g} cm", anchor="ne")

    def _mute(self, m, at, kr):
        colour = dict(fill=EDGE, outline=TEXT)
        per = float(at(0) - at(1))                                  # pixels per metre along the tube
        out, wide = float(at(0)), self.theme.px(40)
        if hasattr(m, "outer_radius"):                              # straight and cup: a cone, open inside
            self._shape([out - per * m.length, out], [kr * m.inner_radius, kr * m.outer_radius], **colour)
        if hasattr(m, "chamber_radius"):
            x = np.linspace(0, 1, 20)
            r = m.inner_radius + (m.chamber_radius - m.inner_radius) * np.minimum(1, 1.6 * x)
            self._shape(np.minimum(out - per * m.depth + per * m.length * x, out + wide), kr * r, **colour)
        if hasattr(m, "cup_radius"):                                # it faces the bell
            gap = min(max(per * getattr(m, "cup_gap", getattr(m, "closed_gap", 0.004)), self.theme.px(3)), wide / 2)
            deep, r = wide - gap - self.theme.px(4), kr * m.cup_radius
            a = np.linspace(-np.pi / 2, np.pi / 2, 24)
            edge = np.column_stack([out + gap + deep * np.cos(a), self.middle + r * np.sin(a)])
            self.create_polygon(*edge.ravel().tolist(), **colour)


class InstrumentEditor(Editor):
    type = "instrument"
    closed = ("Playing", "Slide", "Horn", "Hand", *(f"{name.capitalize()} mute" for name in instruments.MUTES))

    def make(self, frame):
        px = self.theme.px
        self.bore = BoreView(frame, self.theme)
        self.bore.pack(fill="x", pady=(0, px(4)))
        self.curve = Plot(frame, self.theme, 170)
        self.curve.pack(fill="both", expand=True, pady=(0, px(4)))
        self.tune = Plot(frame, self.theme, 170, self._clicked)
        self.tune.pack(fill="both", expand=True)
        self.facts = ttk.Label(frame, style="DimBack.TLabel")
        self.facts.pack(fill="x", pady=px(3))

    def zoomed(self):
        for plot in (self.bore, self.curve, self.tune):
            plot.zoomed()

    def groups(self):
        return instruments.fields(self.doc)

    def check(self, doc):
        instruments.build(doc)

    # Right side
    def display(self):
        self.made = instruments.build(self.doc)
        self.bore.show(self.made, self.app.muted() if self.app.ready else "")
        self._intonation()
        self.facts.configure(text="Click a note on the last curve: its fingering is written here, and ▶ Note plays it.")

    def _intonation(self):
        """How far each note is from equal temperament, by the usual fingering."""
        i = self.made
        cents = np.array([i.natural_cents(n) for n in i.notes])
        reach_ = max(20.0, 1.15 * float(np.max(np.abs(cents))))
        bars = [((n, n), (0.0, c), ACCENT if abs(c) < 15 else TEXT, 3) for n, c in zip(i.notes, cents)]
        self.tune.show("Intonation of the notes, cents from equal temperament", "", bars, (i.lowest - 1, i.highest + 1), (-reach_, reach_),
                       ticks=[(n, note_name(n)) for n in i.notes if n % 12 == 0])

    def draw(self):
        """The resonances, a little after the last change."""
        i = self.made
        f0 = float(equal_frequency(i.open_note, i.a4))
        f = np.arange(max(0.5 * f0, STEP), (HARMONICS + 0.7) * f0, STEP)
        mute, options = self.app.muted(), {}
        if hasattr(i, "hand") and mute in ("", STOPPED):
            options = dict(hand=i.hand, stopped=mute == STOPPED)
        elif mute in i.mutes:
            options = dict(mute=i.mutes[mute])
        z = np.abs(acoustics.input_impedance(i.bore, f, reflectance=acoustics.bell_waves(i.bore, f, **options)[0]))
        found, _ = acoustics.resonances(f, z)
        self.curve.show("Resonances of the open tube, dB (tenfold: 20)", "Hz", [(f, 20 * np.log10(z / np.max(z)), ACCENT, 2)], (float(f[0]), float(f[-1])), (-50, 5),
                        marks=[n * f0 for n in range(1, HARMONICS + 1)], note=f"{len(found)} peaks; ticks: harmonics of {note_name(int(i.open_note))}")

    def host_changed(self):
        """Another room changes nothing here; another mute does."""
        if self.app.ready:
            self.display()
            self.draw()

    def _clicked(self, x):
        i, note = self.made, int(round(x))
        if not i.lowest <= note <= i.highest:
            return
        self.app.write_note(note_name(note))
        row = note - i.lowest
        _, harmonic, route = i.ways[row]
        pressed = i.pressed(route)
        if i.kind == "slide":
            tube = i.sounding_length + i.thumb[route // SLIDE_STEPS][1]
            how = f"position {1 + 12 * np.log2(1 + i.slide(row) / tube):.1f}" + "".join(f", thumb valve {v}" for v in sorted(pressed))
        else:
            valves = sorted(pressed - {THUMB}) if i.kind == "horn" else sorted(pressed)
            how = ("valve" + "s" * (len(valves) > 1) + " " + "+".join(map(str, valves))) if valves else "no valve"
            how += (", B flat side" if THUMB in pressed else ", F side") if i.kind == "horn" else ""
        self.facts.configure(text=f"{note_name(note)}: harmonic {harmonic}, {how}, {i.natural_cents(note):+.0f} cents, {i.frequency(note):.1f} Hz")

    # Listening
    def hosts(self):
        return [(None, "Dry, at one metre"), *((r, ensembles.SPACES[r]) for r in ROOMS)]

    def mutes(self):
        found = [(name, name.capitalize()) for name in instruments.MUTES if name in self.doc["parameters"].get("mutes", {})]
        return found + [(STOPPED, "Stopped")] * (self.doc["parameters"]["kind"] == "horn")

    def request(self, host, what, note, layer, mute):
        return Request(copy.deepcopy(self.doc), what, note, layer, mute, host, self.library.load("microphones", "chamber_ortf") if host else None)
