"""The « Score » tab: a MusicXML file, who plays each of its lines, and the WAV files."""
from __future__ import annotations

import copy
from pathlib import Path
from tkinter import BooleanVar, filedialog, ttk

from ..audition import note_name
from ..notation import musicxml, render
from ..notation.interpret import Reading, desks, tempo_of
from ..performance.ensemble import LARGEST, MOST_HUMAN
from ..presets import ensembles
from ..presets.fields import PresetError
from ..presets.library import slug
from .widgets import Flow, Tip

FILES = [("MusicXML scores", "*.musicxml *.mxl *.xml"), ("All files", "*.*")]
ROOMS = {**{name: id_ for id_, name in ensembles.SPACES.items()}, "No room (dry)": render.DRY}
LAYOUTS = {"Arc": "arc", "Line": "line", "Square": "square", "Two rows": "two_rows"}
OWN, TAB = "One musician per line", "The Ensemble tab"
COLUMNS = (("plays", "Plays", 50, "center"), ("name", "Line", 240, "w"), ("instrument", "Instrument", 190, "w"), ("channel", "Channel", 60, "e"),
           ("notes", "Notes", 60, "e"), ("range", "Range", 100, "w"))
POLL = 100                       # ms


class ScoreTab(ttk.Frame):
    def __init__(self, master, app, worker):
        super().__init__(master)
        self.app, self.theme, self.worker = app, app.theme, worker
        self.path, self.score, self.desks, self.plays, self.instruments = None, None, [], set(), {}
        self.asked = self.done = self.target = None
        self._build()
        self.opened()

    def _build(self):
        px = self.theme.px
        top = Flow(self, self.theme)
        top.pack(fill="x", padx=px(6), pady=(px(6), px(2)))
        self.open_button = ttk.Button(top, text="Open score…", command=self.choose, style="Accent.TButton")
        Tip(self.open_button, "A MusicXML file: .musicxml, .xml or .mxl. MuseScore, Finale, Sibelius and Dorico export it.", self.theme)
        self.title = ttk.Label(top, text="No score yet", style="Title.TLabel")
        top.ready()
        # The actions keep their place when the window is small: the list gives way.
        actions = Flow(self, self.theme)
        actions.pack(side="bottom", fill="x", padx=px(6), pady=(px(2), px(6)))
        self.options = Flow(self, self.theme)
        self.options.pack(side="bottom", fill="x", padx=px(6), pady=px(4))
        self.help = ttk.Label(self, text="A click in the first column chooses who plays, 8 at most. Select lines, then choose their instrument below.", style="DimBack.TLabel")
        self.help.pack(side="bottom", anchor="w", padx=px(8))
        box = ttk.Frame(self)
        box.pack(fill="both", expand=True, padx=px(6), pady=px(3))
        self.tree = ttk.Treeview(box, show="headings", selectmode="extended", columns=[c for c, *_ in COLUMNS], height=5)
        bar = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._selected())
        self.tree.bind("<ButtonRelease-1>", self._clicked)
        self.tree.bind("<space>", lambda e: self.toggle(self.selection()))
        self.instrument = self._combo("Instrument", 24, "Of the lines that are selected. Proposed from their names. Your saved instruments are there too.")
        self.instrument.bind("<<ComboboxSelected>>", self._instrument_chosen)
        self.who = self._combo("Played by", 22, f"{OWN}: the instruments of the list, placed by the choices below.\n{TAB}: its musicians, its room and its microphones. "
                               "Its channel 1 plays the first line that is ticked, channel 2 the second, and so on; musicians who share a channel play in unison.", (OWN, TAB))
        self.who.current(0)
        self.who.bind("<<ComboboxSelected>>", lambda e: (self.who.selection_clear(), self.show()), add="+")
        self.room = self._combo("Room", 14, "Dry: one channel, at one metre from each bell, to be mixed elsewhere.", list(ROOMS))
        self.room.set(ensembles.SPACES["chamber_hall"])
        self.layout = self._combo("Layout", 9, "Where the musicians stand.", list(LAYOUTS))
        self.layout.current(0)
        self.human = self._entry("Humanisation", 4, "1", f"How freely each musician plays. 0: exactly together. 1: usual. {MOST_HUMAN:g}: the most.")
        self.vibrato = self._tick("Vibrato on long notes", False, "10 cents. The Ensemble tab sets it for each musician.")
        self.first = self._entry("Bars", 5, "", "Numbers printed in the score. Empty: the whole piece.")
        self.last = self._entry("to", 5, "", "Numbers printed in the score. Empty: the whole piece.")
        self.speed = self._entry("Speed, %", 5, "100", "100 % is the tempo of the score, or 100 quarter notes a minute if it has none. 10 to 1000.")
        self.expression = self._entry("Expression, %", 5, "100", "Accents of the bar, shape of the slurs, last bar that slows down. 0: only what is written. Up to 200.")
        self.transpose = self._entry("Transpose, semitones", 5, "", "Empty: as written. Only a line that is mostly out of reach of its instrument moves, by octaves.")
        self.options.ready()
        self.wav = ttk.Button(actions, text="Create WAV…", command=self.create, style="Accent.TButton")
        Tip(self.wav, "48 kHz, 24 bits.", self.theme)
        self.tracks = BooleanVar(self, True)
        tracks = ttk.Checkbutton(actions, text="and one file per musician", variable=self.tracks)
        Tip(tracks, "Beside the mix, with the same length and the same gain: put together in a sequencer, they add up to the mix.", self.theme)
        self.listen = ttk.Button(actions, text="▶ Listen", command=self.play)
        Tip(self.listen, "Compute, then play. Choose a few bars first: a whole piece takes a while. Another room or layout then costs little.", self.theme)
        self.halt = ttk.Button(actions, text="■ Stop", command=self.app.stop)
        Tip(self.halt, "Stop the sound, or the computation. Escape", self.theme)
        self.give = ttk.Button(actions, text="To the Ensemble tab", command=self.to_ensemble)
        Tip(self.give, "Makes an ensemble of these musicians, to set the level, the seat and the tuning of each, the microphones... It then plays this score.", self.theme)
        actions.ready()

    def _field(self, label, tip):
        box = ttk.Frame(self.options)
        ttk.Label(box, text=label).pack(side="left", padx=self.theme.px(4))
        Tip(box, tip, self.theme)
        return box

    def _combo(self, label, width, tip, values=()):
        combo = ttk.Combobox(self._field(label, tip), values=list(values), state="readonly", width=width, font=self.theme.fonts["text"])
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda e: combo.selection_clear())
        combo.bind("<MouseWheel>", lambda e: "break")
        return combo

    def _entry(self, label, width, value, tip):
        entry = ttk.Entry(self._field(label, tip), width=width, font=self.theme.fonts["text"])
        entry.insert(0, value)
        entry.pack(side="left")
        return entry

    def _tick(self, label, value, tip):
        var = BooleanVar(self, value)
        self.vibrato_box = ttk.Checkbutton(self.options, text=label, variable=var)
        Tip(self.vibrato_box, tip, self.theme)
        return var

    def zoomed(self):
        for name, text, width, anchor in COLUMNS:
            self.tree.heading(name, text=text)
            self.tree.column(name, width=self.theme.px(width), minwidth=self.theme.px(40), anchor=anchor)
        self.options.after_idle(self.options.arrange)

    def opened(self):
        """The tab is shown: the instruments and the ensemble may have changed."""
        self.entries = self.app.library.list("instrument")
        known = {e.id for e in self.entries}
        for desk in self.desks:
            if self.instruments[desk.number] not in known:
                self.instruments[desk.number] = render.suggest(desk)[0]
        self.instrument.configure(values=[e.name if e.factory else f"★ {e.name}" for e in self.entries])
        self.zoomed()
        self.show()

    # --- the list
    def choose(self):
        path = filedialog.askopenfilename(parent=self, title="Open a score", filetypes=FILES)
        if path:
            self.load(path)

    def load(self, path):
        try:
            score = musicxml.read(path)
            found = desks(score)
        except musicxml.ScoreError as error:
            self.app.error(f"the score {Path(path).name} was not opened: {error}")
            return
        self.stop()
        self.score, self.path, self.desks = score, str(path), found
        self.plays, self.instruments = set(render.proposed(found)), {d.number: render.suggest(d)[0] for d in found}
        self.title.configure(text=" - ".join(x for x in (score.title or Path(path).stem, score.composer) if x))
        self.tree.delete(*self.tree.get_children())
        for d in found:
            self.tree.insert("", "end", iid=str(d.number))
        self.show()
        self.tree.selection_set(str(min(self.plays)))
        more = f" {len(found)} lines: {LARGEST} at most play together." if len(found) > LARGEST else ""
        self.app.say(f"{len(score.bars)} bars, {len(score.order())} with the repeats; {tempo_of(score)}.{more}")

    def lines(self):
        """Those that play, from top to bottom."""
        return [d for d in self.desks if d.number in self.plays]

    def selection(self):
        return [int(i) for i in self.tree.selection()]

    def _by_tab(self):
        return self.who.get() == TAB

    def show(self):
        names = {e.id: e.name for e in self.entries}
        channels = {d.number: k for k, d in enumerate(self.lines(), 1)}
        cast = {}
        if self._by_tab():
            p = self.app.ensemble.doc["parameters"]
            for row in p["musicians"]:
                cast.setdefault(1 if p["playing"]["unison"] else row["channel"], []).append(row["name"])
        for d in self.desks:
            channel = channels.get(d.number)
            who = names.get(self.instruments[d.number], "") if not self._by_tab() else ", ".join(cast.get(channel, ())) or ("nobody" if channel else "")
            self.tree.item(str(d.number), values=("☑" if channel else "☐", d.name, who, channel or "", d.notes, f"{note_name(d.lowest)} to {note_name(d.highest)}"))
        self.tree.heading("instrument", text="Musicians" if self._by_tab() else "Instrument")
        for widget in (self.room, self.layout, self.human, self.vibrato_box):
            widget.state(["disabled" if self._by_tab() else "!disabled"])
        self._selected()

    def _clicked(self, event):
        if self.tree.identify_region(event.x, event.y) == "cell" and self.tree.identify_column(event.x) == "#1":
            self.toggle([int(self.tree.identify_row(event.y))])

    def toggle(self, numbers):
        """Ticks lines, or unticks them if all of them are."""
        numbers = set(numbers)
        if numbers <= self.plays:
            self.plays -= numbers
        elif len(self.plays | numbers) > LARGEST:
            self.app.error(f"{LARGEST} lines at most play together: untick another one first")
        else:
            self.plays |= numbers
        self.show()

    def _selected(self):
        found = {self.instruments[n] for n in self.selection()}
        at = next((k for k, e in enumerate(self.entries) if {e.id} == found), None)
        self.instrument.set("") if at is None else self.instrument.current(at)
        self._buttons()

    def _instrument_chosen(self, _=None):
        self.instrument.selection_clear()
        for n in self.selection():
            self.instruments[n] = self.entries[self.instrument.current()].id
        self.show()

    def _buttons(self):
        ready = "!disabled" if self.plays and not self.asked else "disabled"
        self.wav.state([ready])
        self.listen.state([ready])
        self.give.state(["!disabled" if self.plays and not self._by_tab() else "disabled"])
        self.instrument.state(["disabled" if self._by_tab() or not self.selection() else "!disabled"])

    # --- what to compute
    def _number(self, entry, label, low, high, empty=None):
        text = entry.get().strip().replace(",", ".").replace("−", "-")
        if not text:
            return empty
        try:
            value = float(text)
        except ValueError:
            raise PresetError(f"{label}: {text!r} is not a number") from None
        if not low <= value <= high:
            raise PresetError(f"{label}: from {low:g} to {high:g}")
        return value

    def ensemble(self):
        """The preset of those who play. PresetError if a value cannot be taken."""
        if self._by_tab():
            return copy.deepcopy(self.app.ensemble.doc)
        lines, room = self.lines(), ROOMS[self.room.get()]
        return render.ensemble_of(lines, [self.instruments[d.number] for d in lines], "chamber_hall" if room == render.DRY else room, LAYOUTS[self.layout.get()],
                                  self._number(self.human, "Humanisation", 0, MOST_HUMAN, 1.0), self.vibrato.get(), self.score.title or Path(self.path).stem)

    def request(self, target=None):
        move = self._number(self.transpose, "Transpose", -60, 60)
        reading = Reading(self.first.get().strip() or None, self.last.get().strip() or None, None if move is None else round(move),
                          self._number(self.speed, "Speed", 10, 1000, 100.0) / 100, self._number(self.expression, "Expression", 0, 200, 100.0) / 100)
        doc, library = self.ensemble(), self.app.library
        library.scene(doc)
        return render.Request(self.path, tuple(d.number for d in self.lines()), doc, {id_: library.load("instrument", id_) for id_ in ensembles.instruments_of(doc)},
                              library.load("microphones", ensembles.microphones_of(doc)), reading, not self._by_tab() and ROOMS[self.room.get()] == render.DRY,
                              target, bool(target) and self.tracks.get())

    def to_ensemble(self):
        try:
            doc = self.ensemble()
            self.app.library.scene(doc)
        except PresetError as error:
            self.app.error(str(error))
            return
        editor = self.app.ensemble
        if not editor.may_leave():
            return
        doc["id"] = self.app.library.free_id("ensemble", doc["name"])
        editor.open(doc, saved=False)
        self.who.set(TAB)
        self.app.book.select(editor)
        self.app.say("The musicians of the score, one channel each. The Score tab now plays with this ensemble.")

    # --- work
    def create(self):
        path = filedialog.asksaveasfilename(parent=self, title="Create the WAV files", defaultextension=".wav", initialfile=f"{slug(Path(self.path).stem)}.wav",
                                            filetypes=[("WAV, 48 kHz, 24 bits", "*.wav")])
        if path:
            self._ask(path)

    def play(self):
        self._ask(None)

    def _ask(self, target):
        try:
            request = self.request(target)
        except PresetError as error:
            self.app.error(str(error))
            return
        self.app.output.stop()
        self.asked, self.target = request, target
        self.worker.ask(request)
        self.app.working("Reading the score…")
        self._buttons()
        self.after(POLL, self._wait)

    def _wait(self):
        if not self.asked:
            return
        answer = self.worker.answer()
        if answer is None:
            if getattr(self.worker, "news", ""):
                self.app.working(self.worker.news)
            self.after(POLL, self._wait)
            return
        self.asked = None
        self._buttons()
        result, error = answer
        if error:
            self.app.error(error)
        elif self.target:
            more = len(result.files) - 1
            self.app.say(f"{Path(self.target).name} written{f' with {more} tracks' if more else ''}: {result.report()}")
        else:
            problem = self.app.output.play(result.sound)
            self.app.error(problem) if problem else self.app.say(f"Playing: {result.report()}")

    def stop(self):
        if self.asked:
            self.asked = None
            self.worker.forget()
            self._buttons()

    def close(self):
        self.asked = None
        self.worker.close()
