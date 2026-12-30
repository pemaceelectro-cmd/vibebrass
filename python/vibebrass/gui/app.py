"""The window: tool bar, editors, live playing, listening."""
from __future__ import annotations

import json
import sys
import tkinter as tk
from tkinter import messagebox, ttk

from ..audition import note_number
from ..model.instrument import LAYERS
from ..presets.fields import PresetError
from ..presets.library import Library, user_folder, write
from .ensemble_editor import EnsembleEditor
from .instrument_editor import InstrumentEditor
from .microphone_editor import MicrophoneEditor
from .play_tab import PlayTab
from .score_tab import ScoreTab
from .sound import Output, Worker
from .theme import ZOOMS, Theme
from .widgets import Flow, Tip, on_wheel

FIRST = {"instrument": "trumpet_bb", "ensemble": "four_horns", "microphones": "chamber_ortf"}


class App:
    def __init__(self, root, library=None, worker=None, output=None, zoom=None, remote=None, scores=None):
        self.root, self.library = root, library or Library()
        self.worker, self.output = worker or Worker(), output or Output()
        self.preferences = self._read_preferences()
        wanted = zoom or self.preferences.get("zoom")
        self.theme = Theme(root, wanted if wanted in ZOOMS else 100)
        self.sounds, self.waiting, self.editors = [], False, []
        root.title("VibeBrass")
        root.minsize(800, 600)
        root.geometry("1100x760")
        self._bars()
        last = self.preferences.get("last", {})
        for name, kind in (("Instruments", InstrumentEditor), ("Ensemble", EnsembleEditor), ("Microphones", MicrophoneEditor)):
            id_ = last.get(kind.type) if isinstance(last, dict) else None
            editor = kind(self.book, self, id_ if id_ in self.library.entries[kind.type] else FIRST[kind.type])
            self.editors.append(editor)
            self.book.add(editor, text=name)
            setattr(self, kind.type, editor)
        self.live = PlayTab(self.book, self, remote)
        self.book.add(self.live, text="Play")
        self.score = ScoreTab(self.book, self, scores or Worker())       # its own process: a long piece does not stop the editors
        self.book.add(self.score, text="Score")
        self.ready = True
        for editor in self.editors:
            editor.refresh()
        self.book.bind("<<NotebookTabChanged>>", self._turned)
        self._turned()
        self._keys()
        root.protocol("WM_DELETE_WINDOW", self.close)
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind_all(event, on_wheel, add="+")
        if self.library.problems:
            path, why = self.library.problems[0]
            self.error(f"{len(self.library.problems)} preset file(s) left out. {path.name}: {why}")

    ready = False

    # Bars
    def _bars(self):
        px = self.theme.px
        self.tools = Flow(self.root, self.theme)
        self.tools.pack(fill="x", padx=px(6), pady=(px(6), px(2)))
        self.buttons = {}
        for name, command, help in (
                ("Open…", lambda: self.editor.import_file(), "Open a preset file. Ctrl+O"),
                ("Save", lambda: self.editor.save(), "Save in your library. Ctrl+S"),
                ("Save as…", lambda: self.editor.save_as(), "Save a copy under another name. Ctrl+Shift+S"),
                ("Export…", lambda: self.editor.export_file(), "One file to give to someone; an ensemble takes its instruments and microphones with it."),
                ("Undo", lambda: self.undo(), "Ctrl+Z"), ("Redo", lambda: self.redo(), "Ctrl+Y")):
            self.buttons[name] = ttk.Button(self.tools, text=name, command=command)
            Tip(self.buttons[name], help, self.theme)
        zoom = ttk.Frame(self.tools)
        ttk.Label(zoom, text="Zoom").pack(side="left", padx=px(4))
        self.zoom = ttk.Combobox(zoom, values=[f"{z} %" for z in ZOOMS], state="readonly", width=6, font=self.theme.fonts["text"])
        self.zoom.set(f"{self.theme.zoom} %")
        self.zoom.pack(side="left")
        self.zoom.bind("<<ComboboxSelected>>", lambda e: (self.zoom.selection_clear(), self.set_zoom(ZOOMS[self.zoom.current()])))
        self.tools.ready()
        self.status = ttk.Label(self.root, style="Status.TLabel", anchor="w")
        self.status.pack(side="bottom", fill="x")
        # Over the right end of the message, only while something is computed.
        self.bar = ttk.Progressbar(self.status, style="Horizontal.TProgressbar", maximum=100)
        self.percent = ttk.Label(self.status, style="Status.TLabel")
        self.listen = Flow(self.root, self.theme)
        self.listen.pack(side="bottom", fill="x", padx=px(6), pady=px(4))
        for name, command, help in (
                ("▶ Note", lambda: self.play("note"), "Compute one note, or one chord of an ensemble, then play it. F5"),
                ("▶ Phrase", lambda: self.play("phrase"), "Compute a short phrase, then play it. F6"),
                ("■ Stop", lambda: self.stop(), "Escape"),
                ("Previous sound", lambda: self.previous(), "Swap with the sound before, to compare. F7")):
            style = "Accent.TButton" if name[0] == "▶" else "TButton"
            self.buttons[name] = ttk.Button(self.listen, text=name, command=command, style=style)
            Tip(self.buttons[name], help + ("\nAll sounds are played at the same level." if name[0] == "▶" else ""), self.theme)
        note = ttk.Frame(self.listen)
        ttk.Label(note, text="Note").pack(side="left", padx=px(4))
        self.note = ttk.Entry(note, width=6, font=self.theme.fonts["text"])
        self.note.pack(side="left")
        Tip(note, "As it sounds, such as F#3, Bb2 or 60. Empty: a B flat in the middle of the range. A click on the curve of the intonation writes a note here.", self.theme)
        self.layer = self._list("Dynamics", LAYERS, 4, "How loud the player blows: the timbre changes with it.")
        self.layer.current(2)
        self.mute = self._list("Mute", ("None",), 9, "What the bell holds. The first time, the notes of an instrument that was changed are calibrated with it.")
        on = ttk.Frame(self.listen)
        ttk.Label(on, text="Hear").pack(side="left", padx=px(4))
        self.mute.bind("<<ComboboxSelected>>", lambda e: self.editor.host_changed(), add="+")
        self.host = ttk.Combobox(on, state="readonly", width=24, font=self.theme.fonts["text"])
        self.host.pack(side="left")
        self.host.bind("<<ComboboxSelected>>", lambda e: (self.host.selection_clear(), self.editor.host_changed()))
        self.listen.ready()
        self.book = ttk.Notebook(self.root)
        self.book.pack(fill="both", expand=True)

    def write_note(self, name):
        self.note.delete(0, "end")
        self.note.insert(0, name)

    def _list(self, name, values, width, help):
        box = ttk.Frame(self.listen)
        ttk.Label(box, text=name).pack(side="left", padx=self.theme.px(4))
        combo = ttk.Combobox(box, values=values, state="readonly", width=width, font=self.theme.fonts["text"])
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda e: combo.selection_clear())
        Tip(box, help, self.theme)
        return combo

    def _keys(self):
        r = self.root
        for keys, command in ((("<Control-o>",), lambda: self.editor.import_file()), (("<Control-s>",), lambda: self.editor.save()),
                              (("<Control-Shift-S>", "<Control-Shift-s>"), lambda: self.editor.save_as()), (("<Control-z>",), self.undo),
                              (("<Control-y>", "<Control-Shift-Z>", "<Control-Shift-z>"), self.redo), (("<F5>",), lambda: self.play("note")),
                              (("<F6>",), lambda: self.play("phrase")), (("<F7>",), self.previous), (("<Escape>",), self.stop)):
            for key in keys:
                r.bind(key, lambda e, c=command: c())

    @property
    def editor(self):
        """The one shown, or the preset that the tab uses: the instrument for « Play », the ensemble for « Score »."""
        at = self.book.index("current")
        return self.editors[at] if at < len(self.editors) else self.ensemble if self.current is self.score else self.instrument

    @property
    def current(self):
        """The tab shown."""
        return (*self.editors, self.live, self.score)[self.book.index("current")]

    def _turned(self, _=None):
        for editor in self.editors:
            if editor is not self.editor:
                editor.flush()
        self.show_history()
        self._hosts()
        self.editor.shown()
        if self.current in (self.live, self.score):
            self.listen.pack_forget()
            self.output.stop()
            self.live._all_up()
            self.current.opened()
        elif not self.listen.winfo_ismapped():
            self.live._all_up()
            self.listen.pack(side="bottom", fill="x", padx=self.theme.px(6), pady=self.theme.px(4), before=self.book)

    def undo(self):
        self.editor.flush()
        self.editor.undo()

    def redo(self):
        self.editor.redo()

    def show_history(self):
        if self.ready:
            h = self.editor.history
            self.buttons["Undo"].state(["!disabled" if h.at else "disabled"])
            self.buttons["Redo"].state(["!disabled" if h.at + 1 < len(h.steps) else "disabled"])
            if self.current is self.live:
                self.live.refresh()

    def set_zoom(self, zoom):
        self.theme.set_zoom(zoom)
        for editor in self.editors:
            editor.zoomed()
        self.live.zoomed()
        self.score.zoomed()
        self.tools.after_idle(self.tools.arrange)
        self.listen.after_idle(self.listen.arrange)

    # Messages
    def say(self, text):
        self._rest()
        self.status.configure(text=text, style="Status.TLabel")

    def working(self, text):
        """A computation goes on. A `progress.Step` fills the bar by its share; without one the bar only shows that the work goes on."""
        share = getattr(text, "share", None)
        self.status.configure(text=text if text.endswith("…") else f"{text}…", style="Status.TLabel")
        way = "indeterminate" if share is None else "determinate"
        if not self.bar.winfo_manager() or str(self.bar.cget("mode")) != way:
            self.bar.stop()
            self.bar.configure(mode=way, value=0)
            if share is None:
                self.bar.start(30)
            self.bar.place(relx=1.0, rely=0.5, x=-self.theme.px(6), anchor="e", width=self.theme.px(220), height=self.theme.px(12))
        if share is not None:
            self.bar.configure(value=100 * share)
        self.percent.configure(text="" if share is None else f"{100 * share:.0f} %")
        self.percent.place(relx=1.0, rely=0.5, x=-self.theme.px(232), anchor="e")

    def _rest(self):
        self.bar.stop()
        self.bar.place_forget()
        self.percent.place_forget()

    def error(self, text):
        self._rest()
        self.status.configure(text=text[:1].upper() + text[1:], style="Error.Status.TLabel")

    # The library changed: the other editors may use this preset
    def preset_opened(self, _editor):
        if self.ready:
            self._hosts()

    def preset_saved(self, editor):
        self.library_changed(but=editor)

    def library_changed(self, but=None):
        for other in self.editors:
            if other is not but:
                other.refresh_list()
                other.refresh()
        self._hosts()

    # Listening
    def _hosts(self):
        if not self.ready:
            return
        before = self.host_id() if hasattr(self, "host_ids") else None
        found = self.editor.hosts()
        self.host_ids = [id_ for id_, _ in found]
        self.host.configure(values=[name for _, name in found])
        same_tab = getattr(self, "host_tab", None) == (self.editor.type, self.editor.doc["id"])
        self.host_tab = self.editor.type, self.editor.doc["id"]
        self.host.current(self.host_ids.index(before) if same_tab and before in self.host_ids else 0)
        self._mutes()

    def host_id(self):
        at = self.host.current()
        return self.host_ids[at] if 0 <= at < len(self.host_ids) else None

    def _mutes(self):
        """Those of the instrument shown. The one chosen stays if there is still one of that name."""
        before, found = self.muted(), self.editor.mutes()
        self.mute_ids = ["", *(id_ for id_, _ in found or ())]
        self.mute.configure(values=["None", *(name for _, name in found or ())])
        self.mute.current(self.mute_ids.index(before) if before in self.mute_ids else 0)
        self.mute.state(["disabled" if found is None else "!disabled"])
        self.note.state(["disabled" if found is None else "!disabled"])

    def muted(self):
        """The mute chosen, "" for none."""
        return self.mute_ids[self.mute.current()] if hasattr(self, "mute_ids") else ""

    def play(self, what):
        if self.current in (self.live, self.score) or not self.editor.flush():
            return
        text = self.note.get().strip()
        try:
            note = note_number(text) if text and what == "note" else None
            request = self.editor.request(self.host_id(), what, note, float(self.layer.current()), self.muted())
        except PresetError as error:
            self.error(str(error))
            return
        self.output.stop()
        self.worker.ask(request)
        self.working("Computing the sound…")
        if not self.waiting:
            self.waiting = True
            self._wait()

    def _wait(self):
        answer = self.worker.answer()
        if answer is None:
            if self.waiting and getattr(self.worker, "news", ""):
                self.working(self.worker.news)
            if self.waiting:
                self.root.after(40, self._wait)
            return
        self.waiting = False
        found, error = answer
        if error:
            self.error(error)
            return
        sound, remark = found
        self.sounds = [*self.sounds[-1:], sound]
        self._sound(f"Playing. {remark}" if remark else "Playing")

    def _sound(self, text):
        problem = self.output.play(self.sounds[-1])
        self.error(problem) if problem else self.say(text)

    def previous(self):
        if self.current in (self.live, self.score):
            return
        if len(self.sounds) < 2:
            self.say("There is no sound before this one yet")
            return
        self.sounds.reverse()
        self.output.stop()
        self._sound("Playing the sound before. Press again to go back.")

    def stop(self):
        self.output.stop()
        self.live.silence()
        self.score.stop()
        if self.waiting:
            self.waiting = False
            self.worker.forget()
        self.say("")

    # Preferences, in the folder of the person
    def _preference_file(self):
        return self.library.user.parent / "preferences.json"

    def _read_preferences(self):
        try:
            found = json.loads(self._preference_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    def close(self):
        for editor in self.editors:
            self.book.select(editor)
            if not editor.may_leave():
                return
        try:
            write(self._preference_file(), json.dumps({
                **self.preferences, "zoom": self.theme.zoom, "last": {e.type: e.doc["id"] for e in self.editors},
                "live": self.live.preferences()}, indent=2))
        except OSError as error:
            messagebox.showwarning("VibeBrass", f"The preferences were not saved: {error}")
        self.output.stop()
        self.worker.close()
        self.live.close()
        self.score.close()
        self.root.destroy()


def main():
    if sys.platform == "win32":          # sharp text on screens set above 100 %
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    scale = round(100 * root.winfo_fpixels("1i") / 96)
    fitting = min(ZOOMS, key=lambda z: abs(z - scale))
    folder = user_folder() / "preferences.json"
    app = App(root, zoom=None if folder.exists() else fitting)
    app.worker.start()                   # ready before the first note is asked for
    root.mainloop()


if __name__ == "__main__":
    main()
