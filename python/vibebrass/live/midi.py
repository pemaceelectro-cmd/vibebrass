"""One MIDI input at a time: the ports, and what their messages mean for an instrument.

Windows is read through its own multimedia library, with nothing to install. Elsewhere python-rtmidi is used if it is there.
MIDI 1.0 only: no MPE, no aftertouch, no clock.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

# Controller of each control. 1 is the wheel, 2 the breath, 4 the foot; 74 and 76 as in General MIDI 2.
CONTROLS = {"breath": 2, "vibrato": 1, "automatic vibrato": None, "brightness": 74, "vibrato rate": 76, "hand": 4, "volume": 7}
ALL_SOUND_OFF, RESET, ALL_NOTES_OFF = 120, 121, 123


class MidiError(RuntimeError):
    """Shown to the person as it is."""


# --- ports

class _WinMM:
    """winmm.dll: its thread calls back for each message."""

    CLOSED, DATA, FUNCTION = 0x3C2, 0x3C3, 0x30000

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        class Caps(ctypes.Structure):
            _fields_ = [("mid", wintypes.WORD), ("pid", wintypes.WORD), ("version", wintypes.UINT), ("name", wintypes.WCHAR * 32),
                        ("support", wintypes.DWORD)]

        self.ctypes, self.Caps, self.dll = ctypes, Caps, ctypes.WinDLL("winmm")
        word = ctypes.c_size_t                       # DWORD_PTR
        self.Handler = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, wintypes.UINT, word, word, word)
        self.dll.midiInGetDevCapsW.argtypes = [word, ctypes.POINTER(Caps), wintypes.UINT]
        self.dll.midiInOpen.argtypes = [ctypes.POINTER(ctypes.c_void_p), wintypes.UINT, self.Handler, word, wintypes.DWORD]
        for name in ("midiInStart", "midiInStop", "midiInReset", "midiInClose"):
            getattr(self.dll, name).argtypes = [ctypes.c_void_p]
        self.handle = None

    def names(self):
        out = []
        for i in range(self.dll.midiInGetNumDevs()):
            caps = self.Caps()
            ok = self.dll.midiInGetDevCapsW(i, self.ctypes.byref(caps), self.ctypes.sizeof(caps)) == 0
            out.append(caps.name if ok else f"input {i + 1}")
        return out

    def open(self, index, heard):
        def handler(_handle, message, _user, data, _time):
            if message == self.DATA:
                heard(data & 0xFF, data >> 8 & 0xFF, data >> 16 & 0xFF, time.perf_counter())
            elif message == self.CLOSED:             # unplugged, or closed here: no note must stay
                for channel in range(16):
                    heard(0xB0 | channel, ALL_NOTES_OFF, 0, time.perf_counter())

        self.handler = self.Handler(handler)         # kept alive as long as the port
        handle = self.ctypes.c_void_p()
        code = self.dll.midiInOpen(self.ctypes.byref(handle), index, self.handler, 0, self.FUNCTION)
        if code:
            why = {4: "another program is using it", 2: "it was unplugged"}.get(code, f"error {code}")
            raise MidiError(f"this MIDI input cannot be opened: {why}")
        self.handle = handle
        self.dll.midiInStart(handle)

    def close(self):
        if self.handle is not None:
            self.dll.midiInStop(self.handle)
            self.dll.midiInReset(self.handle)
            self.dll.midiInClose(self.handle)
            self.handle = None


class _RtMidi:
    def __init__(self):
        import rtmidi
        self.port = rtmidi.MidiIn()

    def names(self):
        return list(self.port.get_ports())

    def open(self, index, heard):
        def handler(event, _data=None):
            message = [*event[0], 0, 0][:3]
            heard(*message, time.perf_counter())

        self.port.open_port(index)
        self.port.set_callback(handler)

    def close(self):
        self.port.cancel_callback()
        self.port.close_port()


class Input:
    """heard(status, first, second, time) is called from another thread, `time` as in `time.perf_counter`."""

    def __init__(self, heard, system=None):
        self.heard, self.name, self.problem = heard, None, ""
        try:
            self.system = system or (_WinMM() if sys.platform == "win32" else _RtMidi())
        except (ImportError, OSError, AttributeError):
            self.system, self.problem = None, "no MIDI input here: install python-rtmidi"

    def names(self):
        """Names of the inputs, numbered when two are alike."""
        found = []
        for name in self.system.names() if self.system else ():
            same = sum(x == name or x.startswith(f"{name} (") for x in found)
            found.append(f"{name} ({same + 1})" if same else name)
        return found

    def open(self, name):
        """The input that was open is closed first. None: no input."""
        self.close()
        if name is None:
            return
        names = self.names()
        if name not in names:
            raise MidiError(f"{name} is not connected")
        self.system.open(names.index(name), self.heard)
        self.name = name

    def close(self):
        if self.name is not None:
            self.name = None
            self.system.close()


# --- meaning

@dataclass
class Mapping:
    """What the person chose. `controls` and `switches` only hold what differs from the usual."""
    channel: int = 0                     # 1 to 16; 0: all
    bend: float = 2.0                    # semitones at the end of the wheel
    controls: dict = field(default_factory=dict)         # control: controller, or None
    switches: dict = field(default_factory=dict)         # kind of instrument: {articulation or mute: note, or None}

    def controller(self, name):
        return self.controls[name] if name in self.controls else CONTROLS.get(name)

    def as_dict(self):
        return dict(channel=self.channel, bend=self.bend, controls=self.controls, switches=self.switches)

    @classmethod
    def from_dict(cls, data):
        """Whatever is damaged is left out."""
        out = cls()
        if not isinstance(data, dict):
            return out
        whole = lambda x, high: isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= high
        rows = lambda table: {str(k): v for k, v in table.items() if v is None or whole(v, 127)} if isinstance(table, dict) else {}
        if whole(data.get("channel"), 16):
            out.channel = data["channel"]
        bend = data.get("bend")
        if isinstance(bend, (int, float)) and not isinstance(bend, bool) and 0 <= bend <= 2:
            out.bend = float(bend)
        out.controls = {k: v for k, v in rows(data.get("controls")).items() if k in CONTROLS}
        switches = data.get("switches")
        out.switches = {str(kind): rows(table) for kind, table in switches.items() if isinstance(table, dict)} if isinstance(switches, dict) else {}
        return out


LOWEST_SWITCH = 24                       # C1: lower ones are missing on most keyboards


def usual_switches(kit):
    """Articulation or mute: note. From a C under the lowest note of the instrument or, for a low instrument, above its highest one."""
    names = (*kit.articulations, *kit.bells)
    first = (kit.lowest - len(names)) // 12 * 12
    if first < LOWEST_SWITCH:
        first = -(-(kit.highest + 1) // 12) * 12
    return {name: first + i for i, name in enumerate(names)}


class Translator:
    """MIDI bytes to the messages of `Engine`, for one kit."""

    def __init__(self, mapping, kit):
        self.mapping, self.kit = mapping, kit
        self.learning = None                 # ("control" or "switch", name)
        self.learned = None
        self.refresh()

    def refresh(self):
        """After a change of the mapping."""
        self.switches = {**usual_switches(self.kit), **self.mapping.switches.get(self.kit.kind, {})}
        self.of_note = {note: ("bell" if name in self.kit.bells else "articulation", name) for name, note in self.switches.items()
                        if note is not None and name in (*self.kit.articulations, *self.kit.bells)}
        self.of_controller = {}
        for name in (*self.kit.controls, "volume"):
            number = self.mapping.controller(name)
            if number is not None:
                self.of_controller.setdefault(number, []).append(name)

    def learn(self, kind, name):
        self.learning, self.learned = (kind, name), None

    def assign(self, kind, name, number):
        """number: controller or note; None: nothing."""
        rows = self.mapping.controls if kind == "control" else self.mapping.switches.setdefault(self.kit.kind, {})
        if number is not None:               # one controller, one control: the other one loses it
            taken = self.of_controller.get(number, ()) if kind == "control" else [self.of_note[number][1]] if number in self.of_note else ()
            for other in taken:
                rows[other] = None
        rows[name] = number
        self.refresh()

    def _learn(self, kind, number):
        if self.learning is None or self.learning[0] != kind:
            return False
        self.assign(*self.learning, number)
        self.learned, self.learning = (*self.learning, number), None
        return True

    def feed(self, status, first=0, second=0):
        """Messages for the engine, often one."""
        if status >= 0xF0 or status < 0x80:
            return []
        kind, channel = status & 0xF0, (status & 0x0F) + 1
        if self.mapping.channel and channel != self.mapping.channel:
            return []
        if kind == 0x90 and second > 0:
            if self._learn("switch", first):
                return []
            if first in self.of_note:
                return [self.of_note[first]]
            return [("on", first, second)]
        if kind in (0x80, 0x90):
            return [] if first in self.of_note else [("off", first)]
        if kind == 0xE0:
            value = (first | second << 7) - 8192
            return [("bend", self.mapping.bend * value / (8191 if value > 0 else 8192))]
        if kind == 0xB0:
            if first == ALL_SOUND_OFF or first >= ALL_NOTES_OFF:
                return [("panic",)]
            if first == RESET:
                return [("bend", 0.0), ("reset",)]
            if first < ALL_SOUND_OFF and self._learn("control", first):
                return []
            return [("volume", (second / 100) ** 2) if name == "volume" else ("control", name, second / 127)
                    for name in self.of_controller.get(first, ())]
        return []


__all__ = ["CONTROLS", "Input", "Mapping", "MidiError", "Translator", "usual_switches"]
