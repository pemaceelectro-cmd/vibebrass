"""Presets on disk: the ones of VibeBrass, which are never written, and those of the person."""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..model.instrument import LAYERS
from . import ensembles, instruments, microphones
from .fields import PresetError, get

FACTORY = Path(__file__).resolve().parents[3] / "presets"
FOLDERS = {"instrument": "instruments", "ensemble": "ensembles", "microphones": "microphones"}
VERSIONS = {"instrument": (1,), "ensemble": (1,), "microphones": (1,)}
LARGEST = 20e6               # bytes, no preset comes near


def user_folder():
    """`VibeBrass` in the home folder, or $VIBEBRASS_HOME."""
    return Path(os.environ.get("VIBEBRASS_HOME") or Path.home() / "VibeBrass")


def _refuse(text):
    raise PresetError(f"{text} is not a number that a preset can hold")


def parse(text):
    """The content of a preset file, with its envelope checked."""
    try:
        doc = json.loads(text, parse_constant=_refuse)
    except (json.JSONDecodeError, RecursionError) as error:
        raise PresetError(f"not a JSON file: {error}") from error
    return check_envelope(doc)


def check_envelope(doc):
    if not isinstance(doc, dict) or doc.get("type") not in FOLDERS:
        raise PresetError("not an instrument, ensemble or microphone preset")
    if doc.get("schema_version") not in VERSIONS[doc["type"]]:
        raise PresetError(f"schema version {doc.get('schema_version')} is not supported: this file may come from a newer VibeBrass")
    for key in ("id", "name"):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            raise PresetError(f"the preset has no {key}")
    if doc["id"] != slug(doc["id"]):
        raise PresetError(f"the id {doc['id']!r} must be made of small letters, digits, - and _")
    if not isinstance(doc.get("parameters"), dict):
        raise PresetError("the preset has no parameters")
    if doc["type"] == "instrument":
        _with_fff(doc["parameters"].get("playing"))
    return doc


def _with_fff(playing):
    """A preset of before fff stopped at ff."""
    levels = playing.get("levels_db") if isinstance(playing, dict) else None
    if isinstance(levels, list) and len(levels) == len(LAYERS) - 1 and isinstance(levels[-1], (int, float)):
        levels.append(levels[-1] + 6.0)


def text_of(doc):
    """The same content always gives the same text."""
    return json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write(path, text):
    """All or nothing: a crash leaves the file as it was."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(name, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    except BaseException:
        name.unlink(missing_ok=True)
        raise


def slug(name):
    return re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_")[:60] or "preset"


@dataclass(frozen=True)
class Entry:
    id: str
    name: str
    path: Path
    factory: bool


class Library:
    def __init__(self, factory=FACTORY, user=None):
        self.factory, self.user = Path(factory), Path(user) if user else user_folder() / "presets"
        self.problems = []           # (path, message) of files left out
        self.refresh()

    def refresh(self):
        self.entries, self._docs, self.problems = {t: {} for t in FOLDERS}, {}, []
        for root, factory in ((self.factory, True), (self.user, False)):
            for type_, folder in FOLDERS.items():
                for path in sorted((root / folder).glob(f"*.{type_}.json")):
                    try:
                        doc = self.read(path, type_)
                        if doc["id"] in self.entries[type_]:
                            raise PresetError(f"the id {doc['id']} is already used")
                    except (PresetError, OSError, UnicodeDecodeError) as error:
                        self.problems.append((path, str(error)))
                        continue
                    self.entries[type_][doc["id"]] = Entry(doc["id"], doc["name"], path, factory)
                    self._docs[type_, doc["id"]] = doc

    @staticmethod
    def read(path, type_=None):
        if Path(path).stat().st_size > LARGEST:
            raise PresetError("this file is too large for a preset")
        doc = parse(Path(path).read_text(encoding="utf-8"))
        if type_ and doc["type"] != type_:
            raise PresetError(f"this is a {doc['type']} preset, not a {type_}")
        return doc

    def list(self, type_):
        """Presets of the person after those of VibeBrass, by name."""
        return sorted(self.entries[type_].values(), key=lambda e: (not e.factory, e.name.lower()))

    def load(self, type_, id_):
        """A copy, free to be changed."""
        if (type_, id_) not in self._docs:
            raise PresetError(f"the {type_} preset {id_} is missing")
        return copy.deepcopy(self._docs[type_, id_])

    def find(self, type_, id_, changed=()):
        """A copy of the one in `changed`, else of the saved one."""
        mine = next((d for d in changed if (d["type"], d["id"]) == (type_, id_)), None)
        return copy.deepcopy(mine) if mine else self.load(type_, id_)

    def is_factory(self, type_, id_):
        entry = self.entries[type_].get(id_)
        return bool(entry and entry.factory)

    def free_id(self, type_, name):
        base = slug(name)
        if base not in self.entries[type_]:
            return base
        return next(f"{base[:56]}_{k}" for k in range(2, 10**6) if f"{base[:56]}_{k}" not in self.entries[type_])

    def save(self, doc):
        """Write a preset of the person. The presets of VibeBrass are never written."""
        doc = check_envelope(copy.deepcopy(doc))
        type_, id_ = doc["type"], doc["id"]
        if self.is_factory(type_, id_):
            raise PresetError("the presets of VibeBrass are protected: save a copy under another name")
        self.build(doc)
        old = self.entries[type_].get(id_)
        path = old.path if old else self.user / FOLDERS[type_] / f"{id_}.{type_}.json"
        write(path, text_of(doc))
        self.entries[type_][id_] = Entry(id_, doc["name"], path, False)
        self._docs[type_, id_] = doc
        return path

    def build(self, doc, changed=()):
        """The object of the engine, or the `Scene` of an ensemble; PresetError if the preset cannot be used."""
        if doc["type"] == "ensemble":
            return self.scene(doc, changed)
        return {"instrument": instruments, "microphones": microphones}[doc["type"]].build(doc)

    def scene(self, doc, changed=()):
        """`ensembles.Scene`: musicians, room, seats and microphones, without a sound. changed: presets to use instead of the saved ones."""
        made = {id_: instruments.build(self.find("instrument", id_, changed)) for id_ in ensembles.instruments_of(doc)}
        return ensembles.build(doc, made, microphones.build(self.find("microphones", ensembles.microphones_of(doc), changed)))

    # One file to give a preset to someone, with all that it needs.
    def bundle(self, doc):
        """An ensemble with its instruments and microphones. The others need nothing."""
        doc = copy.deepcopy(doc)
        if doc["type"] == "ensemble":
            doc["embedded"] = [*(self.load("instrument", id_) for id_ in ensembles.instruments_of(doc)), self.load("microphones", ensembles.microphones_of(doc))]
        return doc

    def unpack(self, doc):
        """The preset of such a file. What it needs is saved when the library does not have it; a different preset with the same id gets a new one."""
        doc = copy.deepcopy(doc)
        parts = doc.pop("embedded", [])
        if not isinstance(parts, list):
            raise PresetError("what this file holds is not a list of presets")
        parts = [check_envelope(part) for part in parts]
        if any(part["type"] == "ensemble" for part in parts) or parts and doc["type"] != "ensemble":
            raise PresetError("only an ensemble holds other presets: instruments and microphones")
        for part in parts:                   # all are checked before any is written
            self.build(part)
        self.build(self._renamed(doc, {}), parts)
        names = {}
        for part in parts:
            type_, id_ = part["type"], part["id"]
            if self._docs.get((type_, id_)) == part:
                continue
            if (type_, id_) in self._docs:
                names[type_, id_] = part["id"] = self.free_id(type_, id_)
            self.save(part)
        return self._renamed(doc, names)

    @staticmethod
    def _renamed(doc, names):
        """The same ensemble, with the new ids of what it needs."""
        for row in get(doc, ("parameters", "musicians"), []) if doc["type"] == "ensemble" else ():
            row["instrument"] = names.get(("instrument", row["instrument"]), row["instrument"])
        for type_, id_ in doc.get("references", {}).items():
            doc["references"][type_] = names.get((type_, id_), id_)
        return doc
