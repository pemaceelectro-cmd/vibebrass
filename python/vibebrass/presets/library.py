"""Presets on disk: the ones of VibeBrass, which are never written, and those of the person."""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from . import instruments, microphones
from .fields import PresetError

FACTORY = Path(__file__).resolve().parents[3] / "presets"
FOLDERS = {"instrument": "instruments", "microphones": "microphones"}
VERSIONS = {"instrument": (1,), "microphones": (1,)}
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
        raise PresetError("not an instrument or microphone preset")
    if doc.get("schema_version") not in VERSIONS[doc["type"]]:
        raise PresetError(f"schema version {doc.get('schema_version')} is not supported: this file may come from a newer VibeBrass")
    for key in ("id", "name"):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            raise PresetError(f"the preset has no {key}")
    if doc["id"] != slug(doc["id"]):
        raise PresetError(f"the id {doc['id']!r} must be made of small letters, digits, - and _")
    if not isinstance(doc.get("parameters"), dict):
        raise PresetError("the preset has no parameters")
    return doc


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

    def build(self, doc):
        """The object of the engine; PresetError if the preset cannot be used."""
        return {"instrument": instruments, "microphones": microphones}[doc["type"]].build(doc)
