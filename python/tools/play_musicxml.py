"""Play a MusicXML score (.musicxml, .xml or .mxl) with brass instruments: 48 kHz / 24-bit WAV files.

Usage: python python/tools/play_musicxml.py SCORE.mxl                      (lists the lines, one per player)
       python python/tools/play_musicxml.py SCORE.mxl OUTPUT.wav [--tracks] [--lines 1 2 5] [--instruments trumpet_bb horn_double ...]
           [--room chamber_hall] [--layout arc] [--human 1] [--ensemble brass_quintet] [--bars 1-8] [--transpose SEMITONES] [--speed 100] [--expression 100] [--vibrato]
Without --lines, the brass of the score play, or every line if there is none: 8 at most. Without --instruments, each is chosen from the name of its part.
--ensemble takes the musicians, the room and the microphones of a preset: its channel 1 plays the first line, and so on.
--tracks also writes each musician alone. These files have the same length and gain, and add up to the mix.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # small matrices: threads only cost time

import argparse
import sys
import time

from vibebrass.audition import note_name
from vibebrass.notation import musicxml, render
from vibebrass.notation.interpret import Reading, desks, tempo_of
from vibebrass.notation.musicxml import ScoreError
from vibebrass.performance.stage import LAYOUTS
from vibebrass.presets import ensembles
from vibebrass.presets.fields import PresetError
from vibebrass.presets.library import Library


def main():
    library = Library()
    known = sorted(library.entries["instrument"])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("score")
    p.add_argument("output", nargs="?", help="WAV file of the mix")
    p.add_argument("--lines", nargs="+", type=int, metavar="N")
    p.add_argument("--instruments", nargs="+", choices=known, metavar="ID", help="one for all the lines, or one for each: " + ", ".join(known))
    p.add_argument("--ensemble", choices=sorted(library.entries["ensemble"]), metavar="ID", help="a preset: " + ", ".join(sorted(library.entries["ensemble"])))
    p.add_argument("--room", choices=(render.DRY, *ensembles.SPACES), help="chamber_hall without it, or that of the ensemble; dry: one channel, at one metre")
    p.add_argument("--layout", choices=tuple(LAYOUTS), default="arc")
    p.add_argument("--human", type=float, default=1.0, help="how freely each musician plays, from 0 to 3")
    p.add_argument("--vibrato", action="store_true", help="on long notes")
    p.add_argument("--tracks", action="store_true")
    p.add_argument("--bars", metavar="FIRST-LAST", help="numbers printed in the score")
    p.add_argument("--transpose", type=int, metavar="SEMITONES", help="without it, a line that is mostly out of reach moves by octaves")
    p.add_argument("--speed", type=float, default=100.0, metavar="PERCENT")
    p.add_argument("--expression", type=float, default=100.0, metavar="PERCENT", help="0: as written, 200: twice the usual")
    args = p.parse_args()
    if not 10 <= args.speed <= 1000 or not 0 <= args.expression <= 200:
        sys.exit("--speed is between 10 and 1000, --expression between 0 and 200")
    try:
        score = musicxml.read(args.score)
        found = desks(score)
        lines = tuple(args.lines or render.proposed(found))
        if any(not 1 <= n <= len(found) for n in lines):
            sys.exit(f"--lines takes numbers from 1 to {len(found)}")
        if not args.output:
            print(" - ".join(x for x in (score.title, score.composer) if x) or "Untitled")
            print(f"{len(score.bars)} bars, {len(score.order())} with the repeats; {tempo_of(score)}")
            ids = render.cast(found, lines)
            for d in found:
                print(f"{'*' if d.number in lines else ' '}{d.number:3d}  {d.name:36.36s} {d.notes:5d} notes, {note_name(d.lowest)} to {note_name(d.highest)}   {ids[d.number]}")
            return
        first, _, last = (args.bars or "").partition("-")
        reading = Reading(first or None, last or first or None, args.transpose, args.speed / 100, args.expression / 100)
        if args.ensemble:
            doc = library.load("ensemble", args.ensemble)
            if args.room and args.room != render.DRY:
                doc["parameters"]["room"] = ensembles.room_values(args.room)
        else:
            chosen = [found[n - 1] for n in lines]
            ids = args.instruments or list(map(render.cast(found, lines).get, lines))
            ids = ids * len(chosen) if len(ids) == 1 else ids
            if len(ids) != len(chosen):
                sys.exit(f"--instruments: one, or one for each of the {len(chosen)} lines")
            doc = render.ensemble_of(chosen, ids, args.room if args.room in ensembles.SPACES else "chamber_hall", args.layout, args.human, args.vibrato)
        needed = {id_: library.load("instrument", id_) for id_ in ensembles.instruments_of(doc)}
        begin = time.perf_counter()
        done = render.Renderer().render(render.Request(args.score, lines, doc, needed, library.load("microphones", ensembles.microphones_of(doc)), reading,
                                                       args.room == render.DRY, args.output, args.tracks),
                                        lambda step: print(f"\r{step + (f' {100 * step.share:.0f} %' if getattr(step, 'share', None) is not None else ''):60s}", end="", flush=True))
        print("\r" + "\n".join(done.files) + f"\n{done.report()}\ncomputed in {time.perf_counter() - begin:.0f} s")
    except (PresetError, ScoreError, OSError) as error:
        sys.exit(f"\n{error}")


if __name__ == "__main__":
    main()
