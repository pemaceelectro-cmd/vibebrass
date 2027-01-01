"""MusicXML scores: reading, sharing between the players, interpretation, and short renders to WAV files."""
import wave
import zipfile

import numpy as np
import pytest

from vibebrass import wav
from vibebrass.calibration import measure
from vibebrass.notation import musicxml, render
from vibebrass.notation.interpret import Reading, desks, interpret, tempo_of
from vibebrass.notation.musicxml import Bar, ScoreError, unfold
from vibebrass.performance.ensemble import Ensemble, Musician, passages
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file
from vibebrass.presets import ensembles
from vibebrass.presets.library import Library

INSTRUMENTS = {n: instrument_file.read(container.FOLDER / f"{n}.vbinst")[1:] for n in ("trumpet_bb", "trombone_tenor", "horn_double", "tuba_bb")}
SCORES = container.FOLDER.parent / "scores"
Q = 4                                                    # divisions of the files written here
TIME = "<attributes><divisions>4</divisions><key><fifths>1</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
BEAT = 0.6                                               # s, when the score gives no tempo


def n(name, length=Q, extra="", head="", voice=1, staff=1):
    """A note such as F#4, or a rest."""
    if name == "R":
        pitch = "<rest/>"
    else:
        alter = {"#": "<alter>1</alter>", "b": "<alter>-1</alter>"}.get(name[1:-1], "")
        pitch = f"<pitch><step>{name[0]}</step>{alter}<octave>{name[-1]}</octave></pitch>"
    duration = "" if "grace" in head else f"<duration>{length}</duration>"
    ties = "".join(f'<tie type="{k}"/>' for k in ("stop", "start") if f'<tied type="{k}"/>' in extra)
    return f"<note>{head}{pitch}{duration}{ties}<voice>{voice}</voice><type>eighth</type><staff>{staff}</staff>{f'<notations>{extra}</notations>' if extra else ''}</note>"


def slur(kind):
    return f'<slur type="{kind}" number="1"/>'


def art(*names):
    return "<articulations>" + "".join(f"<{x}/>" for x in names) + "</articulations>"


def tech(*names):
    return "<technical>" + "".join(f"<{x}/>" for x in names) + "</technical>"


def say(inside, sound=""):
    return f"<direction><direction-type>{inside}</direction-type>{sound}</direction>"


def words(text, sound=""):
    return say(f"<words>{text}</words>", sound)


def dynamic(name):
    return say(f"<dynamics><{name}/></dynamics>")


def wedge(kind):
    return say(f'<wedge type="{kind}"/>')


def both(first, second):
    """Two voices of a bar of 4/4."""
    return first + "<backup><duration>16</duration></backup>" + second


def written(tmp_path, *parts, name="score.musicxml"):
    """parts: (name, [content of each bar])."""
    listed = "".join(f'<score-part id="P{k}"><part-name>{title}</part-name></score-part>' for k, (title, _) in enumerate(parts))
    body = "".join(f'<part id="P{k}">' + "".join(f'<measure number="{i}">{TIME if i == 1 else ""}{bar}</measure>' for i, bar in enumerate(bars, 1)) + "</part>"
                   for k, (_, bars) in enumerate(parts))
    path = tmp_path / name
    path.write_text(f"<score-partwise><work><work-title>Test</work-title></work><part-list>{listed}</part-list>{body}</score-partwise>", encoding="utf-8")
    return path


def parts(tmp_path, *bars, name="Trumpet", on=None, **kw):
    """The `Played` of one staff, all its players."""
    score = musicxml.read(written(tmp_path, (name, bars)))
    found = desks(score)
    return interpret(score, found, [INSTRUMENTS[on or render.suggest(d)[0]][0] for d in found], Reading(**{"expression": 0.0, **kw}))


def played(tmp_path, *bars, **kw):
    return parts(tmp_path, *bars, **kw).parts[1].notes


def request(path, target=None, tracks=False, dry=False, space="small_room", ids=None, human=0.0, **kw):
    library = Library(user=path.parent / "none")
    score = musicxml.read(path)
    found = desks(score)
    chosen = [found[k - 1] for k in render.proposed(found)]
    doc = render.ensemble_of(chosen, ids or [render.suggest(d)[0] for d in chosen], space, human=human)
    return render.Request(str(path), tuple(d.number for d in chosen), doc, {i: library.load("instrument", i) for i in ensembles.instruments_of(doc)},
                          library.load("microphones", ensembles.microphones_of(doc)), Reading(**{"expression": 0.0, **kw}), dry, target and str(target), tracks)


def samples(path):
    with wave.open(str(path)) as file:
        assert (file.getframerate(), file.getsampwidth()) == (48000, 3)
        data = np.frombuffer(file.readframes(file.getnframes()), np.uint8).reshape(-1, 3)
        whole = data[:, 0].astype(np.int32) | data[:, 1].astype(np.int32) << 8 | data[:, 2].astype(np.int8).astype(np.int32) << 16
        return (whole / (2 ** 23 - 1)).reshape(-1, file.getnchannels())


# --- reading

def test_reads_transposing_parts_ties_and_compressed_files(tmp_path):
    horn = "<attributes><transpose><diatonic>-4</diatonic><chromatic>-7</chromatic></transpose></attributes>"
    path = written(tmp_path, ("Horn in F", [horn + n("C5", 16, '<tied type="start"/>'), n("C5", 8, '<tied type="stop"/>') + n("G4", 8)]))
    with zipfile.ZipFile(tmp_path / "a.mxl", "w") as archive:
        archive.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="in/a.xml"/></rootfiles></container>')
        archive.writestr("in/a.xml", path.read_text())
    for file in (path, tmp_path / "a.mxl"):
        score = musicxml.read(file)
        notes = interpret(score, desks(score), [INSTRUMENTS["horn_double"][0]], Reading(expression=0.0)).parts[1].notes
        assert [x.pitch for x in notes] == [65, 60] and notes[0].duration == pytest.approx(6 * BEAT) and score.title == "Test"


@pytest.mark.parametrize("text", ["", "not xml", "<html/>", "<score-partwise><part-list/></score-partwise>",
                                  '<score-partwise><part-list/><part id="a"><measure number="1"/></part></score-partwise>'])
def test_refuses_what_is_not_a_score(tmp_path, text):
    (tmp_path / "x.musicxml").write_text(text)
    with pytest.raises(ScoreError):
        musicxml.read(tmp_path / "x.musicxml")


@pytest.mark.parametrize("marks, order", [
    (({}, {"backward": 2}, {}), [0, 1, 0, 1, 2]), (({}, {"forward": True}, {"backward": 3}), [0, 1, 2, 1, 2, 1, 2]),
    (({}, {"ending": (1,), "backward": 2}, {"ending": (2,)}, {}), [0, 1, 0, 2, 3]),
    (({"backward": 2}, {"jumps": {"fine"}}, {}, {"jumps": {"da capo"}}), [0, 0, 1, 2, 3, 0, 1]),
    (({}, {"jumps": {"segno"}}, {"jumps": {"to coda"}}, {"jumps": {"dal segno"}}, {"jumps": {"coda"}}, {}), [0, 1, 2, 3, 1, 2, 4, 5])])
def test_order_of_the_bars(marks, order):
    assert unfold([Bar("", **m) for m in marks]) == order


@pytest.mark.parametrize("name, id_", [
    ("Trumpet in Bb 1", "trumpet_bb"), ("Trompette", "trumpet_bb"), ("Tromba II", "trumpet_bb"), ("Cornet à pistons", "trumpet_bb"), ("Flügelhorn", "trumpet_bb"), ("Trombone 1", "trombone_tenor"),
    ("Posaune", "trombone_tenor"), ("Bass Trombone", "trombone_bass"), ("Trombone basse", "trombone_bass"), ("Horn in F", "horn_double"), ("Cor en fa", "horn_double"),
    ("Corno I", "horn_double"), ("Tuba", "tuba_bb"), ("Sousaphone", "tuba_bb"), ("English Horn", None), ("Cor anglais", None), ("Violin", None), ("Flute", None)])
def test_instruments_are_found_from_the_names(tmp_path, name, id_):
    found = desks(musicxml.read(written(tmp_path, (name, [n("Bb3", 16)]))))[0]
    assert render.suggest(found) == (id_, True) if id_ else not render.suggest(found)[1]


# --- who plays what

def test_a_staff_is_shared_between_its_players(tmp_path):
    chord = n("F4", 8) + n("D4", 8, head="<chord/>") + n("G4", 8)
    found = parts(tmp_path, chord, both(n("A4", 16), n("R", 8, voice=2) + n("F4", 8, voice=2)), words("1.") + n("C5", 16), words("a 2") + n("Bb4", 16), name="Horns")
    first, second = ([(x.pitch, round(x.start / BEAT, 2)) for x in found.parts[c].notes] for c in (1, 2))
    assert first == [(65, 0), (67, 2), (69, 4), (72, 8), (70, 12)]
    assert second == [(62, 0), (67, 2), (65, 6), (70, 12)]                 # a lone note is for both, except under a rest and "1."


def test_all_the_brass_play_or_every_line_without_brass(tmp_path):
    bar = [n("C4", 16)]
    found = desks(musicxml.read(written(tmp_path, ("Flute", bar), *((f"Trumpet {k}", bar) for k in range(9)), ("Tuba", bar))))
    assert render.proposed(found) == list(range(2, 12))
    assert render.proposed(desks(musicxml.read(written(tmp_path, ("Flute", bar), ("Oboe", bar))))) == [1, 2]


def test_a_line_moves_only_if_it_is_mostly_out_of_reach(tmp_path):
    high = parts(tmp_path, n("C7", 8) + n("D7", 8), name="Flute", on="trombone_tenor")
    assert high.moved[1] % 12 == 0 and high.moved[1] < 0
    low = parts(tmp_path, n("C2") + n("C5") + n("D5") + n("E5"))
    assert not low.moved and [x.pitch for x in low.parts[1].notes] == [36, 72, 74, 76]                         # refused later, and named


# --- interpretation

def test_slurs_and_articulations(tmp_path):
    a = played(tmp_path, n("G4", extra=slur("start")) + n("A4") + n("A4") + n("B4", extra=slur("stop")), n("G4", extra=art("staccato")) + n("G4", extra=art("accent"))
               + n("G4", extra=art("tenuto")) + n("G4", extra=art("strong-accent")), n("G4", extra=slur("start") + art("staccato")) + n("A4", extra=slur("stop") + art("staccato")) + n("B4", 8))
    assert [x.articulation for x in a] == ["legato", "tenuto", "legato", "normal", "staccato", "accent", "tenuto", "accent", "tenuto", "tenuto", "normal"]
    assert a[7].layer > a[5].layer and a[7].duration < a[5].duration and a[8].duration < 0.8 * BEAT


def test_dynamics_and_hairpins_reach_the_breath(tmp_path):
    found = parts(tmp_path, dynamic("p") + n("G4", 8) + n("G4", 8), wedge("crescendo") + n("A4", 16) + wedge("stop"), dynamic("f") + n("B4", 8) + dynamic("fp") + n("C5", 8))
    notes, breath = found.parts[1].notes, found.parts[1].breath
    assert [x.layer for x in notes] == pytest.approx([1, 1, 1, 3, 3.4])
    assert np.interp([0.5, 2.0, 4 * BEAT + 0.1, 8 * BEAT - 0.1, 9 * BEAT, 10 * BEAT + 0.02, 12 * BEAT - 0.1], *breath) == pytest.approx([1, 1, 1.1, 2.9, 3, 3.4, 1.2], abs=0.1)
    assert np.all(np.diff(breath[0]) >= 0)
    assert parts(tmp_path, dynamic("p") + n("G4", 16)).parts[1].breath is None


def test_mutes_and_the_hand_follow_the_words_and_the_signs(tmp_path):
    bar = words("con sord.") + n("G4") + words("cup mute") + n("G4") + words("senza sord.") + n("G4") + words("harmon mute") + n("G4")
    assert [x.mute for x in played(tmp_path, bar)] == ["straight", "cup", "", "harmon"]
    signs = words("plunger") + n("G4", extra=tech("stopped")) + n("G4", extra=tech("open")) + n("G4", extra=tech("stopped", "open")) + n("G4")
    assert [(x.mute, x.opening) for x in played(tmp_path, signs)] == [("plunger", 0.0), ("plunger", 1.0), ("plunger", (0.0, 1.0)), ("plunger", 0.5)]
    horn = parts(tmp_path, n("G4", extra=tech("stopped")) + n("G4") + words("gestopft") + n("G4") + words("offen") + n("G4"), name="Horn")
    assert [x.stopped for x in horn.parts[1].notes] == [True, False, True, False]
    other = parts(tmp_path, words("bucket mute") + n("Bb2", 16), name="Tuba")
    assert other.parts[1].notes[0].mute == "straight" and "bucket mute (played with the straight mute)" in other.remarks


def test_effects_of_jazz(tmp_path):
    a = played(tmp_path, n("G4", extra=art("scoop")) + n("G4", extra=art("falloff")) + n("G4", extra=art("doit")) + words("fall") + n("G4"),
               words("flz.") + n("G4", 8) + words("ord.") + n("G4", 8))
    assert [(x.approach < 0, np.sign(x.leave)) for x in a[:4]] == [(True, 0), (False, -1), (False, 1), (False, -1)] and [x.flutter for x in a[4:]] == [1, 0]
    slide = played(tmp_path, n("Bb3", 8, '<glissando type="start"/>') + n("F3", 8, '<glissando type="stop"/>'), name="Trombone")
    assert [x.articulation for x in slide] == ["glissando", "normal"]


def test_swing_moves_the_second_eighths_only(tmp_path):
    bar = n("G4", 2) + n("A4", 2) + n("B4", 3) + n("C5", 1) + n("D5", 8)
    starts = [x.start / BEAT for x in played(tmp_path, words("Swing") + bar, words("Straight") + bar)]
    assert starts == pytest.approx([0, 2 / 3, 1, 1.75, 2, 4, 4.5, 5, 5.75, 6])
    sign = say("<words>x</words>", "<sound><swing><first>3</first><second>2</second></swing></sound>")
    assert played(tmp_path, sign + bar)[1].start == pytest.approx(0.6 * BEAT)


def test_ornaments_and_strokes_are_notes(tmp_path):
    trill, turn = "<ornaments><trill-mark/></ornaments>", "<ornaments><turn/></ornaments>"
    a = played(tmp_path, n("E4", 8, trill) + n("F#4", 8, turn))
    first = [x for x in a if x.start < 2 * BEAT - 0.01]
    assert {x.pitch for x in first} == {64, 66} and len(first) > 8 and first[0].pitch == first[-1].pitch == 64                # F sharp is in the key
    assert all(x.articulation == "legato" for x in first[:-1]) and [x.pitch for x in a[len(first):]] == [67, 66, 64, 66]
    strokes = '<ornaments><tremolo type="single">{}</tremolo></ornaments>'
    b = played(tmp_path, n("G4", 8, strokes.format(1)) + n("G4", 8, strokes.format(3)))
    assert [x.flutter for x in b] == [0] * 4 + [1]


def test_grace_notes_come_before_the_beat(tmp_path):
    g, b, a = played(tmp_path, n("G4") + n("B4", head='<grace slash="yes"/>') + n("A4", 12))
    assert g.start + g.duration == pytest.approx(b.start) and a.start == pytest.approx(BEAT) and 0.04 < b.duration < 0.1
    slow = played(tmp_path, n("G4") + n("B4", head="<grace/>") + n("A4", 12))
    assert slow[1].start == pytest.approx(BEAT) and slow[2].start == pytest.approx(1.5 * BEAT)


def test_time_follows_the_whole_score(tmp_path):
    path = written(tmp_path, ("Trumpet", [words("Fast", '<sound tempo="120"/>') + n("G4", 16), n("G4", 16, "<fermata/>"), n("A4", 16)]), ("Tuba", [n("C2", 16)] * 3))
    score = musicxml.read(path)
    out = interpret(score, desks(score), [INSTRUMENTS["trumpet_bb"][0], INSTRUMENTS["tuba_bb"][0]], Reading(expression=0.0)).parts
    starts = [[x.start for x in out[c].notes] for c in (1, 2)]
    assert starts[0] == starts[1] and starts[0][1] == pytest.approx(2.0) and starts[0][2] > 4.3
    assert tempo_of(score).startswith("tempo: 120")


def test_bars_are_chosen_by_their_numbers(tmp_path):
    a = played(tmp_path, dynamic("ff") + words("cup mute") + n("G4", 16), n("A4", 16), n("B4", 16), first="2", last="2")
    assert [(x.pitch, x.layer, x.start, x.mute) for x in a] == [(69, pytest.approx(3.7), 0.0, "cup")]         # what was said before still holds
    with pytest.raises(ScoreError, match="no bar 9"):
        played(tmp_path, n("G4", 16), first="9")


# --- the player and the ensemble

def test_a_short_note_is_left_while_the_lips_still_buzz():
    """Their opening was negative for a moment, which a slur turned into no number at all."""
    player = Player(*INSTRUMENTS["trumpet_bb"], Style(life=0))
    with np.errstate(invalid="raise"):
        out, _ = player.render([Note(0.05 * k, 0.05, p, 3, "legato") for k, p in enumerate((70, 72, 74, 72) * 3)] + [Note(0.6, 0.4, 70)])
    assert np.all(np.isfinite(out)) and measure.cents(measure.pitch(out[int(0.75 * 96000):int(0.95 * 96000)], 96000, 466.0)[0], 466.0) == pytest.approx(0, abs=30)


def test_a_long_part_is_cut_where_the_player_rests():
    notes = [Note(k, 0.9, 70) for k in range(30)] + [Note(33 + k, 0.9, 72) for k in range(30)]
    cut = passages(notes)
    assert [len(part) for _, part in cut] == [30, 30] and cut[1][0] == pytest.approx(32.7) and passages([]) == []
    few = [Note(0.0, 0.4, 70), Note(21.5, 0.5, 70), Note(22.0, 0.5, 72)]
    ahead = Ensemble([Musician(*INSTRUMENTS["trumpet_bb"], 1)], human=0).play({1: few}).players[0].ahead
    assert len(passages(few)) == 2 and not ahead[int(1.5 * wav.RATE):int(21 * wav.RATE)].any()
    for start, f in ((0.0, 466.16), (21.5, 466.16), (22.0, 523.25)):
        found = measure.pitch(ahead[int((start + 0.15) * wav.RATE):int((start + 0.35) * wav.RATE)].astype(float), wav.RATE, f)[0]
        assert abs(measure.cents(found, f)) < 30


# --- sound

def test_the_tracks_add_up_to_the_mix(tmp_path):
    path = written(tmp_path, ("Trumpet", [n("R", 4) + n("Bb4", 4), n("R", 8)]), ("Horn", [n("F4", 8), n("R", 8)]), ("Tuba", [n("R", 8), n("C2", 8)]))
    kept, news = render.Renderer(), []
    done = kept.render(request(path, tmp_path / "mix.wav", True, last="1"), news.append)
    assert [f.rsplit("mix", 1)[1] for f in done.files] == [".wav", "_01_trumpet.wav", "_02_horn.wav"] and done.sound is None and done.silent == ["Tuba"]
    mix, *tracks = map(samples, done.files)
    assert mix.shape[1] == 2 and np.max(np.abs(mix)) == pytest.approx(wav.PEAK, abs=1e-4) and np.max(np.abs(mix - sum(tracks))) < 1e-5
    assert not tracks[0][:int((render.LEAD + BEAT) * 48000)].any() and [s.share for s in news if getattr(s, "share", None)][-1] == 1.0
    assert not list(tmp_path.glob(".*.tmp"))
    # Another room does not make them play again; the sound that is heard is that of the file.
    key = kept.key
    heard = kept.render(request(path, last="1"))
    assert kept.key is key and np.max(np.abs(heard.sound - mix)) < 1e-5
    dry = kept.render(request(path, dry=True, last="1"))
    assert kept.key is key and dry.sound.ndim == 1 and dry.seconds < heard.seconds


def test_what_is_not_played_is_said(tmp_path):
    path = written(tmp_path, ("Trumpet", [n("C2") + n("Bb4", 12)]), ("Horn", [n("F4", 16)]))
    done = render.Renderer().render(request(path, dry=True))
    assert done.refused == {"Trumpet": [36]} and "Trumpet C2" in done.report() and "1 note out of reach" in done.report()
    asked = request(path, dry=True)
    asked.ensemble["parameters"]["musicians"].pop()
    assert render.Renderer().render(asked).unheard == ["Horn"]
    with pytest.raises(ScoreError, match="choose lines"):
        render.Renderer().render(render.Request(**{**vars(asked), "desks": (1, 7)}))


def test_the_brass_of_an_orchestra_play_together(tmp_path):
    """3 trumpets, 4 horns, 2 tenor trombones, a bass trombone and a tuba."""
    section = [*((f"Trompette {k}", "Bb4") for k in (1, 2, 3)), *((f"Cor {k}", "F4") for k in (1, 2, 3, 4)), *((f"Trombone ténor {k}", "D4") for k in (1, 2)),
               ("Trombone basse", "Bb2"), ("Tuba", "Bb1")]
    path = written(tmp_path, ("Violons", [n("D5", 16)]), *((name, [n(pitch, 4) + n("R", 12)]) for name, pitch in section))
    found = desks(musicxml.read(path))
    playing = render.proposed(found)
    ids = [render.cast(found)[k] for k in playing]
    assert ids == ["trumpet_bb", "trumpet_bb_2", "trumpet_bb_3", "horn_double", "horn_double_2", "horn_double_3", "horn_double_4",
                   "trombone_tenor", "trombone_tenor_2", "trombone_bass", "tuba_bb"]
    done = render.Renderer().render(request(path, tmp_path / "mix.wav", True, space="chamber_hall", ids=ids, human=1.0))
    assert len(done.files) == 12 and done.notes == 11 and not (done.refused or done.silent or done.unheard)
    mix, *tracks = map(samples, done.files)
    assert np.max(np.abs(mix - sum(tracks))) < 1e-5 and all(t.any() for t in tracks)


@pytest.mark.parametrize("name, lines", [("quintet_fanfare", 5), ("swing_blues", 4)])
def test_every_note_of_the_scores_of_the_repository_is_played(name, lines):
    score = musicxml.read(SCORES / f"{name}.musicxml")
    found = desks(score)
    assert len(found) == lines and all(render.suggest(d)[1] for d in found)
    made = [INSTRUMENTS[render.suggest(d)[0]] for d in found]
    out = interpret(score, found, [i for i, _ in made])
    assert not out.remarks and not out.moved
    for (instrument, calibration), part in zip(made, out.parts.values()):
        assert not Player(instrument, calibration).refused(part.notes)
