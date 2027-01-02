# The editor

`launch.bat` or `./launch.sh`, or `python -m vibebrass.gui`. Five tabs, in the way of VibeStrings.

Changes can be undone (Ctrl+Z, Ctrl+Y). A preset of VibeBrass is never changed: "Save" then asks for a name. Yours are kept in `VibeBrass/presets` in your home folder, or in the folder that `VIBEBRASS_HOME` names.
"Export…" writes one file to give to someone.

## Instruments

| | |
|---|---|
| Form | Bore, lips, playing, sound; slide, sides of the horn and hand; each mute |
| Drawing | Mouthpiece, tube and bell, with the hand or the mute chosen in the bar at the bottom. Widths are enlarged |
| Resonances | Input impedance of the open tube. The ticks are the harmonics of the open note. The player sounds a little above the resonances, so the tube is a little longer than they ask |
| Intonation | Each note with its usual fingering, against equal temperament. A click shows the fingering and chooses the note to play |

▶ Note (F5) and ▶ Phrase (F6) compute a sound with the dynamics and the mute that are chosen, dry at one metre or in a hall, without vibrato. All sounds are played at the same level.

After a change of the bore, of the lips or of the playing, the notes have to be calibrated again: only those that are heard are, and the result is kept in `VibeBrass/cache`. A few seconds are usual for
a phrase of the trumpet. Noises need no calibration. A note that no setting of the lips can play is named instead of being played wrong.

## Ensemble

As many musicians as wanted, each with an instrument, a channel, a level and a way of playing. The layout gives the places: line, square, arc, two rows. The plan shows where each bell points; the conductor can be
dragged, and everyone follows. "All in unison" gives everyone the same part, and "Humanisation" (0 to 3) sets how freely all of them play, in unison or not.

▶ Phrase plays a few chords. The musicians play once; then the room, the places, the levels and the microphones only cost a new mix. "Hear" chooses everyone, or one musician in the room.
An ensemble uses the instruments as they were saved.

Horn 1 to 4, Trumpet 1 to 3, and Tenor trombone 1 and 2 are different instruments of one kind, so that an ensemble does not sound like one player copied. "Add" gives the new musician one that nobody plays yet, if there is one, and a score gives its lines different ones. The list of each musician changes that. Among the second and following ones, "Harmonics" in the Instruments tab is how far each harmonic is out of tune.

## Microphones

A stereo array and spot microphones, around one of the ensembles. They are moved and turned on the plan.

## Play

The instrument of the first tab, under a MIDI keyboard, the mouse or the keys of the computer. One player: the last key wins, and the one before comes back if it is still down. Two keys that overlap are slurred.

| Control | Controller | |
|---|---|---|
| Breath | 2 | From silence to fff; ff is at 87 %. **At a medium breath, mf, until it moves.** It never starts a note; the velocity sets the attack |
| Vibrato | 1 | Depth, none at first |
| Automatic vibrato | none | On long notes |
| Vibrato rate | 76 | |
| Brightness | 74 | |
| Hand | 4 | Of the plunger, from closed to open |
| Volume | 7 | |

Every controller can be changed: type its number, or press "Learn" and move it. The changes are kept. Articulations and mutes have silent keys, which are changed in the same way.
A controller reset (CC 121) puts the breath back in the middle.

A live player does not know what comes next. A staccato so has a fixed length, and a fall or a doit begins when the key goes up. Notes that the instrument does not have are not played, and are named at the bottom.

"Export to plug-in…" writes an [instrument file](INSTRUMENT_FILE.md) with every note and every mute, ready for [the plug-in](PLUGIN.md).
Ensembles are heard with ▶ Phrase or in the Score tab; the plug-in plays them live.

## Score

![The Score tab, with a fanfare for five](images/editor_score.png)

"Open score…" takes a MusicXML file, as MuseScore, Finale, Sibelius and Dorico export it. Two are in the folder `scores`. The list has one line per player: a staff of two horns gives two lines. A click in the first column chooses who plays, as many as wanted;
select one or more lines to change their instrument.

| | |
|---|---|
| Played by | "One musician per line" uses the list and the room, layout and humanisation beside it. "The Ensemble tab" uses the ensemble of that tab: channel 1 plays the first line ticked, channel 2 the second |
| To the Ensemble tab | Makes an ensemble of the musicians of the list, to set levels, seats, tuning and microphones, then plays the score with it |
| Room | "No room (dry)" gives one channel, at one metre from each bell |
| Bars, Speed | Try a few bars first. The numbers are those printed in the score |
| Transpose | Empty: as written. A line that is mostly out of reach moves by octaves |
| Create WAV… | The mix, 48 kHz and 24 bits, and one file per musician beside it, which add up to the mix |

The musicians play once: another room, other places or levels then only cost a new mix. The message at the bottom names the notes that were left out and what was not played as written.
[What is read in a score](ALGORITHMS.md#scores).
