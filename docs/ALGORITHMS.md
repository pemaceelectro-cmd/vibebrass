# How the instruments work

All figures were measured on this code on 2026-12-30, on a cloud machine with 4 cores. The timbre and the slurs were set again on 2026-12-31, and so were the figures
about them. The lips and the levels
were set by measurement; the trumpet was then listened to and its slurs corrected. The staccatos of the trombones were corrected in the same way.
Nobody had listened to the tuba when this was written.

The mutes were set against the bands published for real ones, and not yet listened to when this was written.

The figures are those of the trumpet. [The mutes](#mutes) have their own part. What is different in [a trombone](#trombones) in [a horn](#double-horn) and in [a tuba](#tuba) is at the end.

## Model

One player is one loop at 96 kHz (`python/vibebrass/dsp/brass_kernel.py`).

| Part | Model |
|---|---|
| Lips | One mass on a spring, opened by the pressure of the mouth. They are round: a small opening is also narrow. Flow after Bernoulli |
| Cup and throat | A compliance and an inertance, solved together with the flow, without a delay |
| Backbore and leadpipe | 86 short cylinders, one sample of travel each. Waves scatter where the radius changes |
| Tube | A delay line each way. On the way out the crests travel faster than the troughs: this makes loud notes brassy |
| Valves | They lengthen the tube. A valve that moves fades from one length to the other in 20 ms, or glides (see Slurs) |
| Bell | Two finite impulse responses, computed from the bore: what comes back (768 taps) and what is heard at 1 m on the axis (256 taps) |

The filters come from the transfer matrices of the bore (`model/bore.py`): short lossy cylinders, and the radiation of a baffled piston. A test plays
the impulse response of the loop and compares it with these matrices: the resonances are within 12 cents and 1.5 dB.

## Bore

`tune_bore.py` moves seven dimensions of a usual trumpet until the resonances 2 to 10 make a harmonic series. They were then within 10 cents of it.
The first resonance stays far too low, as on a real trumpet. The tube is 45 mm longer than that fit, because the lips sound above the resonances.

The dimensions are plausible ones, not those of a measured instrument.

## Timbre

The spectra were compared with 455 notes of real instruments, pp, mf and ff, from [TinySOL](https://zenodo.org/records/3685367) (Ircam, CC BY 4.0): trumpet, horn, trombone and bass tuba. Nothing of it is in the program.

With lips that open at once over their whole width, the soft notes of the horn, the trombones and the tuba had 15 to 20 dB too much between 1.5 and 4 kHz; the trumpet was close. The opening of round
lips is `width · y² / (y + r)`, with `y` its height and `r` 0.1 to 0.25 mm at B flat 3 (`Lips.roundness`), less for higher notes, which use less of the lips. It closes softly instead of at once, and the
treble of soft notes goes down. The difference is now usually 5 to 10 dB or less. Loud notes, whose treble is made by the tube, change little with them.
The notes of TinySOL were recorded in a room and close to the bell, so a few dB mean nothing.

With the whole steepening that the physics gives (brassiness 100 %), the fortissimo of the trumpets and of the horns sounded saturated rather than brassy. On 2027-01-02 it was compared with two series of
real notes, TinySOL and those of the [University of Iowa](https://theremin.music.uiowa.edu/MIS.html) (one player of each instrument, without a room). Medians, dB of each band against the whole sound:

| ff | 1 to 2 kHz | 2 to 4 | 4 to 8 | 8 to 16 |
|---|---|---|---|---|
| Trumpet, Iowa | -1.6 | -9 | -26 | -52 |
| Trumpet, TinySOL | -5.4 | -6 | -7 | -19 |
| Model, 100 % | -5.6 | -5 | -9 | -22 |
| Model, 50 %, now | -4.8 | -5 | -14 | -36 |
| Horn, Iowa | -13 | -19 | -35 | -56 |
| Horn, TinySOL | -15 | -22 | -36 | -59 |
| Model, 100 % | -5 | -11 | -30 | -56 |
| Model, 42 %, now | -7 | -18 | -45 | -71 |

The two trumpets disagree: TinySOL is as bright as the model was, with the microphone close to the bell, and the ff of Iowa is hardly louder than its mf. The model is now between the two, by choice, after a listener
found it too harsh. Both horns say that it was too bright. Changing the lips instead (`ratio_loud`) also took the 1 to 4 kHz away, which makes the sound dull. The trombones and the tuba did not change.
The other trumpets have 45 and 55 %, the other horns 40, 50 and 45 %. The notes of the horns that the hand stops keep about the whole of it (`stopped_brassiness`): that is what makes them metallic.

## Calibration

The lips follow one rule for every note (`Lips` in `model/instrument.py`): a mass that falls with the pitch, and a frequency that is 79 % of that
of the note at pp and 72.5 % at ff. For each of the 33 notes and 5 dynamics, `calibration/notes.py` then finds two numbers: the pressure of
the mouth that gives the wanted level, and `trim`, the small change of length that gives the wanted pitch.

- Every trial starts from silence, and the note must also come when the lips rise to it from below, and when they come down from 2 % too high: a loud attack could throw a few high notes a semitone up. Four high notes (81 to 84) needed lips set 2 to 4 % higher for that.
- Result, E3 to C6, pp to ff: pitch within 1 cent, level within 0.3 dB. Pressures from 1 to 7.4 kPa, trims from -63 to +29 cents.
- Median centre of the spectrum: 750 Hz at pp, 980 Hz at mf, 1780 Hz at ff.
- It takes 17 s.

`trim` is large for the lowest notes. A real player does this with the embouchure; here the tube gives it, which is simpler and always lands on the note.

## Intonation

By default the pitch is that of the instrument: whole harmonics (the 5th is 14 cents flat), and valve combinations that are too short
(1+2, 1+3 and 1+2+3 are sharp). `slide_use` says how much of the error of 1+3 and 1+2+3 the player corrects with the third slide: half, by assumption.
`Style.equal` goes from there (0) to equal temperament (1). It moves the lips and the tube together; the error stays under 3 cents.

## Playing (`performance/player.py`)

- **One note at a time.** The last one wins, and the one before comes back if it is still held. Notes that overlap, or that are marked legato, are slurred.
- **Range.** Notes that the instrument does not have are left out and returned to the caller.
- **Breath.** A curve of the controller replaces the dynamics of the notes. At zero it silences them; it never starts one.
- **Attacks.** By itself a low note takes up to 0.3 s to build up, since it grows from almost nothing. The lips therefore start by buzzing at the pitch of the note,
  as a player does without the instrument: their opening at rest swings for a few periods, until the tube answers. They also part from closed.
  There is very little extra breath at the start (`push`), and the lips lose as much energy as later: more help of that kind makes a loud and bright burst, heard as a click. Time to
  80 % of the level, mf, trumpet: 80 ms at most (E3), and under 60 ms from B flat 4 up. On every instrument, the highest pulse of the start is less than 4.7 dB above the held note,
  and less than 3.3 dB in nine notes out of ten. A legato phrase starts more softly and a little later.
- **Bloom.** Real tongued notes start soon but reach their level late, and their treble last; the model was there at once, like a staccato. So 40 % of the breath is missing when
  a note starts, and comes within 50 ms (`Articulation.bloom`, `BLOOM_TIME`): less for notes that rise slowly by themselves, for an accent, for a horn stopped by hand,
  for notes under 0.2 s,
  and for a high velocity when played live; on the tuba only the high notes have some; none for staccato and staccatissimo, which did not change. Time from 20 dB below the level of the note to 3 dB and to 1 dB below it, mf, middle case, in ms:

  | | TinySOL (Zenodo 3685367) | before | now |
  |---|---|---|---|
  | Trumpet | 103, 178 | 18, 23 | 33, 70 |
  | Horn | 35, 129 | 33, 48 | 49, 74 |
  | Tenor trombone | 53, 93 | 33, 45 | 45, 77 |
  | Tuba | 45, 80 | 66, 76 | 69, 83 |

  In some 1600 tongued notes of chorales (ChoraleBricks, Zenodo 20849469), from 10 dB to 1 dB below the level: trumpet 62 ms, horn 53, trombone 88, tuba 44; the model had 18, 31, 29 and 61,
  and has 57, 54, 51 and 70.
  Players differ much: 33 short notes of one trumpeter with the microphone at 1 cm (T-IPT, Zenodo 23370722) take 22 ms to 1 dB, as the model did. The bloom is set between these. The room of the
  recordings explains little of it: a room added to the model moved these times by 15 ms or so. The low notes of the tuba are still slower than real ones, for another reason: they build up slowly.
- **Short notes** last at least the time that they need to speak, or their written length. Staccato and staccatissimo reach the level of normal notes, within
  3.2 dB, a little above since the normal notes bloom, and accents are about 3 dB louder. They take more breath from beginning to end (`weight`), not only at the start.
- **Slurs.** When the harmonic changes, the lips buzz on the new note and the valves fade from one length to the other. When it does not, the length glides instead: two lengths
  heard at once can cancel the harmonic that the lips hold. The breath eases before the change and comes back over 20 to 80 ms (`easing`, `YIELD`).
  It used to hold until the change and then to lose up to half in 5 ms, so that each note stopped short and the slurs sounded rough. Real players let go of a note before they leave it. Measured on 665 slurs
  of two trumpet players (T-IPT) and some 230 joined notes of chorales (ChoraleBricks), against 100 to 160 slurs of the model, p to f, medians:

  | | Dip, real | Dip, model | Time from -1.5 dB to the lowest, real | The same, model |
  |---|---|---|---|---|
  | Trumpet | 8.5 dB (T-IPT), 9.9 | 8.0 dB (before, 7.0) | 16 ms (T-IPT), 46 | 23 ms (before, 16) |
  | Tenor trombone | 6.7 dB, only 19 slurs | 7.4 dB (7.0) | 34 ms | 26 ms (17) |
  | Horn | 8.6 dB | 7.7 dB (6.1) | 28 ms | 29 ms (19) |
  | Tuba | 6.1 dB, only 10 slurs | 7.9 dB (6.2) | 45 ms | 37 ms (23) |
  The chorales may hold notes that are tongued lightly, and T-IPT was played there with a harmon mute, with the microphone close: the model is set between the two. The breath now eases over 30 to 50 ms before the change, and what a moving valve
  stops comes 15 to 20 ms earlier. Played live, only the 18 ms between the key and the new note are there for it.
  The buzz takes over from the swing that the lips have at that instant (`BUZZ` in `dsp/brass_kernel.py`, `Leap.lead`). It used to start anywhere in that swing, and when it was against it the lips
  stopped: the same slur left a hole of 0 to 0.1 s by chance. Each instrument has its leaps (`LEAPS` in `performance/player.py`), apart for steps, wider intervals, and those that touch the 2nd harmonic.
  They were set by a search over the slurs of each kind, for few holes, few pulses that stand out, and a dip of 3 dB at least: a slight dip between two notes is wanted, on
  every instrument, since a stronger buzz fills it but the new note then sounds tongued. Of a third of the slurs of 1 to 12 semitones, half of them p and half between mf and f, measured before the breath eased ahead of the change:

  | | Middle dip | More than 6 dB down: one in ten, worst | Slurs of more than 40 ms | A pulse stands out by: one in ten, worst |
  |---|---|---|---|---|
  | Trumpet | 6.6 dB (5.5) | 18, 45 ms (14, 34) | 3 of 424 (0) | 1.1, 3.1 dB (1.2, 3.2) |
  | Tenor trombone | 6.6 dB (7.6) | 25, 83 ms (40, 102) | 16 of 318 (32) | 1.9, 7.3 dB (1.5, 5.7) |
  | Bass trombone | 6.6 dB (7.5) | 25, 70 ms (40, 101) | 14 of 308 (31) | 1.6, 5.0 dB (1.9, 7.0) |
  | Horn | 6.4 dB (6.0) | 18, 97 ms (15, 93) | 13 of 584 (9) | 1.2, 5.2 dB (0.8, 4.7) |
  | Tuba | 8.5 dB (8.2) | 33, 67 ms (32, 81) | 30 of 456 (21) | 0.7, 3.6 dB (0.4, 3.3) |
  In brackets, before; for the trumpet, the horn and the tuba, before the bent notes of the next paragraphs, and with the small variations of the player. The highest pulses are those of the tenor trombone, when the slide alone goes up in the low notes: the tube that shortens makes them swell. Notes less than 1 ms apart touch.
- **Slurs of the trumpet.** They follow about 1100 slurs of two real players (scales and arpeggios of the T-IPT dataset, Zenodo 23370722) and the pitch of ten pieces of the URMP dataset. There the lips
  bend the end of the note before towards the next one: by about 10 cents 40 ms before the change, and 20 to 80 cents 15 ms before, more downwards and for wide intervals. The new note starts a little
  flat. The level dips by 6 to 12 dB, also when a valve moves and the harmonic stays, and from 2 to 20 dB from one slur to the next. The model jumped between two even notes, with a dip of 2 dB on one harmonic, always the same.
  `Player._bent` gives the bend, the flat start, what a moving valve stops of the breath, and how each slur differs (`Style.life`). Medians are now within those of the two players or close to them; the spread stays smaller than theirs, since the deepest
  dips would leave holes in the low notes. Played live, the bend begins when the key goes down, and the new note comes 18 ms later.
- **Slurs of the horn and of the tuba.** The same, with their own amounts (`BENDS` in `performance/player.py`). The horn follows 47 changes of note on one harmonic that real players joined closely (ChoraleBricks dataset,
  Zenodo 20849469, where many notes are tongued: only the changes under 45 to 60 ms were kept) and the pitch of four pieces of URMP: the level dips by about 6 dB when a valve moves, where the model gave 2 to 3, and the note
  before is bent by about 20 cents upwards, less downwards. Hardly any joined notes of a real tuba were found: it is set like the horn, by assumption, with less bend and more time. Their low notes and wide intervals stop easily,
  so that the valves then stop less of the breath, and the breath eases by what `Leap` says, times the factor of `YIELD`, without growing from one slur to the next.
- **Vibrato.** On the wheel, zero by default, or automatic on notes longer than half a second.
- **Noises.** Breath (turbulence that follows the flow) and valves (a small synthetic knock, 48 dB at 1 m), both adjustable.
- **Brightness.** A shelf of ±7 dB above 2 kHz on what is heard. The deeper settings, lip frequency and brassiness, are in the preset and ask for a new calibration.

## Room

`acoustics/` is the room of VibeStrings, itself a simplified VibeReverb. `performance/stage.py` sends the sound of the axis to the direct path, and a duller one to
the reflections, since a bell sends its high notes forward. Bells are taken as pointing at the microphones.

## Load

About 4 % of a core for one player, without the room.

## Trombones

A tenor with one thumb valve (F) and a bass with two (F, G flat, and D with both). Same model, same rules for the lips; what follows is what changes.

- **Bore.** Fitted like that of the trumpet, from the usual sizes of a 13.9 mm and a 14.3 mm tenor and bass. The resonances 3 to 10 are within 35 cents of a
  harmonic series, the second is about 45 cents lower, and the first far too low. The bell is twice as long, so its responses are too: 1536 taps for what comes back,
  1024 for what is heard, less the first part of the travel.
- **Slide** (`SlideInstrument` in `model/instrument.py`). Its length is continuous, up to 1.36 m of tube: the seventh position is 62 cm out, and there is a little more.
  The response of the bell, which holds the losses of the whole way, is computed for 5 places of the slide per combination of valves, and the nearest is used.
  The part of the slide that is out does not make the wave steeper; the low positions are therefore a little less brassy than they should be.
- **Positions.** Each note takes the harmonic and valves that move the slide the least, a valve being worth two semitones. The 7th harmonic is used, in short positions.
  `slide_use` is how much of the error of a harmonic the slide corrects: 80 %, by assumption. All the way in it cannot: D4 and D5 stay 14 cents flat.
- **Calibration.** Tenor C2 to D5, bass B flat 1 to B flat 4, pp to ff. The other ways to play each note, with one valve
  at most, are calibrated as well, for the glissandos. The lips are set a little higher than on the trumpet, 81 % at pp and 74 % at ff.
- **Attacks.** Time to 70 % of the level: 45 ms in the middle case, 107 ms at most (B flat 1).
- **Glissando.** A note marked `glissando` slides to the next one, which must touch it, and arrives when that one starts. Both are played on one harmonic with the same valves, so
  an interval of more than six semitones is impossible, and some smaller ones are too, as on the real instrument. The first note is then slurred to the second, and
  `Player.broken_glissandos` reports it. The way of the slide is a gesture of the arm (`Player._arm`): it starts early or late, is never quite even, and the breath gives
  way a little, so that no two are alike. The lips follow 6 ms later upwards and 18 ms downwards, which changes the timbre on the way. These amounts are assumed. The level dips by 5 dB at most.
- **Slurs.** `slide_path` follows the median pitch of about 400 pairs of joined notes in seven pieces played by real trombones (pitch annotations of the URMP dataset). When only the slide moves, it is heard leaving 90 ms before the
  new note, crosses the middle very fast and arrives 55 ms after; both are longer for a long way. A light tongue takes 45 % of the breath in the middle: the level dips by about 5 dB. With a
  smooth curve at an even level it was the portamento of a synthesizer. To another harmonic, the slide bends the end of the note before by up to a fifth of its way, and is not
  quite there when the new one starts. Played live, the slide leaves when the key goes down: it takes 35 ms to the middle, and another harmonic speaks 18 ms after the key.
  Leaps have their own settings (`SLIDE_LEAPS` in `performance/player.py`). The low register is the weak point: the level can stay 6 dB down for 0.08 s, and a few low notes
  swell by 4 to 6 dB when the slide shortens. When only a valve moves, the lips do not buzz and the lengths take 60 ms to
  fade: faster, one pulse stood out by up to 9 dB.
- **Pitch.** It wavers 2.2 times as much as with valves: 4 cents on a held note, against 4 to 6 on the real ones.
- **Noise.** The slide makes a soft breeze that follows its speed, 34 dB at 1 m; the valves knock.
- **Load.** About 4 % of a core for one player, without the room.

## Double horn

Three valves and a thumb valve between the F and B flat sides (`HornInstrument` in `model/instrument.py`), and a right hand in the bell.

- **Bore.** Both sides share the mouthpiece, leadpipe and bell; the F side has 1.07 m more tube. They were fitted together, with the hand in the bell: the resonances
  2 to 12 of both were then within 15 cents of their harmonic series. The dimensions are plausible ones, not measured.
- **Sides.** The usual fingerings: B flat side from C sharp 4 up (written A flat) and from F sharp 2 to B flat 2, F side elsewhere. The 5th and 10th harmonics of the B flat side are avoided.
- **Hand.** It narrows the bell 12 cm from its end, to a radius of 38 mm when open and 7 mm when stopped (`Hand` in `model/bore.py`). The series of the stopped bell then lies a
  semitone above that of the open one, within 50 cents from the 4th to the 10th harmonic: this was not imposed on the notes, only sought in the size of the leak. Stopped notes
  (`Note.stopped`) are therefore fingered a semitone lower, on the F side, as players do. They go from F3 to C5, 10 dB softer than the open ones, for more breath
  (up to 10 kPa), and their spectrum is centred twice as high, with a bump around 2 kHz. Others are refused.
- **Lips.** Heavier for the low notes and lighter for the high ones than on the other instruments (`mass_slope`), and with less loss. The high harmonics are a semitone
  apart or little more, and the lips must be set more precisely to find them.
- **Calibration.** B1 to F5 open and F3 to C5 stopped, pp to ff, within 2 cents and 0.5 dB. Pressures of the open notes from 0.6 to 7 kPa. It takes one minute. Some high notes do not
  come by themselves when the lips rise to them: a slur needs the buzz of the lips, as below.
- **Attacks.** Time to 70 % of the level: 40 ms in the middle case, 0.1 s at most.
- **Slurs.** All those tested reach the note. Lengths glide or fade according to the case (`HORN_LEAPS` in `performance/player.py`). In a slurred scale of two octaves, over 6
  performances, no pulse stands out by more than 3 dB and no hole lasts more than 60 ms. The weak point is between B2 and E flat 3, where the level can stay low for 0.09 s,
  and a few slurs, where a pulse can stand out by 5 dB.
- **Place.** The bell points away from the listener: `in_room(..., backward=True)` sends a duller sound to the direct path. How much duller is an assumption.

## Tuba

A contrabass in B flat with four valves (`TubaInstrument` in `model/instrument.py`), D1 to C4 as they sound.

- **Bore.** Fitted like the others, from the usual sizes of one with a bore of 19.2 mm and a bell of 41 cm: the resonances 2 to 10 are within 35 cents of a harmonic series.
  The dimensions are plausible ones, not measured. The bell is 3.1 m of the tube, so its response is long: 4096 taps for what comes back. With 2560, the resonance of
  B flat 1 was 4 dB too low and that note was slower to speak. What is heard takes 2048, without its steady part, which the cut would let through as a false very low sound.
- **Valves.** The fourth lowers by a fourth and replaces 1+3. Its combinations are too short; `slide_use` is the share of that error that the player corrects: 80 %, by assumption.
  The lowest note, 1+2+4, stays 15 cents sharp.
- **Lips.** Much heavier for the low notes than for the high ones (mass in 1/f^1.6), wide (25 mm), and with little loss (quality 16).
- **Calibration.** D1 to C4, pp to ff, within 1.2 cents and 0.3 dB. Each trial lasts 1.3 s: with 0.7 s the low notes had not reached their level and the search failed.
- **Attacks.** Below F sharp 2, 70 % of the level is reached after 0.08 to 0.2 s, for few periods fit in less; the slowest are B1 and C2, on the 3rd harmonic with many valves. High notes take 30 to 50 ms.
- **Slurs** (`TUBA_LEAPS` in `performance/player.py`). Clicks were avoided first, and small holes left, which the listener preferred. In slurred scales nothing stands out by more than 3.5 dB.
- **Load.** About 17 % of a core for one player, without the room: four times a trombone. The long response of the bell is the reason, and could be computed in blocks.

## Mutes

`model/mutes.py` computes a mute from its dimensions, as the bore is: transfer matrices from the room to the place in the bell where the mute starts. The
result is one more bell, with its two filters. The trumpet and the trombones have the four mutes, the horn and the tuba the straight one. The dimensions are
plausible ones, not measured.

| Mute | Model | Let through, trumpet |
|---|---|---|
| `straight` | A shut cone beside the way of the sound, which leaves by the ring around it | Above 1.2 kHz or so. A real one: above 1.8 kHz |
| `cup` | The same, then the air of the cup and the slit around it | Around 1 kHz. A real one: 0.8 to 1.2 kHz |
| `harmon` | A chamber sealed in the bell, and a small hole, without the stem | Very soft; a bump from 1.5 to 3 kHz. A real one: 1.5 to 2 kHz |
| `plunger` | A cup in front of the bell, at 5 distances from closed to open | Closed, little above 1 kHz; open, everything |

- **Resonance of the cavity.** A straight mute or a cup adds a resonance below the notes, as measured by Sluchin and Caussé on a trombone (77 Hz). A note near it does not
  speak. The gaps left by the corks were made small enough to put it out of the way: every note of the five instruments speaks with every mute.
- **Calibration.** Every note is calibrated again with each mute, from the setting of the open one. The mutes raise the resonances by 20 to 60 cents, and `trim` makes up for
  it, as a player does with the tuning slide. The level against the open instrument is in the preset, close to what the same breath gives. On the trumpet: -9 dB straight,
  -7 dB cup, -19 dB harmon, the harmon being louder in the low notes. The notes without a mute are unchanged.
- **Plunger.** Each of the 5 places is calibrated for the pitch only, with the breath of the open note: closing it makes the sound softer and duller. The hand goes from one
  place to the next: both filters are heard, in proportion. `Note.opening` is 0 (closed, +), 1 (open, o), or several values spread over the note: (0, 1) is a "wah". A controller
  can give the hand instead (`render(hand=...)`). The rubber and the hand absorb a part of the sound, by assumption: without that, the bell closed by a hard
  cup would have two resonances for one note.
- **Playing.** `Note.mute` names it. Notes with another mute are never slurred. The time to put a mute in is up to the caller. Glissandos of the trombones work with every mute.
- **Harmon in the low notes.** Below F sharp 4 on the trumpet, mostly the fundamental goes through: the sound is dull rather than buzzing. The metal does not vibrate in this model.
- **Slurs of the horn.** The pulses of a tube that changes stand out more with the mute. The slurs are slower there (`MUTED_HORN_LEAPS`): of 230 tried at mf, all reach the note, nine in ten
  have no pulse of more than 1.5 dB, and the worst has one of 5 dB.
- **Load.** The cavity rings, so its responses are longer: a muted trumpet takes about 7 % of a core instead of 3 %, a trombone or a horn 8 to 9 % instead of 4 %, and the tuba the same as before.

## Playing effects

Nobody had listened to them when this was written. Everything is in `performance/player.py`; the audio loop and the instrument files are the same as before, and so is
every note without an effect.

| `Note` | Effect |
|---|---|
| `approach=-2` | Scoop: the note starts so many semitones away and slides to its pitch. -12 is a rip, 5 a plop, from above |
| `leave=-5` | Fall: the note ends so many semitones away, softer and softer. 5 is a doit, upwards |
| `flutter=1` | Flutter tonguing. A lower value is a lighter one |

- **Time.** The effects are inside the note. A scoop or a rip takes 0.07 s and 0.015 s more per semitone, half of the note at most; a fall or a doit 0.16 s and 0.03 s more
  per semitone, 70 % of the note at most (`Style`). The note after a fall or a doit is tongued, even when marked legato. A note that another one cuts does not fall.
- **Pitch.** The lips follow the curve and the tube goes with them, between the open tube and all the valves, or over the slide. At the end of what there is, the player goes to
  the next harmonic with the tube that gives the same pitch. The two lengths differ by one period, so fading from one to the other in 12 ms is hardly heard; gliding between them
  made pulses of up to 10 dB. Up to 5 semitones the tube glides without changing harmonic, even where a real slide would be too short.
- **Valves.** A valve pressed halfway leaves the pitch to the lips. This is not computed: the tube glides instead, which gives the pitch but not the veiled sound.
- **Horn.** Beyond 3 semitones it goes over the harmonics with one fingering, as players rip. The end of a fall is then the nearest harmonic.
- **Range.** The effects stop at the lowest and at the highest note of the instrument.
- **Clicks.** Falls of 5 and 12 semitones and doits of 5, on every second note of the five instruments: no pulse stands out by more than 4 dB from those around it, less than 1 dB
  in the middle case. Rips are rougher: about 4 dB in the worst, and on the low instruments the first tenth of a second is weak, since low notes are slow to speak.
- **Flutter.** The tongue stops up to 85 % of the breath, 25 times per second, never quite evenly; there is 35 % more breath in between. The level stays within 5 dB of that of
  the plain note. It is strong in the high notes, and lighter in the middle of the horn and of the trombones, where the tube holds the note between two beats.

## Ensembles

Any number of musicians, of any instruments (`performance/ensemble.py`), in a room (`on_stage` in `performance/stage.py`). The listener accepted the first seven samples; the unison of the whole ensemble came after.
The single players and their samples are the same as before.

- **Channels.** A musician plays what comes on one channel, numbered from 1 and not limited to the 16 of MIDI, with its breath, wheel and hand. Those who share a channel play in unison. Notes that an instrument does not have
  are reported per musician, as well as the channels that nobody listens to.
- **All in unison.** `Ensemble(unison=True)` makes everyone play the first channel that has notes, whatever their own; other channels with notes are reported as unheard. An instrument that
  does not reach the part plays it octaves away: those that leave the fewest notes out, then the nearest. Without this option nothing is transposed.
- **Differences.** Every musician has its own small ones, always the same for the same `seed`: habits of tuning (1.5 cents), loudness, brightness and vibrato, whose phase is free, and notes that
  start up to 40 ms early or late, 16 ms being usual. Notes before a silence also end on their own, 20 ms being usual. Four trumpets in unison so begin a note within 28 ms of each other in the
  middle case (13 ms in the first version). A unison is also spread over 8 cents, evenly, so that two players are heard as two. Time is bent as a whole: slurs stay slurs.
- **Different instruments.** With the same horn four times, the timbres add up as those of one. There are four horns, three trumpets and two tenor trombones (`another` in `tools/build_presets.py`):
  cup, throat, bell, hand, mass, width and roundness of the lips differ by 2 to 55 %. The high notes set the limits: with larger changes some of them no longer speak with a plunger, or stopped. With changes of about 5 % the timbre only moved by 1 dB, as the calibration brings each note back to the same level; with these,
  the levels from 1.5 to 5 kHz differ from those of the first instrument by 3.5 to 7 dB in the mean for the horns, 1.3 and 2.5 dB for the trumpets and 2.7 dB for the trombone. Each also has harmonics out of tune in its own way, by up to 12 cents (`harmonic_cents`), which `equal` corrects like the rest. The listener accepted four such horns. All these values are assumptions, not measures of real instruments.
- **Humanisation.** One number, `Ensemble(human=...)`, scales all these differences, in unison or not: 0 is exact, 1 as above, 3 the most. Each musician departs on its own, by chance.
  Notes then start up to 120 ms early or late at 3, but never by more than a fifth of the time to the next note. Even at 0, the breath and the lips of each player still waver (`Style.life`). These values are assumptions.
- **Balance.** At the same dynamics the instruments are equally loud, within 1 to 2 dB, by the loudness of ITU-R BS.1770 at mf over their whole range. Their sounds at 1 m were within 3 dB, but in a room they were
  5 to 6 dB apart: most of a horn goes backwards, and trombones point at the hall. `BELLS` in `performance/stage.py` has a gain for each, in a room (trombones -1.8 dB, horn +3, tuba +0.7, trumpet 0) and without one
  (-1.6, +1, -0.8, 0); the plug-in has the same. The timbre is unchanged, since only the mix is, and the level of each musician adds to it.
- **Small changes of loudness** were halved on 2027-01-01, as the listener found them too large: on a held note (`GUSTS`, 0.1 to 0.2 dB, up to 0.5 in the lowest notes), from one musician to another (0.06 dynamics, a third of a
  dB) and, in the plug-in, from one attack to the next (0.3 dB with the usual round robin, 1 dB between the softest and the loudest of 30). What the room does is left alone: its resonances still set two notes apart by 1 to 2 dB in the usual case.
- **Intonation.** `Musician.style` has `equal` at 0.5: players who listen to each other correct half of what their instruments do, by assumption. A chord of natural harmonics would
  otherwise have notes 14 cents flat beside others 20 cents sharp. 0 gives them back.
- **Places.** `line`, `square` (its corners for four players, filled from the front otherwise), `arc` (all facing the conductor, in arcs of 8 at most, one behind the other) and `two_rows` (those behind between those in front), 1.3 m apart,
  the first row 1.5 m from the conductor. Musicians are numbered from the left of the front row, as the hall sees them.
- **Bells.** Trumpets and trombones point ahead, horns behind and to the right of the player, tubas up. Each player is two sources of the room, the sound on the axis and the duller one from behind. The
  direct sound and each of the 24 reflections take a share of both, after the angle at which they leave the bell; the diffuse field gets their mean. So a horn is brilliant in the wall
  behind it. Against `in_room`, which the samples of single players use, a player alone is within 1.7 dB in every octave from 125 Hz to 8 kHz, except the tuba: up to 6 dB
  duller, since its bell is no longer taken as pointing at the microphones.
- **Load.** Eight horns take 50 % of a core, and the room 6 %.
- **Not computed.** Players do not hide each other, nor hear each other: nobody follows a leader.

## Scores

`tools/play_musicxml.py` and the "Score" tab play a MusicXML score. `notation/musicxml.py` reads the file, `notation/interpret.py` decides what each player does, `notation/render.py` plays it with an ensemble.
The reading and the tempo come from VibeStrings. These are plain rules, not a model of a musician, and their values were set by judgement: nobody had listened to them when this was written.

- **Read:** `.musicxml`, `.xml`, `.mxl`, by parts or by measures; notes, ties, voices, chords, grace notes, transposing parts, repeats, endings, D.C., D.S., Fine and Coda.
- **One player, one line.** A staff takes as many players as the most notes it has at once, 4 at most. Chords go from the first player down. When a staff of its own has a lone note, all its players
  join, unless another voice has a rest there, or "1.", "2." or "solo" is written; "a 2" or "tutti" ends that. The brass parts play, or every part if there is none, without a limit. In a room that is too
  small for so many, the musicians stand closer, 0.8 m apart at least, then the conductor moves towards the middle of the hall (`fitted` in `presets/ensembles.py`).
- **Instruments** come from the names of the parts, in English, French, German, Italian and Spanish, else from their sound or their range. A trombone part that goes under E2 gets the bass trombone; a cornet or a
  flugelhorn gets the trumpet, a euphonium the tenor trombone. Notes out of reach are left out and named. A line moves by octaves only when more than half of it is out of reach.
- **Time** comes from the whole score, so that players stay together: the playback tempo of the file, else the metronome mark, else tempo words, else 100 quarter notes a minute; rit., accel., a tempo, fermatas (1.8 times longer).
  With "swing" or the playback sign for it, the second of two eighths comes at 2/3 of the beat, or where the sign says; triplets and sixteenths stay where they are.
- **Loudness:** pp to ff are the dynamics 0 to 3.7 of the engine, fff is 4. A hairpin, cresc. or dim. goes to the next dynamic, or changes by one without one. It is given to the breath, so that a long note swells. fp and sfz fall inside the note.
- **Expression**, 0 to 200 %: the first beat a little louder, slurs that grow and fade, high notes slightly louder, a last bar that slows down.
- **Tongue.** Notes under a slur are slurred, and the same note again is tongued softly. Staccato, staccatissimo, tenuto, accent, marcato and portato have their articulation; breath marks shorten the note before.
- **Bell.** Straight, cup, harmon and plunger follow the words ("con sord.", "sourdine sèche", "mit Dämpfer", "senza sord.", "open"...) or the playback signs. "con sord." alone is the straight mute. + and o close and open the
  plunger, or the hand of a horn. A bucket, a hat or a practice mute is replaced by the cup, and a mute that the instrument does not have by another one; the report says so.
- **Effects.** Scoop, plop, doit, fall and rip, as signs or as words; "flz." and strokes across the stem that are too fast to be tongued flutter; slower ones are repeated notes. A glissando slides on a trombone where one harmonic
  allows it, and is slurred elsewhere, which is reported. Trills (10 notes a second), mordents and turns are slurred notes.
- **Files.** The mix peaks at -1 dB. The tracks of the musicians have the same length and the same gain, and add up to the mix to the last bits. Without the room, each is the sound at 1 m on the axis of the bell.
- **Long pieces.** A part is computed in passages of 20 s or more, cut where the player rests, and the room goes block by block. Five players and their tracks, 33 s: 16 s on the 4 cores, with another score computed at the same time.
  Eight players and their tracks, 2 min 56 s: 51 s and 2.5 GB of memory.
- **Not played:** bends, flips, harmonics, arpeggios, percussion, and the time that it takes to put a mute in.

Checked on this code: 304 scores of the music21 corpus are read and interpreted without a failure, but for one that has no note. In the two scores of `scores/`, played without humanisation, the 295 notes that could be measured are within 40 cents of the pitch written.

## Calibration on demand

`calibration/bank.py` calibrates only the notes that are asked for, with the mutes that are asked for, and keeps what it finds under a digest of the engine and of the values that a calibration depends on.
A change of one mute leaves the open notes and the other mutes as they are. The instruments of `instruments/*.vbinst` are read, not computed.

## Playing live

`live/player.py` uses the rules and the numbers of `performance/player.py`, 5 ms at a time at most, without knowing what comes next. Against it, over the range of the trumpet, the tenor trombone, the horn and the tuba:

- held notes are within 35 cents, and the slurs of 1 to 12 semitones all arrive on their note;
- the dip of a slur at mf is that of the reference: in the middle case 4.4 dB (4.4 in the reference) for the trumpet, 6.7 (6.6) for the tenor trombone and 7.1 (7.7) for the tuba.
  The deepest are 13 to 22 dB, in both.

It departs from it where the future is missing: the tongue stops a note for 15 ms before the next one, a staccato lasts 0.13 s and a staccatissimo 0.07 s or the time to speak, and a release begins with the key.
**Pitch wheel** (`LivePlayer._wheel`). A trombone moves its slide, at one level, with its breeze, and stops where the slide does: nothing above the first position, nothing below the seventh. What is
left, and all of it on the other instruments, is done by the lips. It follows about 65 downward bends of two trumpeters (T-IPT dataset, Zenodo 23370722), whose
notes lose 3 to 5 dB at 100 cents and 6 to 8 dB at 200, all harmonics by about as much; the model loses 3 and 5 to 7 dB, but 1 to 3 dB on the two lowest notes of the trombones. Real lips bend a trombone by about a tone down and half a semitone up (Boutin, Smith and Wolfe, on one B flat);
here they also reach two semitones up, so that the wheel stays right, within 15 cents. In the model, lips that leave the resonance pull the note by a quarter of their way only and make it brighter: the tube gives the rest, and the
dynamics go down. The upward side, and the horn and the tuba, follow the trumpet by assumption.

Two lengths of tube that fade into each other cannot be joined by a third: a faster note waits for the end of the fade, 60 ms at most. With blocks of 256 samples at 48 kHz, the load is 10 to 20 % of a core, and 25 to 38 % for the tuba.

## Missing

- Pedal notes of the trombones.

- The harmon with its stem, growl. An ensemble played live in the editor: [the plug-in](PLUGIN.md) does it.
- The noise of the breath taken between phrases.
- An ear: brightness, attacks, noises and levels have to be judged by listening.
