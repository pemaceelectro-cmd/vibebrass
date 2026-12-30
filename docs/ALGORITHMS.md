# How the trumpet works

All figures were measured on this code on 2026-12-30, on a cloud machine with 4 cores. Nobody had listened to the sound when this was written:
the lips and the levels were set by measurement, not by ear.

## Model

One player is one loop at 96 kHz (`python/vibebrass/dsp/brass_kernel.py`).

| Part | Model |
|---|---|
| Lips | One mass on a spring, opened by the pressure of the mouth. Flow after Bernoulli |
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

## Calibration

The lips follow one rule for every note (`Lips` in `model/instrument.py`): a mass that falls with the pitch, and a frequency that is 79 % of that
of the note at pp and 72.5 % at ff. For each of the 33 notes and 5 dynamics, `calibration/notes.py` then finds two numbers: the pressure of
the mouth that gives the wanted level, and `trim`, the small change of length that gives the wanted pitch.

- Every trial starts from silence, and the note must also come when the lips rise to it from below. Four high notes (81 to 84) needed lips set 2 to 4 % higher for that.
- Result, E3 to C6, pp to ff: pitch within 1 cent, level within 0.3 dB. Pressures from 0.9 to 6.7 kPa, trims from -75 to +16 cents.
- Median centre of the spectrum: 750 Hz at pp, 1000 Hz at mf, 2350 Hz at ff.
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
  as a player does without the instrument: their opening at rest swings for a few periods, until the tube answers. They also part from closed, lose less energy at first,
  and get a push of breath. Time to 80 % of the level, mf: 60 ms at most (E3), 52 ms on C4, 25 ms on B flat 4, 12 ms on C6. The start is up to 5 dB louder than the held note.
  A legato phrase starts without the push and the firmer lips, so more softly and a little later.
- **Short notes** last at least the time that they need to speak, or their written length.
- **Slurs.** When the harmonic changes, the lips buzz on the new note and the valves fade from one length to the other. When it does not, the length glides instead: two lengths
  heard at once can cancel the harmonic that the lips hold. All 1272 slurs of up to an octave, at p and f, reach the right note. The breath eases at the change, by a
  fifth or, when the harmonic changes, by 30 %, and comes back over 40 ms; the buzz grows over 5 ms, and is weaker when soft. A stronger or sudden buzz fills the gap better but its
  first pulses stand out of the wave, which is heard as a click. The level dips by 5 dB in the middle slur, and stays more than 6 dB down for 29 ms in the worst. One new
  note in ten starts more than 1 dB louder than it goes on, 4 dB in the worst. Wide slurs down at a soft level keep the largest pulses. Notes less than 1 ms apart touch.
- **Vibrato.** On the wheel, zero by default, or automatic on notes longer than half a second.
- **Noises.** Breath (turbulence that follows the flow) and valves (a small synthetic knock, 48 dB at 1 m), both adjustable.
- **Brightness.** A shelf of ±7 dB above 2 kHz on what is heard. The deeper settings, lip frequency and brassiness, are in the preset and ask for a new calibration.

## Room

`acoustics/` is the room of VibeStrings, itself a simplified VibeReverb. `performance/stage.py` sends the sound of the axis to the direct path, and a duller one to
the reflections, since a bell sends its high notes forward. Bells are taken as pointing at the microphones.

## Load

About 4 % of a core for one player, without the room.

## Missing

- The other instruments, the mutes, flutter tonguing, falls and doits, ensembles, scores, the editor, the plug-in.
- The noise of the breath taken between phrases.
- An ear: brightness, attacks, noises and levels have to be judged by listening.
