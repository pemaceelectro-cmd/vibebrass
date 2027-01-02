# The plug-in

VibeBrass in a host: VST3, CLAP, and a standalone application, for Windows. Up to eight musicians, each with an instrument exported from the Play tab ([instrument file](INSTRUMENT_FILE.md)), in a room.
It needs neither Python nor the presets, and the Python program never uses its engine.

![The window, with eight brass players](images/plugin.png)

## Use

1. Run the installer. It brings the plug-ins, the application and the eleven instruments of VibeBrass.
2. Put the plug-in on an instrument track. A trumpet is there. Choose an ensemble in the list at the top, or the instrument of each musician in the row below: "Open a file…" or a file dropped on a musician takes one of your own.
   No two players have the same horn: the list has Horn 1 to 4, Trumpet 1 to 3, Tenor trombone 1 and 2, which differ in timbre and a little in pitch. The ensembles use them; a session made before keeps its instruments.
3. Send each musician its MIDI channel. Those who share a channel play in unison, and *Unison* makes everyone play what the first musician is given, each in the octave that suits the instrument.

"Export to plug-in…" in the Play tab of the editor writes your own instrument, calibrated and ready to play. **Files that were exported before the plug-in existed must be exported again**: it refuses them, because they lack what it cannot read in a preset. Files of before fff play, but the end of the breath is then ff: export them again to play louder.

A musician plays one note at a time: the last key wins. A key pressed while another is held slurs.

| Of each musician | MIDI | Meaning |
|---|---|---|
| Channel | | 1 to 16, or all |
| Articulation, mute | Silent keys, green on the keyboard of the window | For the trumpet from C2, below its notes; for the others from a C above them: normal, tenuto, accent, staccato, staccatissimo, flutter, scoop, rip, fall, doit, then the mutes of the instrument, and the stopped notes of the horn |
| Breath | 2 | From pp to fff; mf is at 60 %, ff at 87 %. It does not start the notes. Without a controller it stays where the knob is, in the middle at first |
| Vibrato, its rate | 1 and 76 | None at first |
| Auto vib. | | A vibrato that comes by itself on the long notes |
| Brightness | 74 | Dark to bright at the same loudness |
| Plunger | 4 | From closed to open, with that mute |
| Level | 7 | In the ensemble. 0 dB: the balance of the real instruments |

"All alike" gives the articulation, the mute and the knobs of the musician who is chosen, but not the level, to the others.

| Of all of them | Meaning |
|---|---|
| Humanise | How freely they play, in unison or not. At 0 they are exactly together |
| R. robin | Round robin, see below |
| In tune | From the natural harmonics of the instruments, a little out of tune, to equal temperament |
| Noises | Breath, valves, slides |
| Layout, spacing | Line, square, arc or two rows |
| Room, microphones, their distance and height, room level | Four rooms, or none. The microphones are also dragged on the plan. At 0 dB the room has its real balance |
| Bend | Semitones at the end of the pitch wheel, two at most. On a trombone it moves the slide, as far as it goes; elsewhere the lips bend the note, which is softer |
| Volume | Of the output. At 0 dB one musician stays under full scale up to ff, without a room too. Above, with the levels up, or for the peaks of fff and of several musicians, a limiter makes the peaks softer, 1.5 ms ahead, instead of distorting them |

A click on the value of a knob types it; a double click gives back the default. All of it can be automated. Controllers 120 and 123 to 127 stop every note of a channel, 121 puts the breath back in the middle.
The line at the bottom shows the load and the notes that an instrument does not have, which are refused.

**Another MIDI controller.** A right click on a control opens its MIDI menu: "MIDI learn" takes the next controller that moves, "Assign CC…" asks for its number. The choice is saved in the session. It holds for all the musicians, and each controller moves those who listen to its channel.

**Sessions** hold the settings and the names of the instrument files, not the files, which take up to 5 MB each. A file that has moved is looked for among the installed instruments, then beside the others of the session. If it is nowhere, the musician is silent and the bottom line says so.

### Round robin

There are no recordings to alternate: each note is made again, a little differently. At 100 %: about 2.5 cents of tuning, a seventh of a dynamic (from mf to f being one), and some 15 to 25 % of the tongue and of the breath at the start; staccatos vary by 8 % in length.
At 50 %, the default, half of it. At 0 the same key always makes the same gesture. It adds to *Humanise*, which moves the musicians against each other.

Not in the plug-in: scores, several outputs, MPE, aftertouch, spot microphones.

## Build

GitHub builds the plug-in and the installer at each change of the C++ side (`.github/workflows/plugin.yml`): the installer is the artifact `VibeBrass-installer` of the run, and the installer is also kept in the draft release `plugin-build`. That machine has no sound card, so the application is only started there. The window was looked at on Linux, where iPlug2 also draws it.

By hand, with Visual Studio 2026, CMake 4.2 or newer and Inno Setup 6, from the root of the repository.

**First put iPlug2, with its SDKs, and the ASIO SDK of Steinberg in the folder `dependencies`**: they are not in the repository. [What to put there, and how](../dependencies/README.md). Then:

```powershell
cd cpp\iplug2
cmake --preset vs2026
cmake --build --preset release                                          # result in build\plugin\out
cd ..\..
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" installer\VibeBrass.iss      # result in build\installer
```

The engine is built for AVX2, which processors have had since about 2013; `-DVIBEBRASS_AVX2=OFF` makes a slower one for the others.

| | For everyone (administrator) | For the current user |
|---|---|---|
| Plug-ins | `C:\Program Files\Common Files\VST3` and `CLAP` | `%LOCALAPPDATA%\Programs\Common\VST3` and `CLAP` |
| Application | `C:\Program Files\VibeBrass` | `%LOCALAPPDATA%\Programs\VibeBrass` |
| Instruments | Public documents, `VibeBrass\Instruments` | Documents, `VibeBrass\Instruments` |

Your own exports can go to the folder of the instruments: removing VibeBrass leaves them, but a new version replaces the files that have the same names as its own. The installer is not signed: Windows warns before it runs.

## How it is made

| Folder | Content |
|---|---|
| `cpp/engine` | The musicians, the ensemble, the room. Standard C++17, no library |
| `cpp/adapters` | `InstrumentFile.h` reads the file, `Library` finds and shares the instruments, `Settings.h` lists what can be set and its controllers, `Limiter.h` keeps the output under full scale, `Band` holds the threads apart |
| `cpp/iplug2` | Parameters, sessions, window |
| `cpp/tests`, `cpp/tools` | Programs that `tests/test_cpp.py` compiles and runs |

- **The same sound as Python.** `tests/test_cpp.py` plays every articulation, mute and control in both engines from the same file, without chance: the difference is 95 dB under the notes or less, because the bells are in single precision here. The room agrees to 1e-6. The noises, the round robin and the humanisation draw other numbers than Python.
- **Threads.** Files are read and musicians prepared on the thread that asks. The new ones are handed over at the start of a block while the old ones fade out. The thread of the sound takes no memory and no lock: a test counts it. Helpers share the musicians, up to half of the cores.
- **Rate.** The musicians play at 96 kHz whatever the host has; the latency told to the host is that of the conversion.
- **Load.** Share of the real time, blocks of 256 at 48 kHz, on a cloud machine of four cores: a trumpet 0.05, the eight brass players in the concert hall 0.16 (99 % of the blocks below 0.22), eight tubas 0.19. On a laptop with an i7-7700HQ of 2017 (Windows, Visual Studio 2026, other programs open, `measure_load --players 8 --paced`, 20 s, concert hall, the worse of two runs, 2026-12-31):

| Eight musicians | Block | Mean | 99 % of the blocks below | Late |
|---|---|---|---|---|
| The five instruments | 128 | 0.20 | 0.40 | 8 of 7500 (1 in the other run) |
| | 256 | 0.19 | 0.34 | 8 of 3750 (0) |
| | 512 | 0.16 | 0.25 | 1 of 1875 (0) |
| Tubas only | 256 | 0.23 | 0.43 | 0 |

The cause of the few late blocks was not looked for.

## Licenses

VibeBrass is under the GPL, version 3 only. What the binaries contain besides is compatible with it, as in VibeStrings, from which the window, the installer and the readers come: iPlug2, WDL, NanoVG and NanoSVG (zlib, or alike), the VST3 and CLAP SDKs, RtAudio, RtMidi and Yoga (MIT),
the ASIO SDK (GPL v3 for the interface, BSD for the list of drivers), Roboto (Apache 2.0). `installer/licenses` holds the notices. `cpp/iplug2/CMakeLists.txt` puts the ASIO files of 2025 in the place of the older ones that come with iPlug2.
