# Put iPlug2 here

**To compile the plug-in, iPlug2 must be in this folder.** It is not in the repository, and neither is the ASIO SDK of Steinberg, which goes beside it.
The Python editor needs neither of them, and nor does the plug-in from the [releases](https://github.com/pemaceelectro-cmd/vibebrass/releases), which is already compiled.

In Git Bash (it comes with [Git for Windows](https://git-scm.com/download/win)), from the root of the repository:

```bash
git clone https://github.com/iPlug2/iPlug2 dependencies/iPlug2
git -C dependencies/iPlug2 checkout 04619fa
(cd dependencies/iPlug2/Dependencies/IPlug && ./download-vst3-sdk.sh && ./download-clap-sdks.sh)

git clone https://github.com/audiosdk/asio dependencies/asio
git -C dependencies/asio checkout 496a076
```

These are the versions that GitHub compiles VibeBrass with. If you already have a copy of iPlug2 with its SDKs, copy its folder here instead. The result:

```
dependencies/
  iPlug2/
    iPlug2.cmake
    Dependencies/IPlug/VST3_SDK, CLAP_SDK, CLAP_HELPERS
  asio/
    common/asio.h
```

Then [compile the plug-in](../docs/PLUGIN.md#build). Git ignores everything in this folder except this page.
