// The exported instruments (.vbinst) of the computer, and the ensembles that the plug-in offers ready made.
// Main threads only. Knows nothing of iPlug2, so that it is tested without it.

#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "Settings.h"

namespace vibebrass {

constexpr const char* kSuffix = ".vbinst";

/// An instrument, or why there is none.
struct Opened {
  std::shared_ptr<const Instrument> instrument;
  std::string error;
};
/// Players of the same file share one instrument, in all the plug-ins of the process. It leaves the memory with the last of them.
Opened open(const std::filesystem::path& file);

struct Listed {
  std::filesystem::path file;
  std::string name;                                    // that of the instrument, or of the file if it cannot be read
};
/// The instruments of a folder, by name.
std::vector<Listed> listed(const std::filesystem::path& folder);

/// Where a file that a session names is now: at its place, else in `folder` under the same name. Empty: nowhere.
std::filesystem::path whereabouts(const std::filesystem::path& file, const std::filesystem::path& folder);

/// Those of presets/ensembles, and each instrument alone.
struct Offered {
  struct Seat {
    const char* file;                                  // without its suffix
    int channel;
  };
  const char* name;
  std::vector<Seat> seats;
  Layout layout;
  double spacing;                                      // m
  Hall hall;
  double back, height;                                 // microphones, m
};
const std::vector<Offered>& offered();

/// "A#3", as in the editor: middle C is C4.
std::string noteName(int note);

}  // namespace vibebrass
