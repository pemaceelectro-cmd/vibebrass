// What the tools share.

#pragma once

#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "Instrument.h"

/// The same file again gives the same instrument.
inline std::shared_ptr<const vibebrass::Instrument> load(const std::string& path) {
  static std::map<std::string, std::shared_ptr<const vibebrass::Instrument>> known;
  auto& x = known[path];
  if (!x) {
    const auto file = std::make_shared<vibebrass::InstrumentFile>();
    file->load(path);
    x = std::make_shared<const vibebrass::Instrument>(file);
  }
  return x;
}
