#include "Library.h"

#include <algorithm>
#include <map>
#include <mutex>

namespace vibebrass {

namespace fs = std::filesystem;

namespace {

/// What was known of a file, as long as it is the same.
struct Known {
  std::uintmax_t size = 0;
  fs::file_time_type time{};
  std::string name;
  std::weak_ptr<const Instrument> instrument;
};
struct Shelf {
  std::mutex turn;
  std::map<fs::path, Known> all;
};
Shelf& shelf() {
  static Shelf one;
  return one;
}

/// The entry of a file, empty if the file changed. The caller has the turn.
Known& known(Shelf& s, const fs::path& file) {
  std::error_code problem;
  const auto size = fs::file_size(file, problem);
  const auto time = fs::last_write_time(file, problem);
  Known& k = s.all[file];
  if (problem || k.size != size || k.time != time) k = Known{problem ? 0 : size, problem ? fs::file_time_type{} : time, {}, {}};
  return k;
}

}  // namespace

Opened open(const fs::path& file) {
  Shelf& s = shelf();
  const std::lock_guard<std::mutex> turn(s.turn);
  Known& k = known(s, file);
  if (auto held = k.instrument.lock()) return {std::move(held), {}};
  auto read = std::make_shared<InstrumentFile>();
  if (!read->load(file)) return {nullptr, read->error()};
  try {
    auto made = std::make_shared<const Instrument>(std::move(read));
    k.instrument = made;
    k.name = made->name;
    return {std::move(made), {}};
  } catch (const std::exception& error) {
    return {nullptr, error.what()};
  }
}

std::vector<Listed> listed(const fs::path& folder) {
  std::vector<Listed> out;
  std::error_code problem;
  if (folder.empty()) return out;
  Shelf& s = shelf();
  const std::lock_guard<std::mutex> turn(s.turn);
  for (fs::directory_iterator it(folder, problem), end; !problem && it != end; it.increment(problem)) {
    if (it->path().extension() != kSuffix) continue;
    Known& k = known(s, it->path());
    if (k.name.empty()) {
      InstrumentFile read;
      if (read.load(it->path())) k.name = std::string(read.text("name"));
      if (k.name.empty()) k.name = it->path().stem().u8string();
    }
    out.push_back({it->path(), k.name});
  }
  std::sort(out.begin(), out.end(), [](const Listed& a, const Listed& b) { return a.name != b.name ? a.name < b.name : a.file < b.file; });
  return out;
}

fs::path whereabouts(const fs::path& file, const fs::path& folder) {
  std::error_code problem;
  if (file.empty() || fs::is_regular_file(file, problem)) return file;
  if (folder.empty()) return {};
  const fs::path other = folder / file.filename();
  return fs::is_regular_file(other, problem) ? other : fs::path();
}

const std::vector<Offered>& offered() {
  const auto alone = [](const char* name, const char* file) { return Offered{name, {{file, 1}}, Layout::Line, 1.3, Hall::ChamberHall, 2.8, 1.8}; };
  static const std::vector<Offered> all = {
      alone("One trumpet", "trumpet_bb"),
      alone("One horn", "horn_double"),
      alone("One tenor trombone", "trombone_tenor"),
      alone("One bass trombone", "trombone_bass"),
      alone("One tuba", "tuba_bb"),
      {"Three trumpets", {{"trumpet_bb", 1}, {"trumpet_bb", 2}, {"trumpet_bb", 3}}, Layout::Line, 1.2, Hall::ChamberHall, 2.8, 1.8},
      {"Four horns", {{"horn_double", 1}, {"horn_double", 2}, {"horn_double", 3}, {"horn_double", 4}}, Layout::Square, 1.3, Hall::ChamberHall, 2.8, 1.8},
      {"Two trombones", {{"trombone_tenor", 1}, {"trombone_bass", 2}}, Layout::Line, 1.6, Hall::ChamberHall, 2.8, 1.8},
      {"Brass quintet",
       {{"trumpet_bb", 1}, {"trumpet_bb", 2}, {"tuba_bb", 5}, {"trombone_tenor", 4}, {"horn_double", 3}},
       Layout::Arc, 1.3, Hall::ChamberHall, 2.8, 1.8},
      {"Eight brass players",
       {{"trumpet_bb", 1}, {"trumpet_bb", 2}, {"trumpet_bb", 3}, {"horn_double", 4}, {"trombone_tenor", 6}, {"trombone_bass", 7}, {"tuba_bb", 8}, {"horn_double", 5}},
       Layout::TwoRows, 1.4, Hall::ConcertHall, 3.0, 3.0}};
  return all;
}

std::string noteName(int note) {
  static const char* const names[] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
  return names[note % 12] + std::to_string(note / 12 - 1);
}

}  // namespace vibebrass
