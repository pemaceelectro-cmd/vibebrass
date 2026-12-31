// The files as the plug-in finds them, for tests/test_cpp.py.
//
//     library folder      the ensembles offered, the instruments of the folder, then what must hold of them

#include <cstdio>
#include <filesystem>

#include "Library.h"

namespace vb = vibebrass;
namespace fs = std::filesystem;

#define CHECK(x) \
  if (!(x)) return std::printf("wrong: %s\n", #x), 1

int main(int count, char** a) {
  if (count != 2) return 2;
  const fs::path folder = fs::u8path(a[1]);
  for (const auto& e : vb::offered()) {
    std::printf("ensemble|%s|%d|%g|%d|%g|%g|", e.name, static_cast<int>(e.layout), e.spacing, static_cast<int>(e.hall), e.back, e.height);
    for (const auto& s : e.seats) std::printf("%s:%d ", s.file, s.channel);
    std::printf("\n");
  }
  const auto all = vb::listed(folder);
  for (const auto& f : all) std::printf("file|%s|%s\n", f.file.filename().u8string().c_str(), f.name.c_str());
  CHECK(vb::listed(folder / "none").empty());
  CHECK(!all.empty());
  const fs::path one = all.front().file;
  {
    const auto first = vb::open(one), second = vb::open(one);
    CHECK(first.instrument && first.instrument == second.instrument);
  }
  CHECK(vb::whereabouts(one, {}) == one);
  CHECK(vb::whereabouts(fs::path("gone") / one.filename(), folder) == one);
  CHECK(vb::whereabouts("gone.vbinst", folder).empty() && vb::whereabouts({}, folder).empty());
  CHECK(!vb::open(folder / "gone.vbinst").instrument && !vb::open(folder / "gone.vbinst").error.empty());
  CHECK(vb::noteName(60) == "C4" && vb::noteName(34) == "A#1");
}
