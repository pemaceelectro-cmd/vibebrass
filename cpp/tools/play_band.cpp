// The whole of what the plug-in plays, from a list of messages, without the plug-in.
//
//     play_band messages.txt sound.f64 rate block trumpet.vbinst horn.vbinst ...
//
// One message per line. The output is raw doubles, left then right for each sample.
//     0 set 89 2            number of a setting (adapters/Settings.h) and its value
//     4800 midi 144 60 100  the three bytes
//     96000 end

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

#include "Band.h"
#include "Common.h"

namespace vb = vibebrass;

int main(int argc, char** argv) {
  if (argc < 6) return std::fprintf(stderr, "play_band messages sound rate block instruments...\n"), 2;
  try {
    const double rate = std::atof(argv[3]);
    const int block = std::atoi(argv[4]);
    vb::Band band;
    band.setOffline(true);
    band.prepare(rate, block);
    vb::Cast cast;
    for (int k = 5; k < argc && k - 5 < vb::kChairs; ++k) cast[static_cast<std::size_t>(k - 5)] = load(argv[k]);
    struct Line {
      long long time;
      std::string what;
      double x[3];
    };
    std::vector<Line> lines;
    std::ifstream in(argv[1]);
    for (std::string text; std::getline(in, text);) {
      std::istringstream words(text);
      Line l{};
      if (words >> l.time >> l.what) {
        for (double& x : l.x) words >> x;
        lines.push_back(l);
      }
    }
    std::size_t next = 0;
    const auto apply = [&](const Line& l, long long now) {
      if (l.what == "set") band.set(static_cast<int>(l.x[0]), l.x[1]);
      else if (l.what == "midi") band.midi(static_cast<int>(l.time - now), static_cast<int>(l.x[0]), static_cast<int>(l.x[1]), static_cast<int>(l.x[2]));
    };
    for (; next < lines.size() && lines[next].time == 0 && lines[next].what == "set"; ++next) apply(lines[next], 0);
    band.use(cast);
    std::vector<double> left(static_cast<std::size_t>(block)), right(left), out;
    for (long long now = 0; !lines.empty() && now < lines.back().time; now += block) {
      for (; next < lines.size() && lines[next].time < now + block; ++next) apply(lines[next], now);
      band.process(left.data(), right.data(), block);
      for (std::size_t i = 0; i < left.size(); ++i) out.push_back(left[i]), out.push_back(right[i]);
    }
    std::ofstream(argv[2], std::ios::binary).write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(double)));
    std::printf("latency %d faults %d refused %d last %d by %d\n", band.latency(), band.faults(), band.refused(), band.refusedNote(), band.refusedBy());
    for (int k = 0; k < vb::kSettings; ++k)
      if (band.moved(k)) std::printf("moved %d %.6f\n", k, band.get(k));
  } catch (const std::exception& e) {
    return std::fprintf(stderr, "%s\n", e.what()), 1;
  }
}
