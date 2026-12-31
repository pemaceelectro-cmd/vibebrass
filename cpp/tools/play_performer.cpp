// One player alone, at the rate of the engine, without small variations nor noises: the tests compare it with python/vibebrass/live/player.py.
//
//     play_performer trumpet.vbinst messages.txt sound.f64 [equal] [chunk]
//
// One message per line: "hop what values", as in play_instrument.cpp. The output is raw doubles, Pa at 1 m.
//     0 on 60 100        300 off 60       0 control breath 0.8       0 articulation fall       0 mute cup       0 bend 0.7       900 panic       9000 end

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "Common.h"
#include "Denormals.h"
#include "Performer.h"

namespace vb = vibebrass;

int main(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "play_performer instrument messages sound [equal] [chunk]\n"), 2;
  try {
    const auto instrument = load(argv[1]);
    vb::Performer player(instrument, 1, vb::Life::none());
    player.setEqual(argc > 4 ? std::atof(argv[4]) : 0.0);
    player.setNoises(1.0, 0.0);
    const int chunk = argc > 5 ? std::atoi(argv[5]) : 32;
    const vb::NoDenormals guard;
    std::ifstream in(argv[2]);
    std::vector<double> sound;
    long long now = 0;
    const char* controls[] = {"breath", "vibrato", "automatic", "rate", "brightness", "hand"};
    for (std::string line; std::getline(in, line);) {
      std::istringstream words(line);
      long long at = 0;
      std::string what, name;
      double x = 0;
      int note = 0, velocity = 0;
      if (!(words >> at >> what)) continue;
      while (now < at) {
        const int n = static_cast<int>(std::min<long long>(chunk, at - now));
        sound.resize(sound.size() + static_cast<std::size_t>(n * vb::kHop));
        player.run(sound.data() + now * vb::kHop, n);
        now += n;
      }
      if (what == "on") {
        words >> note >> velocity;
        if (!player.noteOn(note, velocity)) std::printf("refused %d\n", note);
      } else if (what == "off") words >> note, player.noteOff(note);
      else if (what == "bend") words >> x, player.control(vb::Control::Bend, x);
      else if (what == "panic") player.panic();
      else if (what == "control") {
        words >> name >> x;
        for (int k = 0; k < 6; ++k)
          if (name == controls[k]) player.control(static_cast<vb::Control>(k), x);
      } else if (what == "articulation" || what == "mute") {
        words >> name;
        for (int k = 0; k < vb::kArticulations && what == "articulation"; ++k)
          if (name == vb::nameOf(static_cast<vb::Articulation>(k))) player.articulate(static_cast<vb::Articulation>(k));
        for (int k = 0; k < vb::kMutes && what == "mute"; ++k)
          if (name == vb::nameOf(static_cast<vb::Mute>(k))) player.mute(static_cast<vb::Mute>(k));
      }
    }
    std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<const char*>(sound.data()), static_cast<std::streamsize>(sound.size() * sizeof(double)));
  } catch (const std::exception& e) {
    return std::fprintf(stderr, "%s\n", e.what()), 1;
  }
}
