// The share of the real time that an ensemble takes on this computer, through the adapter of the plug-ins. Everyone plays at once.
//
//     measure_load trumpet.vbinst horn.vbinst ... [--players 8] [--block 256] [--seconds 20] [--paced] [--hall 3]
//
// --players: the files are taken again until there are so many. --hall: 0 to 4, in the order of the menu.
// --paced: each block waits for its time, as in a host. The helpers then fall asleep between blocks, and must wake up.
// A mean above 0.5, or many late blocks, will crackle.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "Band.h"
#include "Common.h"

namespace vb = vibebrass;

int main(int count, char** arguments) {
  int block = 256, players = 0, hall = 3;
  double seconds = 20.0;
  bool paced = false;
  std::vector<const char*> files;
  for (int k = 1; k < count; ++k) {
    if (!std::strcmp(arguments[k], "--block") && k + 1 < count) block = std::max(16, std::atoi(arguments[++k]));
    else if (!std::strcmp(arguments[k], "--seconds") && k + 1 < count) seconds = std::atof(arguments[++k]);
    else if (!std::strcmp(arguments[k], "--players") && k + 1 < count) players = std::atoi(arguments[++k]);
    else if (!std::strcmp(arguments[k], "--hall") && k + 1 < count) hall = std::atoi(arguments[++k]);
    else if (!std::strcmp(arguments[k], "--paced")) paced = true;
    else files.push_back(arguments[k]);
  }
  if (files.empty()) return std::printf("measure_load instruments... [--players 8] [--block 256] [--seconds 20] [--paced] [--hall 3]\n"), 2;
  if (!players) players = static_cast<int>(files.size());
  players = std::min(players, vb::kChairs);
  try {
    using Clock = std::chrono::steady_clock;
    const double rate = 48000.0;
    vb::Band band;
    vb::Cast cast;
    for (int k = 0; k < players; ++k) cast[static_cast<std::size_t>(k)] = load(files[static_cast<std::size_t>(k) % files.size()]);
    band.set(vb::number(vb::Whole::Hall), hall);
    band.prepare(rate, block);
    const auto before = Clock::now();
    band.use(cast);
    const double ready = std::chrono::duration<double>(Clock::now() - before).count();
    std::vector<double> left(static_cast<std::size_t>(block)), right(left), took;
    const int beat = static_cast<int>(0.5 * rate / block);
    std::vector<int> held(static_cast<std::size_t>(players), -1);
    const auto start = Clock::now();
    for (int k = 0, step = 0; k * static_cast<double>(block) < seconds * rate; ++k) {
      if (k % beat == 0) {
        for (int p = 0; p < players; ++p) {
          const vb::Instrument& i = *cast[static_cast<std::size_t>(p)];
          const int note = (i.lowest + i.highest) / 2 + (step + p) % 7;
          band.midi(0, 0x90 | p, note, 90);
          if (int& last = held[static_cast<std::size_t>(p)]; last >= 0 && last != note) band.midi(10, 0x80 | p, last, 0), last = note;
          else last = note;
        }
        ++step;
      }
      if (paced) std::this_thread::sleep_until(start + std::chrono::microseconds(static_cast<long long>(1e6 * k * block / rate)));
      const auto begin = Clock::now();
      band.process(left.data(), right.data(), block);
      took.push_back(std::chrono::duration<double>(Clock::now() - begin).count() * rate / block);
    }
    double sum = 0.0;
    int late = 0;
    for (const double t : took) sum += t, late += t > 1.0;
    const auto all = took.size();
    std::sort(took.begin(), took.end());
    std::printf("%d musicians: mean %.3f, 99 %% of the blocks below %.3f, worst %.3f, late %d of %d, faults %d, ready in %.2f s\n", players, sum / static_cast<double>(all),
                took[all * 99 / 100], took.back(), late, static_cast<int>(all), band.faults(), ready);
  } catch (const std::exception& e) {
    return std::fprintf(stderr, "%s\n", e.what()), 1;
  }
}
