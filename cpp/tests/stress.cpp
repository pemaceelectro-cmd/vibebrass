// Plays an ensemble at random, as badly as a host can, and checks what must hold on the audio thread: no memory is taken, the sound is finite and
// within full scale, and no musician has to be restarted. Then the panic must bring silence.
//
//     stress seconds seed rate trumpet.vbinst horn.vbinst ...

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "Band.h"
#include "../tools/Common.h"
#include "Counting.h"

namespace vb = vibebrass;

int main(int count, char** arguments) {
  if (count < 5) return 2;
  const double seconds = std::atof(arguments[1]), rate = std::atof(arguments[3]);
  vb::Dice dice(static_cast<std::uint64_t>(std::atoll(arguments[2])));
  const auto uniform = [&] { return 0.5 + 0.49999 * dice.flat(); };
  const auto whole = [&](int low, int high) { return low + static_cast<int>(uniform() * (high - low + 1)); };
  try {
    constexpr int kBlock = 1024;
    vb::Band band;
    vb::Cast cast;
    int players = 0;
    for (int k = 4; k < count && players < vb::kChairs; ++k) cast[static_cast<std::size_t>(players++)] = load(arguments[k]);
    band.prepare(rate, kBlock);
    band.use(cast);
    std::vector<double> left(kBlock), right(kBlock);
    long long done = 0, memory = 0;
    double loudest = 0.0;
    bool sound = true;
    while (done < seconds * rate) {
      const int n = uniform() < 0.2 ? whole(1, kBlock) : 128, events = uniform() < 0.1 ? whole(1, 12) : 0;
      if (uniform() < 0.002) band.refresh();           // it may take memory: it is the other thread that does it
      const long long before = taken;
      for (int k = 0; k < events; ++k) {
        const int offset = whole(0, n - 1), who = whole(0, players - 1);
        const double x = uniform();
        const vb::Instrument& i = *cast[static_cast<std::size_t>(who)];
        if (x < 0.45) band.midi(offset, 0x90 | who, whole(i.lowest - 3, i.highest + 3), whole(1, 127));
        else if (x < 0.75) band.midi(offset, 0x80 | who, whole(i.lowest - 3, i.highest + 3), 0);
        else if (x < 0.80) band.midi(offset, 0xE0 | who, whole(0, 127), whole(0, 127));
        else if (x < 0.88) band.midi(offset, 0xB0 | who, whole(0, 119), whole(0, 127));
        else if (x < 0.93) band.midi(offset, 0x90 | who, vb::Switches(i).first + whole(0, 15), 100);
        else if (x < 0.935) band.midi(offset, 0xB0 | who, whole(120, 127), 0);
        else {
          const int setting = whole(0, vb::kSettings - 1);
          const vb::Range r = vb::rangeOf(setting);
          band.set(setting, r.low + uniform() * (r.high - r.low));
        }
      }
      band.process(left.data(), right.data(), n);
      memory += taken - before;
      for (int i = 0; i < n; ++i) {
        const double x = std::max(std::abs(left[static_cast<std::size_t>(i)]), std::abs(right[static_cast<std::size_t>(i)]));
        sound = sound && x <= 1.0;                     // false for a number that is not one
        loudest = std::max(loudest, x);
      }
      done += n;
    }
    band.set(vb::number(vb::Whole::Hall), 0);
    band.refresh();
    band.stop();
    double after = 0.0;
    for (long long rest = 0; rest < 4 * rate; rest += 128) {
      band.process(left.data(), right.data(), 128);
      band.refresh();
      after = 0.0;
      for (int i = 0; i < 128; ++i) after = std::max(after, std::abs(left[static_cast<std::size_t>(i)]));
    }
    std::printf("load %.2f, peak %.3f, after the panic %.1e, allocations %lld, faults %d, refused %d\n", band.load(), loudest, after, memory, band.faults(), band.refused());
    return sound && !band.faults() && memory == 0 && loudest > 1e-3 && after < 1e-3 ? 0 : 1;
  } catch (const std::exception& e) {
    return std::fprintf(stderr, "%s\n", e.what()), 1;
  }
}
