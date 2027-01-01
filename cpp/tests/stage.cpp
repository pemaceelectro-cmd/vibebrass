// Puts sounds in a room, for the comparison with python/vibebrass/performance/stage.py.
//
//     stage sounds.f64 out.f64 rate hall array back height layout spacing kind kind ...
//     stage filter out.f32 rate radius taps
//
// sounds: raw doubles, two rows for each player (ahead of the bell and behind it). out: left then right for each sample.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "Musician.h"
#include "Placement.h"

namespace vb = vibebrass;

int main(int count, char** a) {
  if (count == 6 && std::string(a[1]) == "filter") {
    const auto h = vb::behindBell(std::atof(a[4]), std::atof(a[3]), std::atoi(a[5]));
    std::ofstream(a[2], std::ios::binary).write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size() * sizeof(float)));
    return 0;
  }
  if (count < 11) return 2;
  vb::Scene scene;
  const double rate = std::atof(a[3]);
  scene.hall = static_cast<vb::Hall>(std::atoi(a[4])), scene.array = static_cast<vb::Array>(std::atoi(a[5]));
  scene.back = std::atof(a[6]), scene.height = std::atof(a[7]);
  scene.layout = static_cast<vb::Layout>(std::atoi(a[8])), scene.spacing = std::atof(a[9]);
  std::vector<vb::Kind> kinds;
  for (int k = 10; k < count; ++k) kinds.push_back(static_cast<vb::Kind>(std::atoi(a[k])));
  std::ifstream in(a[1], std::ios::binary);
  const std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::vector<double> x(raw.size() / sizeof(double));
  std::copy(raw.begin(), raw.end(), reinterpret_cast<char*>(x.data()));
  const std::size_t rows = 2 * kinds.size(), n = x.size() / rows;
  std::vector<vb::Source> sources;
  for (vb::Source s : vb::bells(scene, kinds)) {
    sources.push_back(s);
    s.side = vb::Source::Behind;
    sources.push_back(s);
  }
  vb::Room room(vb::hall(scene.hall).space, sources, vb::microphones(scene.array, vb::microphonePlace(scene)), rate);
  std::vector<double> left(n), right(n), both(2 * n);
  std::vector<const double*> from;
  for (std::size_t k = 0; k < rows; ++k) from.push_back(x.data() + k * n);
  for (std::size_t k = 0; k < rows; ++k)
    for (std::size_t i = 0; i < n; ++i) x[k * n + i] *= vb::balance(kinds[k / 2], true);
  double* out[2] = {left.data(), right.data()};
  room.process(from.data(), out, static_cast<int>(n));
  for (std::size_t i = 0; i < n; ++i) both[2 * i] = left[i], both[2 * i + 1] = right[i];
  std::ofstream(a[2], std::ios::binary).write(reinterpret_cast<const char*>(both.data()), static_cast<std::streamsize>(both.size() * sizeof(double)));
}
