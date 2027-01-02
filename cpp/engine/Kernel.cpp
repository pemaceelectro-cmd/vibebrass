#include "Kernel.h"

#include <cmath>

#include "Simd.h"

namespace vibebrass {

namespace {

/// Cubic (Catmull-Rom) reading, `delay` samples before `at`.
inline double read(const double* line, long long at, double delay) {
  const int m = static_cast<int>(delay);
  const double e = delay - m;
  const auto x = [&](int k) { return line[static_cast<std::size_t>((at - m + k) & (kLine - 1))]; };
  const double a = x(1), b = x(0), c = x(-1), d = x(-2);
  return b + 0.5 * e * (c - a + e * (2 * a - 5 * b + 4 * c - d + e * (3 * (b - c) + d - a)));
}

/// out[i] = sum of h[k] x[i + k], for one hop; taps is a multiple of 8. Four outputs at a time share what they read.
void filter(const float* h, const float* x, int taps, float* out) {
  static_assert(kHop % 4 == 0, "four outputs at a time");
  for (int i = 0; i < kHop; i += 4) {
    PackF s[4] = {PackF::all(0.f), PackF::all(0.f), PackF::all(0.f), PackF::all(0.f)}, t[4] = {s[0], s[0], s[0], s[0]};
    int k = 0;
    for (; k + 16 <= taps; k += 16) {
      const PackF a = PackF::load(h + k), b = PackF::load(h + k + 8);
      for (int j = 0; j < 4; ++j) {
        s[j] = PackF::fma(a, PackF::load(x + i + j + k), s[j]);
        t[j] = PackF::fma(b, PackF::load(x + i + j + k + 8), t[j]);
      }
    }
    for (; k < taps; k += 8)
      for (int j = 0; j < 4; ++j) s[j] = PackF::fma(PackF::load(h + k), PackF::load(x + i + j + k), s[j]);
    for (int j = 0; j < 4; ++j) out[i + j] = static_cast<float>((s[j] + t[j]).sum());
  }
}

int powerOfTwo(int n) {
  int size = 1;
  while (size < n) size *= 2;
  return size;
}

}  // namespace

Kernel::Kernel(const AirColumn& air, int seed) : air_(air), size_(powerOfTwo(std::max(air.bellTaps, air.hornTaps) + 2 * kHop)) {
  first_ = 88172645463325252ull ^ (static_cast<std::uint64_t>(seed) * 0x9E3779B97F4A7C1ull & 0x7FFFFFFFFFFFFFFull);
  const int cells = static_cast<int>(air.scatter.size());
  there_.resize(2, cells + 1);
  back_.resize(2, cells + 1);
  lines_.resize(kSegments, kLine);
  home_.resize(1, kLine);
  past_.assign(static_cast<std::size_t>(2 * size_), 0.f);
  seed_ = first_;
}

void Kernel::reset() {
  seed_ = first_;
  at_ = 0;
  y_ = v_ = flow_ = hiss_ = cup_ = 0.0;
  middle_ = since_ = period_ = turnOfBuzz_ = 0.0;
  turn_ = 0;
  there_.clear();
  back_.clear();
  lines_.clear();
  home_.clear();
  std::fill(past_.begin(), past_.end(), 0.f);
}

/// Both filters for the hop that was just written, computed when they are first asked for.
const Kernel::Bell& Kernel::bell(int route) {
  for (int k = 0; k < ready_; ++k)
    if (bells_[k].route == route) return bells_[k];
  Bell& b = bells_[ready_ < 4 ? ready_++ : 3];
  b.route = route;
  const int state = air_.states[static_cast<std::size_t>(route)];
  // Rows end with their first tap: the taps in use are the last ones.
  const auto run = [&](const BufferOf<float>& rows, int row, int length, int reach, float* out) {
    filter(rows.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(length) + (length - reach), past_.data() + ((at_ - reach + 1) & (size_ - 1)), reach, out);
  };
  run(air_.bells, route, air_.bellTaps, air_.bellReach[static_cast<std::size_t>(state)], b.returned);
  run(air_.horns, state, air_.hornTaps, air_.hornReach[static_cast<std::size_t>(state)], b.sent);
  return b;
}

void Kernel::process(double* out, const Controls& controls, const int (&route)[2], int hops) {
  const double dt = 1 / kEngineRate, cup = air_.compliance, z1 = air_.firstImpedance, segment = air_.segmentDelay;
  const double noise = 0.5 * kAirDensity / (air_.throatArea * air_.throatArea), bernoulli = std::sqrt(2 / kAirDensity);
  const double q = 1 / (1 + dt / air_.inertance * z1), g = dt / air_.inertance * q, den = cup / dt + g;
  const int cells = static_cast<int>(air_.scatter.size()), last = static_cast<int>(air_.states.size()) - 1, whole = static_cast<int>(segment);
  const double* const scatter = air_.scatter.data();
  double p = cup_, y = y_, v = v_, flow = flow_, hiss = hiss_, middle = middle_, since = since_, period = period_, turn = turnOfBuzz_;
  const double follow = dt / 0.01;
  const auto steepeningOf = [&](int r) { return air_.states[static_cast<std::size_t>(r)] == kStopped ? air_.stoppedSteepening : air_.steepening; };
  const double before = steepeningOf(route[0]), change = steepeningOf(route[1]) - before;
  std::uint64_t seed = seed_;
  for (int hop = 0; hop < hops; ++hop, out += kHop) {
    double from[kRows], step[kRows], wave[kHop];
    for (int j = 0; j < kRows; ++j) {
      from[j] = controls.x[j][hop];
      step[j] = (controls.x[j][hop + 1] - from[j]) / kHop;
    }
    const auto now = [&](int row, int i) { return from[row] + i * step[row]; };
    for (int i = 0; i < kHop; ++i) {
      const long long n = at_ + i;
      const auto w = static_cast<std::size_t>(n & (kLine - 1));
      // Lips.
      const double mouth = now(kMouth, i), omega = 2 * kPi * now(kLipFrequency, i);
      double opening = now(kLipOpening, i);
      const bool up = y > middle;
      if (const double buzz = now(kBuzz, i); buzz > 0) {
        turn += now(kBuzzFrequency, i) * dt;
        opening *= 1 + buzz * std::sin(2 * kPi * turn);
      } else turn = since / std::max(period, 1.0) + now(kBuzzLead, i);
      double force = (mouth - p) / now(kLipMass, i) - omega / now(kLipQuality, i) * v - omega * omega * (y - opening);
      if (y < 0) force -= 3 * omega * omega * y + omega * v;           // they press on each other
      v += dt * force;
      y += dt * v;
      middle += follow * (y - middle);
      since += 1;
      if (y > middle && !up) period = since, since = 0.0;
      const double area = y > 0 ? y * y / (y + air_.roundness / now(kLipFrequency, i)) * air_.lipWidth : 0.0;
      // Turbulence, stronger with the flow.
      seed ^= seed << 13;
      seed ^= seed >> 7;
      seed ^= seed << 17;
      hiss += 0.35 * (static_cast<double>(static_cast<std::int64_t>(seed)) * 1.0842021724855044e-19 - hiss);
      const double turbulence = now(kBreathNoise, i) * noise * flow * std::abs(flow) * hiss;
      // Cup, throat and first cell: flow = f0 + g p, and the flow of the lips is proportional to sqrt(mouth - p).
      const double *there = there_[turn_], *back = back_[turn_];
      const double f0 = (flow - dt / air_.inertance * (2 * back[0] + turbulence)) * q;
      const double drop = mouth - (cup / dt * p - f0) / den, half = 0.5 * area * bernoulli / den;
      const double root = std::sqrt(half * half + std::abs(drop)) - half;
      p = mouth - (drop >= 0 ? root * root : -root * root);
      flow = f0 + g * p;
      // Tube, homeward, then mouthpipe. The filters of the bell are a hop late: no length may be shorter than that.
      const double fade = now(kFade, i);
      const auto home = [&](int row) { return read(home_[0], n, std::max(now(row, i), kHop + 2.0)); };
      double x = fade < 1 ? home(kDelayA) : 0.0;
      if (fade > 0) {
        const double other = home(kDelayB);
        x += fade < 1 ? fade * (other - x) : other;
      }
      double *on = there_[1 - turn_], *off = back_[1 - turn_];
      const double entering = back[0] + z1 * flow;
      back_[turn_][cells] = x;                         // what comes from the tube, as one more cell
      int j = 0;
      for (; j + Pack::kSize <= cells; j += Pack::kSize) {
        const Pack a = Pack::load(there + j), b = Pack::load(back + j + 1), apart = Pack::load(scatter + j) * (a - b);
        (b + apart).store(off + j);
        (a + apart).store(on + j + 1);
      }
      for (; j < cells; ++j) {
        const double apart = scatter[j] * (there[j] - back[j + 1]);
        off[j] = back[j + 1] + apart;
        on[j + 1] = there[j] + apart;
      }
      on[0] = entering;
      double z = on[cells];
      turn_ = 1 - turn_;
      // Tube, outward: the crests go faster.
      const double steepening = before + fade * change;
      for (int s = 0; s < kSegments; ++s) {
        double* line = lines_[s];
        line[w] = z;
        z = read(line, n, segment - steepening * line[static_cast<std::size_t>((n - whole) & (kLine - 1))]);
      }
      wave[i] = z;
    }
    // Bell.
    for (int i = 0; i < kHop; ++i) {
      const auto w = static_cast<std::size_t>((at_ + i) & (size_ - 1));
      past_[w] = past_[w + static_cast<std::size_t>(size_)] = static_cast<float>(wave[i]);
    }
    ready_ = 0;
    for (int i = 0; i < kHop; ++i) {
      const double fade = now(kFade, i), place[2] = {now(kPlaceA, i), now(kPlaceB, i)};
      const bool alike = route[0] == route[1] && place[0] == place[1];
      double home = 0.0, sound = 0.0;
      for (int slot = 0; slot < 2; ++slot) {
        const double share = alike ? 1.0 - slot : slot ? fade : 1 - fade;
        if (share <= 0) continue;
        const int floor = static_cast<int>(place[slot] + 1e-9);
        const double between = std::max(place[slot] - floor, 0.0);
        const int one = std::min(route[slot] + floor * air_.routesApart, last);
        const Bell& b = bell(one);
        double returned = b.returned[i], sent = b.sent[i];
        if (between > 1e-9 && one + air_.routesApart <= last) {        // only with a plunger
          const Bell& next = bell(one + air_.routesApart);
          returned += between * (next.returned[i] - returned);
          sent += between * (next.sent[i] - sent);
        }
        home += share * returned;
        sound += share * sent;
      }
      home_[0][(at_ + i) & (kLine - 1)] = home;
      out[i] = sound;
    }
    at_ += kHop;
  }
  cup_ = p, y_ = y, v_ = v, flow_ = flow, hiss_ = hiss, seed_ = seed;
  middle_ = middle, since_ = since, period_ = period, turnOfBuzz_ = turn;
}

}  // namespace vibebrass
