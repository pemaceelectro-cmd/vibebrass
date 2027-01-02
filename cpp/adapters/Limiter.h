// The last step of the plug-in: full scale is never passed, and the wave keeps its shape. The gain goes down just before a peak, on both sides at once,
// so that a loud note gets softer instead of being distorted. Below the ceiling nothing changes, except for the delay.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace vibebrass {

class Limiter {
public:
  static constexpr double kCeiling = 0.97;             // of full scale
  static constexpr double kAhead = 0.0015;             // s: how much sooner the gain goes down, and the delay
  static constexpr double kHold = 0.03, kBack = 0.15;  // s: a low note must not move the gain at each of its periods

  /// Takes memory: not from the audio thread.
  void prepare(double rate) {
    ahead_ = std::max(1, static_cast<int>(std::lround(kAhead * rate)));
    hold_ = static_cast<int>(kHold * rate);
    back_ = 1.0 - std::exp(-1.0 / (kBack * rate));
    for (auto* x : {&left_, &right_, &gains_, &needed_}) x->resize(static_cast<std::size_t>(ahead_));
    reset();
  }
  void reset() {
    for (auto* x : {&left_, &right_}) std::fill(x->begin(), x->end(), 0.0);
    for (auto* x : {&gains_, &needed_}) std::fill(x->begin(), x->end(), 1.0);
    at_ = held_ = 0;
    calm_ = ahead_;
    gain_ = 1.0;
    sum_ = ahead_;
  }
  int delay() const { return ahead_; }                 // samples

  void process(double* left, double* right, int frames) {
    if (!ahead_) return;
    for (int i = 0; i < frames; ++i) {
      const auto k = static_cast<std::size_t>(at_);
      const double size = std::max(std::abs(left[i]), std::abs(right[i])), needed = size > kCeiling ? kCeiling / size : 1.0;
      needed_[k] = needed;
      calm_ = needed < 1.0 ? 0 : std::min(calm_ + 1, ahead_);
      // The least gain that the samples on their way need.
      const double least = calm_ >= ahead_ ? 1.0 : *std::min_element(needed_.begin(), needed_.end());
      if (least <= gain_) {
        if (least < 1.0) held_ = hold_;
        gain_ = least;
      } else if (held_ > 0) --held_;
      else {
        gain_ = std::min(least, gain_ + back_ * (1.0 - gain_));
        if (gain_ > 1.0 - 1e-6) gain_ = least;
      }
      // Its mean over the delay goes down in a straight line, and is there when the peak comes out.
      sum_ += gain_ - gains_[k];
      gains_[k] = gain_;
      const double x = left_[k], y = right_[k];
      left_[k] = left[i], right_[k] = right[i];
      at_ = at_ + 1 == ahead_ ? 0 : at_ + 1;
      if (!at_) {                                      // without the rounding errors of the sum
        sum_ = 0.0;
        for (const double g : gains_) sum_ += g;
      }
      const double mean = sum_ / ahead_;
      left[i] = x * mean, right[i] = y * mean;
    }
  }

private:
  std::vector<double> left_, right_, gains_, needed_;
  int ahead_ = 0, hold_ = 0, at_ = 0, held_ = 0, calm_ = 0;
  double back_ = 0.0, gain_ = 1.0, sum_ = 0.0;
};

}  // namespace vibebrass
