// A player at the rate of the host: timed messages in, blocks of sound out, ahead of the bell and behind it.

#pragma once

#include <array>
#include <memory>
#include <vector>

#include "Performer.h"
#include "Resampler.h"

namespace vibebrass {

struct Event {
  enum Kind { NoteOn, NoteOff, Control, Articulation, Mute, Panic } kind = Panic;
  int a = 0, b = 0;                                    // note and velocity; number of the control, of the articulation or of the mute
  double x = 0.0;
};
Event noteOn(int note, int velocity);
Event noteOff(int note);
/// From 0 to 1; semitones for the bend.
Event control(Control what, double value);
Event articulation(Articulation what);
Event mute(Mute what);
Event panic();

/// Filter from the pressure on the axis of a bell to that behind it, last tap first: `behind` of python/vibebrass/performance/stage.py, without its
/// delay (minimum phase).
BufferOf<float> behindBell(double radius, double rate, int taps);

class Musician {
public:
  /// To be made where one may wait. Throws if the rate cannot be used.
  Musician(std::shared_ptr<const Instrument> instrument, double rate, int longest, int seed = 1);

  /// offset: samples of the host from the start of the next block; later: seconds after it. Messages of the same time keep their order.
  void send(int offset, const Event& event, double later = 0.0);
  /// Up to `longest` frames, in `ahead` and `behind`: Pa, at 1 m from the bell.
  void render(int frames);
  const double* ahead() const { return ahead_.data(); }
  const double* behind() const { return behind_.data(); }
  /// Everything at rest, and the controls where they are.
  void reset();

  Performer& performer() { return performer_; }
  const Performer& performer() const { return performer_; }
  const Instrument& instrument() const { return performer_.instrument(); }
  double delay() const { return resampler_.delay(); }  // s
  int faults = 0, refused = 0, lastRefused = -1;       // restarts; notes that the instrument does not have

private:
  struct Timed {
    long long hop;
    Event event;
  };
  void handle(const Event& event);
  void put(long long hop, const Event& event);
  void soften(int frames);

  Performer performer_;
  Resampler resampler_;
  double rate_;
  long long now_ = 0, clock_ = 0;                      // hop; sample of the host
  std::vector<Timed> queue_, inbox_;                   // the latest first; those of the next block, with their offset instead of the hop
  std::vector<double> inboxLater_;
  double kept_[kLargest * kHop];                       // whole hops are computed: what is beyond the last block
  int have_ = 0;
  Buffer ahead_, behind_;
  // What goes behind the bell: a filter for each mute, that changes in a few milliseconds.
  std::array<BufferOf<float>, static_cast<std::size_t>(kMutes)> filters_;      // last tap first
  BufferOf<float> past_;
  int taps_ = 0, fade_ = 1, moved_ = 0, quiet_ = 0;
  Mute heard_ = Mute::Open, before_ = Mute::Open;
};

}  // namespace vibebrass
