// The audio loop of one player: lips, mouthpiece and air column. Port of python/vibebrass/dsp/brass_kernel.py, which explains the model.
//
// The lips and the tube are computed sample by sample in double precision, as in Python. The two filters of the bell are computed for one hop at
// a time, in single precision: the wave takes longer than that to come back, so nothing changes but the last digits and the time it takes.

#pragma once

#include <cstdint>
#include <vector>

#include "Numeric.h"

namespace vibebrass {

constexpr double kEngineRate = 96000.0;                // Hz
constexpr int kHop = 16;                               // samples between two values of the controls
constexpr int kSegments = 4;                           // of the outward tube
constexpr int kLine = 4096;                            // samples, power of two
constexpr int kStopped = 1;                            // state of the bell of a horn that the hand stops
constexpr double kHopRate = kEngineRate / kHop;
constexpr int kLargest = 32;                           // hops computed at once
constexpr double kSoundSpeed = 347.2, kAirDensity = 1.177;      // m/s, kg/m3

/// Rows of the controls. DelayA and DelayB: samples of the way back; Fade goes from A (0) to B (1). PlaceA and PlaceB: of a plunger.
/// Buzz: of the lips under a slur, in step with the swing that they have when it is 0, BuzzLead turns ahead.
enum ControlRow { kMouth, kLipFrequency, kLipOpening, kLipMass, kLipQuality, kDelayA, kDelayB, kFade, kBreathNoise, kPlaceA, kPlaceB, kBuzz, kBuzzFrequency, kBuzzLead, kRows };

/// The first column is the end of the block before; then one value for each hop, with straight lines in between.
struct Controls {
  double x[kRows][kLargest + 1];
};

/// What the loop needs of an air column. Made from the file once, then read only.
struct AirColumn {
  double compliance = 0, inertance = 0, firstImpedance = 0, lipWidth = 0, steepening = 0, stoppedSteepening = 0, segmentDelay = 0, throatArea = 0;
  double roundness = 0;                                // m Hz: height of the opening under which it is also narrower, times the frequency of the lips
  int routesApart = 0;                                 // from a bell to the same with the next place of the plunger
  Buffer scatter;                                      // [cell]
  BufferOf<float> bells, horns;                        // [route][tap] and [state][tap], last tap first
  int bellTaps = 0, hornTaps = 0;                      // length of a row
  std::vector<int> states;                             // [route]
  std::vector<int> bellReach, hornReach;               // [state], taps in use, a multiple of 8
};

class Kernel {
public:
  /// To be made where one may wait.
  explicit Kernel(const AirColumn& air, int seed = 1);
  void reset();
  /// The pressure at 1 m, Pa, for whole hops. route: the bells before and after a valve moves.
  void process(double* out, const Controls& controls, const int (&route)[2], int hops);

private:
  struct Bell {
    int route = -1;
    float returned[kHop], sent[kHop];
  };
  const Bell& bell(int route);

  const AirColumn& air_;
  std::uint64_t seed_, first_;
  long long at_ = 0;
  double y_ = 0, v_ = 0, flow_ = 0, hiss_ = 0, cup_ = 0;
  double middle_ = 0, since_ = 0, period_ = 0, turnOfBuzz_ = 0;       // of the swing of the lips: samples since they went up through its middle
  Table there_, back_;                                 // two rows each, which take turns
  int turn_ = 0;
  Table lines_, home_;
  BufferOf<float> past_;                               // written twice, so that it is read in one piece
  int size_;                                           // of the line that it holds
  Bell bells_[4];
  int ready_ = 0;
};

}  // namespace vibebrass
