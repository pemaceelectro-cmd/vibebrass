// The plug-in: up to eight musicians, each with an exported instrument (.vbinst), played by the host. The sound is made in cpp/engine, the threads
// are held apart in cpp/adapters/Band.h; here are only the parameters, the saved state and the window.

#pragma once

#include <array>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "IPlug_include_in_plug_hdr.h"
#include "Band.h"
#include "Library.h"
#if IPLUG_EDITOR
#include "Controls.h"
#endif

const int kNumPresets = 1;

// The parameters are the settings of cpp/adapters/Settings.h, by the same numbers. They are saved in the sessions by them: none is ever moved.
const int kNumParams = vibebrass::kSettings;

enum ControlTags { kTagKeyboard = 0 };

using namespace iplug;
using namespace igraphics;

class VibeBrass final : public iplug::Plugin
#if IPLUG_EDITOR
    , private controls::Controllers
#endif
{
public:
  explicit VibeBrass(const InstanceInfo& info);

  void OnParamChange(int index) override;
  void OnIdle() override;
  bool SerializeState(IByteChunk& chunk) const override;
  int UnserializeState(const IByteChunk& chunk, int start) override;
  /// The keyboards of the window play the musician who is chosen.
  void SendMidiMsgFromUI(const IMidiMsg& message) override;

#if IPLUG_DSP
  void ProcessBlock(sample** inputs, sample** outputs, int frames) override;
  void ProcessMidiMsg(const IMidiMsg& message) override;
  void OnReset() override;
#endif

private:
  using Paths = std::array<std::string, static_cast<std::size_t>(vibebrass::kChairs)>;       // UTF-8; empty: nobody

  Paths Files() const;
  /// Reads the files and changes the musicians. A file that is missing or damaged leaves an empty chair, and message_ says why.
  void Seat(const Paths& files);
  void SeatOne(int chair, const std::string& file);
  void Form(const vibebrass::Offered& ensemble);
  std::filesystem::path Folder() const;
  void Set(int index, double value);
  const vibebrass::Instrument* Of(const vibebrass::Cast& cast, int chair) const { return cast[static_cast<std::size_t>(chair)].get(); }
  int First() const;                                                 // the first chair that is taken; -1: none
#if IPLUG_EDITOR
  void Layout(IGraphics* graphics);
  void Arrange();
  void Choose(int chair);
  void ShareSettings();
  std::string Ensemble() const;
  controls::Seat::Shown Look(int chair) const;
  controls::Plan::Shown LookAround() const;
  controls::Live::Line Status() const;
  // The MIDI controllers, for the menus of the right click. One of a musician's settings moves it for all those who listen to its channel.
  int Chosen(int param) const override;
  int Usual(int param) const override;
  void Choose(int param, int controller) override;
  bool Learning(int param) const override;
  void Learn(int param, bool yes) override;
#endif

  vibebrass::Band band_;
  std::mutex change_;                                                // one change of musicians at a time
  mutable std::mutex state_;                                         // files_ and message_: hosts save from other threads
  Paths files_;
  std::string message_;
  std::vector<double> left_, right_;
#if IPLUG_EDITOR
  int chosen_ = 0;                                                   // musician
  vibebrass::Cast arranged_;                                         // that the window shows
  bool room_ = false;                                                // the window shows a room
  std::vector<std::pair<controls::Knob*, vibebrass::Each>> own_;     // knobs of the musician
  std::vector<std::pair<controls::Knob*, vibebrass::Whole>> shared_;
  controls::Menu *channel_ = nullptr, *articulation_ = nullptr, *mute_ = nullptr;
  std::vector<vibebrass::Listed> found_;                             // what the list of instruments that is open shows
#endif
};
