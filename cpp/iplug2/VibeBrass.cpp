#include "VibeBrass.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "IPlug_include_in_plug_src.h"

#if IPLUG_EDITOR
#include "IControls.h"
#include "Theme.h"
#endif

namespace vb = vibebrass;
namespace fs = std::filesystem;
using vb::Each;
using vb::Whole;

namespace {

constexpr int kStateVersion = 1;

constexpr int kFirstWhole = vb::kChairs * vb::kEach;
constexpr int movable(int param) { return param < kFirstWhole ? param % vb::kEach : vb::kEach + param - kFirstWhole; }

/// Between the units of the parameters and those of the band: shares are shown in %.
double unit(int param) {
  const int k = movable(param);
  if (k < vb::kEach) return static_cast<Each>(k) >= Each::Breath ? 0.01 : 1.0;
  const Whole x = static_cast<Whole>(k - vb::kEach);
  return x == Whole::Human || x == Whole::Variation || x == Whole::Equal ? 0.01 : 1.0;
}

std::string capital(std::string x) {
  if (!x.empty() && x[0] >= 'a' && x[0] <= 'z') x[0] = static_cast<char>(x[0] - 'a' + 'A');
  return x;
}

/// Where the installer (installer/VibeBrass.iss) put the instruments, or nothing. An installation for the user alone comes first.
fs::path Installed() {
#ifdef OS_WIN
  for (HKEY root : {HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE}) {
    wchar_t folder[1024];
    DWORD bytes = sizeof(folder);
    if (RegGetValueW(root, L"Software\\VibeBrass", L"InstrumentsDir", RRF_RT_REG_SZ, nullptr, folder, &bytes) != ERROR_SUCCESS) continue;
    std::error_code problem;
    if (fs::is_directory(folder, problem)) return folder;
  }
#endif
  return {};
}

}  // namespace

VibeBrass::VibeBrass(const InstanceInfo& info) : iplug::Plugin(info, MakeConfig(kNumParams, kNumPresets)) {
  const auto number = [&](int k, const std::string& name, double step, const char* label) {
    const vb::Range r = vb::rangeOf(k);
    GetParam(k)->InitDouble(name.c_str(), r.usual / unit(k), r.low / unit(k), r.high / unit(k), step, label);
    if (r.low == vb::kSilence) GetParam(k)->SetDisplayText(r.low, "off");
  };
  const auto choice = [&](int k, const std::string& name, const std::initializer_list<const char*>& items) {
    GetParam(k)->InitEnum(name.c_str(), static_cast<int>(vb::rangeOf(k).usual), items);
  };
  for (int who = 0; who < vb::kChairs; ++who) {
    const std::string p = std::to_string(who + 1) + " ";
    const auto of = [&](Each x) { return vb::number(who, x); };
    choice(of(Each::Channel), p + "Channel", {"All", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16"});
    number(of(Each::Level), p + "Level", 0.1, "dB");
    choice(of(Each::Articulation), p + "Articulation",
           {"Normal", "Tenuto", "Accent", "Staccato", "Staccatissimo", "Flutter", "Scoop", "Rip", "Fall", "Doit"});
    choice(of(Each::Mute), p + "Mute", {"Open", "Straight", "Cup", "Harmon", "Plunger", "Stopped"});
    number(of(Each::Breath), p + "Breath", 1.0, "%");
    number(of(Each::Vibrato), p + "Vibrato", 1.0, "%");
    number(of(Each::AutoVibrato), p + "Automatic vibrato", 1.0, "%");
    number(of(Each::VibratoRate), p + "Vibrato rate", 1.0, "%");
    number(of(Each::Brightness), p + "Brightness", 1.0, "%");
    number(of(Each::Hand), p + "Plunger", 1.0, "%");
  }
  const auto all = [](Whole x) { return vb::number(x); };
  number(all(Whole::Volume), "Volume", 0.1, "dB");
  number(all(Whole::BendRange), "Bend range", 0.1, "st");
  number(all(Whole::Human), "Humanise", 1.0, "%");
  choice(all(Whole::Unison), "Unison", {"Off", "On"});
  number(all(Whole::Variation), "Round robin", 1.0, "%");
  number(all(Whole::Equal), "Equal temperament", 1.0, "%");
  number(all(Whole::Noise), "Noises", 0.1, "dB");
  choice(all(Whole::Layout), "Layout", {"Line", "Square", "Arc", "Two rows"});
  number(all(Whole::Spacing), "Spacing", 0.1, "m");
  choice(all(Whole::Hall), "Room", {"Off", "Small room", "Chamber hall", "Concert hall", "Church"});
  number(all(Whole::RoomLevel), "Room level", 0.1, "dB");
  choice(all(Whole::Array), "Microphones", {"AB", "XY", "ORTF", "NOS", "Blumlein", "Decca tree", "Mid-Side"});
  number(all(Whole::ArrayBack), "Microphone distance", 0.1, "m");
  number(all(Whole::ArrayHeight), "Microphone height", 0.1, "m");
  for (int k = 0; k < kNumParams; ++k) OnParamChange(k);

  // Something to play at once, where the installer has been.
  std::error_code problem;
  if (const fs::path one = Installed() / (std::string("trumpet_bb") + vb::kSuffix); fs::is_regular_file(one, problem)) {
    Paths files;
    files[0] = one.u8string();
    Seat(files);
  }

#if IPLUG_EDITOR
  mMakeGraphicsFunc = [&]() { return MakeGraphics(*this, PLUG_WIDTH, PLUG_HEIGHT, PLUG_FPS, GetScaleForScreen(PLUG_WIDTH, PLUG_HEIGHT)); };
  mLayoutFunc = [&](IGraphics* graphics) { Layout(graphics); };
#endif
}

/// Called from any thread, the audio one too: the band only notes the value.
void VibeBrass::OnParamChange(int index) { band_.set(index, unit(index) * GetParam(index)->Value()); }

/// A value that the plug-in chose itself: the host and the window are told.
void VibeBrass::Set(int index, double value) {
  IParam* param = GetParam(index);
  value = param->Constrain(value);
  if (value == param->Value()) return;
  const double normalized = param->ToNormalized(value);
  BeginInformHostOfParamChangeFromUI(index);
  SendParameterValueFromUI(index, normalized);
  EndInformHostOfParamChangeFromUI(index);
  SendParameterValueFromDelegate(index, normalized, true);
}

void VibeBrass::OnIdle() {
  band_.refresh();
  for (int k = 0; k < kNumParams; ++k) {               // the knobs follow MIDI, and the session will hold what is heard
    if (!band_.moved(k)) continue;
    GetParam(k)->Set(band_.get(k) / unit(k));
    SendParameterValueFromDelegate(k, GetParam(k)->GetNormalized(), true);
  }
#if IPLUG_EDITOR
  if (GetUI() && (band_.cast() != arranged_ || room_ != (band_.get(Whole::Hall) > 0.5))) Arrange();
#endif
}

// --- musicians

VibeBrass::Paths VibeBrass::Files() const {
  const std::lock_guard<std::mutex> turn(state_);
  return files_;
}

/// The folder of the first file that is there, else that of the installer.
fs::path VibeBrass::Folder() const {
  std::error_code problem;
  for (const auto& file : Files())
    if (!file.empty() && fs::is_regular_file(fs::u8path(file), problem)) return fs::u8path(file).parent_path();
  return Installed();
}

/// Reading and preparing take some milliseconds for each instrument. It is done at once, so that an offline render that follows has its musicians.
void VibeBrass::Seat(const Paths& files) {
  const std::lock_guard<std::mutex> change(change_);
  Paths now = files;
  vb::Cast cast;
  std::string wrong;
  // What a missing file may be replaced by: one of the same name in the folder of the installer, or beside another file of the session.
  std::vector<fs::path> folders = {Installed()};
  for (const auto& file : files) folders.push_back(fs::u8path(file).parent_path());
  for (std::size_t k = 0; k < now.size(); ++k) {
    if (now[k].empty()) continue;
    const fs::path asked = fs::u8path(now[k]);
    fs::path there;
    for (const auto& folder : folders)
      if (there.empty()) there = vb::whereabouts(asked, folder);
    vb::Opened opened = there.empty() ? vb::Opened{nullptr, "the file is missing"} : vb::open(there);
    cast[k] = std::move(opened.instrument);
    if (cast[k]) now[k] = there.u8string();
    else if (wrong.empty()) wrong = "Musician " + std::to_string(k + 1) + ", " + asked.filename().u8string() + ": " + opened.error;
  }
  try {
    band_.use(cast);
    SetLatency(band_.latency());
  } catch (const std::exception& error) {
    wrong = error.what();
  }
  const std::lock_guard<std::mutex> turn(state_);
  files_ = now;
  message_ = wrong;
}

/// A file that cannot be played changes nobody.
void VibeBrass::SeatOne(int chair, const std::string& file) {
  const vb::Opened opened = file.empty() ? vb::Opened{} : vb::open(fs::u8path(file));      // kept, so that the file is not read twice
  if (!file.empty() && !opened.instrument) {
    const std::lock_guard<std::mutex> turn(state_);
    message_ = fs::u8path(file).filename().u8string() + ": " + opened.error;
    return;
  }
  Paths files = Files();
  files[static_cast<std::size_t>(chair)] = file;
  Seat(files);
  const int mute = vb::number(chair, Each::Mute);
  if (opened.instrument && !opened.instrument->has(static_cast<vb::Mute>(static_cast<int>(band_.get(mute))))) Set(mute, 0);
}

/// Sits an ensemble down: instruments, channels, places and room. What each musician does with the sound stays.
void VibeBrass::Form(const vb::Offered& ensemble) {
  const fs::path folder = Folder(), installed = Installed();
  Paths files;
  for (std::size_t k = 0; k < ensemble.seats.size(); ++k) {
    const std::string name = std::string(ensemble.seats[k].file) + vb::kSuffix;
    std::error_code problem;
    const fs::path own = folder / name;
    files[k] = (fs::is_regular_file(own, problem) || installed.empty() ? own : installed / name).u8string();
  }
  Seat(files);
  const vb::Cast now = band_.cast();
  for (int k = 0; k < vb::kChairs; ++k) {
    Set(vb::number(k, Each::Channel), k < static_cast<int>(ensemble.seats.size()) ? ensemble.seats[static_cast<std::size_t>(k)].channel : k + 1);
    if (const vb::Instrument* i = Of(now, k); i && !i->has(static_cast<vb::Mute>(static_cast<int>(band_.get(k, Each::Mute))))) Set(vb::number(k, Each::Mute), 0);
  }
  Set(vb::number(Whole::Layout), static_cast<int>(ensemble.layout));
  Set(vb::number(Whole::Spacing), ensemble.spacing);
  Set(vb::number(Whole::Hall), static_cast<int>(ensemble.hall));
  Set(vb::number(Whole::ArrayBack), ensemble.back);
  Set(vb::number(Whole::ArrayHeight), ensemble.height);
}

int VibeBrass::First() const {
  const vb::Cast now = band_.cast();
  for (int k = 0; k < vb::kChairs; ++k)
    if (Of(now, k)) return k;
  return -1;
}

// --- state: version, window, parameters, MIDI controllers, files of the musicians

bool VibeBrass::SerializeState(IByteChunk& chunk) const {
  chunk.Put(&kStateVersion);
#if IPLUG_EDITOR
  if (!SerializeEditorState(chunk)) return false;
#else
  const int w = PLUG_WIDTH, h = PLUG_HEIGHT;
  const float zoom = 1.f;
  chunk.Put(&w);
  chunk.Put(&h);
  chunk.Put(&zoom);
#endif
  const int count = NParams();
  chunk.Put(&count);
  if (!SerializeParams(chunk)) return false;
  const int movables = vb::kMovable;
  chunk.Put(&movables);
  for (int k = 0; k < movables; ++k) {
    const int controller = band_.assignments().of(k);
    chunk.Put(&controller);
  }
  const Paths files = Files();
  const int chairs = vb::kChairs;
  chunk.Put(&chairs);
  for (const auto& file : files) chunk.PutStr(file.c_str());
  return true;
}

int VibeBrass::UnserializeState(const IByteChunk& chunk, int start) {
  int version = 0, count = 0, movables = 0, chairs = 0;
  int at = chunk.Get(&version, start);
  if (at < 0 || version < 1 || version > kStateVersion) return -1;
  int w = 0, h = 0;
  float zoom = 0.f;
  at = chunk.Get(&w, at);
  if (at >= 0) at = chunk.Get(&h, at);
  if (at >= 0) at = chunk.Get(&zoom, at);
#if IPLUG_EDITOR
  if (at >= 0) {
    IByteChunk window;
    window.Put(&w);
    window.Put(&h);
    window.Put(&zoom);
    UnserializeEditorState(window, 0);
  }
#endif
  if (at >= 0) at = chunk.Get(&count, at);
  if (at < 0 || count < 0 || count > 10000) return -1;
  for (int k = 0; k < count; ++k) {                    // a session made before a parameter existed has fewer of them
    double value = 0.0;
    at = chunk.Get(&value, at);
    if (at < 0) return -1;
    if (k < NParams() && std::isfinite(value)) GetParam(k)->Set(value);
  }
  for (int k = count; k < NParams(); ++k) GetParam(k)->SetToDefault();
  OnParamReset(kPresetRecall);
  at = chunk.Get(&movables, at);
  if (at < 0 || movables < 0 || movables > 10000) return -1;
  band_.assignments().clear();
  for (int k = 0; k < movables; ++k) {
    int controller = 0;
    at = chunk.Get(&controller, at);
    if (at < 0) return -1;
    if (k < vb::kMovable) band_.assignments().assign(k, controller);
  }
  at = chunk.Get(&chairs, at);
  if (at < 0 || chairs < 0 || chairs > 10000) return -1;
  Paths files;
  for (int k = 0; k < chairs; ++k) {
    WDL_String file;
    at = chunk.GetStr(file, at);
    if (at < 0) return -1;
    if (k < vb::kChairs) files[static_cast<std::size_t>(k)] = file.Get();
  }
  Seat(files);
  return at;
}

// --- sound

/// Everyone in unison listens to the first musician.
void VibeBrass::SendMidiMsgFromUI(const IMidiMsg& message) {
  int who = 0;
#if IPLUG_EDITOR
  who = chosen_;
#endif
  if (band_.get(Whole::Unison) > 0.5) who = std::max(0, First());
  const int channel = std::max(1, static_cast<int>(band_.get(who, Each::Channel)));
  IMidiMsg sent = message;
  sent.mStatus = static_cast<uint8_t>((message.mStatus & 0xF0) | (channel - 1));
  iplug::Plugin::SendMidiMsgFromUI(sent);
}

#if IPLUG_DSP
void VibeBrass::OnReset() {
  band_.prepare(GetSampleRate(), GetBlockSize());
  IPlugProcessor::SetLatency(band_.latency());         // the host asks for it once it has prepared the plug-in: no need to call it
  const auto size = static_cast<std::size_t>(std::max(16, GetBlockSize()));
  if (left_.size() != size) {
    left_.assign(size, 0.0);
    right_.assign(size, 0.0);
  }
}

void VibeBrass::ProcessMidiMsg(const IMidiMsg& message) { band_.midi(message.mOffset, message.mStatus, message.mData1, message.mData2); }

void VibeBrass::ProcessBlock(sample**, sample** outputs, int frames) {
  band_.setOffline(GetRenderingOffline());
  const int channels = NOutChansConnected();
  if constexpr (std::is_same_v<sample, double>) {
    if (channels >= 2) {
      band_.process(reinterpret_cast<double*>(outputs[0]), reinterpret_cast<double*>(outputs[1]), frames);
      return;
    }
  }
  const int longest = static_cast<int>(left_.size());
  for (int at = 0; at < frames && longest > 0; at += longest) {
    const int n = std::min(longest, frames - at);
    band_.process(left_.data(), right_.data(), n);
    for (int i = 0; i < n; ++i) {
      const auto k = static_cast<std::size_t>(i);
      if (channels >= 2) {
        outputs[0][at + i] = static_cast<sample>(left_[k]);
        outputs[1][at + i] = static_cast<sample>(right_[k]);
      } else if (channels == 1) outputs[0][at + i] = static_cast<sample>(0.5 * (left_[k] + right_[k]));
    }
  }
}
#endif

// --- window

#if IPLUG_EDITOR
void VibeBrass::Layout(IGraphics* graphics) {
  using namespace controls;
  graphics->AttachCornerResizer(EUIResizerMode::Scale, false);
  graphics->EnableMouseOver(true);
  graphics->EnableTooltips(true);
  graphics->LoadFont(theme::kRegular, ROBOTO_FN);
  graphics->LoadFont(theme::kBold, ROBOTO_BOLD_FN);
  graphics->AttachPopupMenuControl(theme::Text());
  graphics->AttachTextEntryControl();
  graphics->AttachPanelBackground(theme::kBack);

  IRECT area = graphics->GetBounds().GetPadded(-12.f);
  IRECT header = area.ReduceFromTop(30.f);
  graphics->AttachControl(new Live(header.ReduceFromLeft(110.f), theme::Title(), [] { return Live::Line{"VibeBrass"}; }));
  graphics->AttachControl(new Menu(header.ReduceFromLeft(280.f), "", "Ready-made ensembles: instruments, channels, places and room. Then change what you like.",
      [this] { return Ensemble(); },
      [] {
        std::vector<std::string> names;
        for (const auto& e : vb::offered()) names.emplace_back(e.name);
        return names;
      },
      [this](int k) { Form(vb::offered()[static_cast<std::size_t>(k)]); }));
  graphics->AttachControl(new Button(header.ReduceFromRight(60.f), "Stop", "Every note stops, if one hangs.", [this] { band_.stop(); }));

  // The musicians. A file that is dropped goes to the one under the mouse, or to the one that is chosen.
  area.ReduceFromTop(10.f);
  const IRECT seats = area.ReduceFromTop(58.f);
  for (int k = 0; k < vb::kChairs; ++k)
    graphics->AttachControl(new controls::Seat(seats.GetGridCell(0, k, 1, vb::kChairs).GetHPadded(-2.f), "Musician. The name opens the list of instruments (.vbinst); a file can be dropped here.",
        [this, k] { return Look(k); }, [this, k] { Choose(k); },
        [this] {
          std::vector<std::string> names = {"Nobody", "Open a file..."};
          found_ = vb::listed(Folder());
          for (const auto& x : found_) names.push_back(x.name);
          return names;
        },
        [this, k, graphics](int item) {
          if (item == 0) SeatOne(k, "");
          else if (item == 1) {
            WDL_String file, folder;
            folder.Set(Folder().u8string().c_str());
            graphics->PromptForFile(file, folder, EFileAction::Open, vb::kSuffix + 1, [this, k](const WDL_String& picked, const WDL_String&) {
              if (picked.GetLength()) SeatOne(k, picked.Get());
            });
          } else if (static_cast<std::size_t>(item) - 2 < found_.size()) SeatOne(k, found_[static_cast<std::size_t>(item) - 2].file.u8string());
        }));
  graphics->SetDropHandlerFunc([this, seats](const std::vector<const char*>& paths, float x, float y) {
    int who = seats.Contains(x, y) ? std::min(vb::kChairs - 1, static_cast<int>((x - seats.L) / seats.W() * vb::kChairs)) : chosen_;
    for (std::size_t k = 0; k < paths.size() && who < vb::kChairs; ++k, ++who) SeatOne(who, paths[k]);
    return true;
  });

  area.ReduceFromTop(8.f);
  const IRECT status = area.ReduceFromBottom(22.f);
  area.ReduceFromBottom(4.f);
  graphics->AttachControl(new Keys(area.ReduceFromBottom(106.f), [this] { return band_.playing(chosen_); }), kTagKeyboard);
  area.ReduceFromBottom(8.f);
  const IRECT around = area.ReduceFromBottom(196.f);
  area.ReduceFromBottom(8.f);
  graphics->AttachControl(new IPanelControl(area, theme::kPanel));
  graphics->AttachControl(new IPanelControl(around, theme::kPanel));

  // The names of an enumerated parameter, for a menu that can change its parameter.
  const auto choice = [&](const IRECT& bounds, std::function<int()> param, const char* label, const char* help, std::function<bool(int)> has = {}, bool moved = true) {
    auto* menu = new Menu(bounds, label, help,
        [this, param] {
          WDL_String now;
          GetParam(param())->GetDisplay(now);
          return std::string(now.Get());
        },
        [this, param, has] {
          std::vector<std::string> names;
          for (int k = 0; k < GetParam(param())->NDisplayTexts(); ++k)
            if (!has || has(k)) names.emplace_back(GetParam(param())->GetDisplayTextAtIdx(k));
          return names;
        },
        [this, param, has](int item) {
          for (int k = 0; k < GetParam(param())->NDisplayTexts(); ++k)
            if ((!has || has(k)) && item-- == 0) return Set(param(), k);
        },
        moved ? static_cast<Controllers*>(this) : nullptr, param());
    graphics->AttachControl(menu);
    return menu;
  };

  // --- the musician who is chosen
  IRECT row = area.GetPadded(-12.f);
  IRECT menus = row.ReduceFromLeft(290.f);
  const IRECT middle = menus.GetCentredInside(menus.W(), 48.f);
  IRECT boxes = middle;
  channel_ = choice(boxes.ReduceFromLeft(68.f), [this] { return vb::number(chosen_, Each::Channel); }, "Channel", "MIDI channel of this musician. Those who share one play in unison.", {}, false);
  boxes.ReduceFromLeft(8.f);
  articulation_ = choice(boxes.ReduceFromLeft(110.f), [this] { return vb::number(chosen_, Each::Articulation); }, "Articulation", "The first ten green keys of the keyboard choose it too, without a sound.");
  boxes.ReduceFromLeft(8.f);
  mute_ = choice(boxes, [this] { return vb::number(chosen_, Each::Mute); }, "Mute", "The green keys after those of the articulations choose it too. A horn can be stopped by hand.",
                 [this](int k) {
                   const vb::Cast now = band_.cast();
                   const vb::Instrument* i = Of(now, chosen_);
                   return i ? i->has(static_cast<vb::Mute>(k)) : k == 0;
                 });
  IRECT right = row.ReduceFromRight(92.f);
  graphics->AttachControl(new Button(right.GetCentredInside(92.f, 28.f), "All alike", "Gives the articulation, the mute and the knobs of this musician, but not the level, to all the others.", [this] { ShareSettings(); }));
  row.ReduceFromLeft(14.f);
  row.ReduceFromRight(14.f);
  own_.clear();
  constexpr int kOwn = 7;
  const auto own = [&](Each x, const char* label, const char* help) {
    auto* knob = new Knob(row.GetGridCell(0, static_cast<int>(own_.size()), 1, kOwn).GetHPadded(-3.f), vb::number(chosen_, x), label, help, *this);
    graphics->AttachControl(knob);
    own_.emplace_back(knob, x);
  };
  own(Each::Breath, "Breath", "How loud the musician plays, from pp to fff (breath controller). It does not start the notes. Without a controller it stays where the knob is.");
  own(Each::Vibrato, "Vibrato", "Depth (mod wheel)");
  own(Each::AutoVibrato, "Auto vib.", "A vibrato that comes by itself on the long notes");
  own(Each::VibratoRate, "Vib. rate", "Half way: the usual rate");
  own(Each::Brightness, "Brightness", "Dark at the left, bright at the right, for the same loudness. Half way: between the two");
  own(Each::Hand, "Plunger", "How open the hand holds the plunger, for a wah-wah. It moves nothing without this mute.");
  own(Each::Level, "Level", "Of this musician in the ensemble. 0 dB: the balance of the real instruments");

  // --- all of them: the plan of the room on the left
  IRECT below = around.GetPadded(-12.f);
  graphics->AttachControl(new Plan(below.ReduceFromLeft(300.f), "The room from above. Drag the microphones (white); a click on a musician chooses them.", [this] { return LookAround(); },
      [this](double back) { Set(vb::number(Whole::ArrayBack), back); },
      [this](int player) {
        const vb::Cast now = band_.cast();
        for (int k = 0; k < vb::kChairs; ++k)
          if (Of(now, k) && player-- == 0) return Choose(k);
      }));
  below.ReduceFromLeft(14.f);
  IRECT line = below.ReduceFromTop(48.f);
  const auto one = [&](float width, Whole x, const char* label, const char* help) {
    choice(line.ReduceFromLeft(width), [x] { return vb::number(x); }, label, help);
    line.ReduceFromLeft(10.f);
  };
  one(130.f, Whole::Layout, "Layout", "How the musicians stand on the stage");
  one(140.f, Whole::Hall, "Room", "Off: the musicians alone. Else they play in a room, in front of the microphones.");
  one(140.f, Whole::Array, "Microphones", "The usual pairs, the Decca tree and Mid-Side, in front of the stage");
  one(100.f, Whole::Unison, "Unison", "On: everyone plays what the first musician is given, in the octave that suits their instrument.");
  below.ReduceFromTop(10.f);
  shared_.clear();
  constexpr int kShared = 10;
  const auto shared = [&](Whole x, const char* label, const char* help) {
    auto* knob = new Knob(below.GetGridCell(0, static_cast<int>(shared_.size()), 1, kShared).GetHPadded(-2.f), vb::number(x), label, help, *this);
    graphics->AttachControl(knob);
    shared_.emplace_back(knob, x);
  };
  shared(Whole::Human, "Humanise", "How freely they play, in unison or not: starts, lengths, tuning, dynamics. At 0 they are exactly together.");
  shared(Whole::Variation, "R. robin", "Round robin: each note is attacked a little differently from the last one. At 0, the same key always makes the same gesture.");
  shared(Whole::Equal, "In tune", "At the left, the harmonics of the real instruments, a little out of tune. At the right, equal temperament.");
  shared(Whole::Noise, "Noises", "Breath, valves and slides");
  shared(Whole::Spacing, "Spacing", "Between two musicians");
  shared(Whole::ArrayBack, "Mic. dist.", "From the conductor towards the hall");
  shared(Whole::ArrayHeight, "Mic. height", "Above the floor. A low ceiling stops the microphones.");
  shared(Whole::RoomLevel, "Room level", "Reflections and reverberation. 0 dB: the balance of the real room.");
  shared(Whole::BendRange, "Bend", "Semitones at the end of the pitch wheel");
  shared(Whole::Volume, "Volume", "Of the output. It changes nothing in the instruments.");

  graphics->AttachControl(new Live(status, theme::Text(theme::kDim, EAlign::Near, 13.f), [this] { return Status(); }));
  graphics->SetQwertyMidiKeyHandlerFunc([graphics](const IMidiMsg& message) {
    graphics->GetControlWithTag(kTagKeyboard)->As<IVKeyboardControl>()->SetNoteFromMidi(message.NoteNumber(), message.StatusMsg() == IMidiMsg::kNoteOn);
  });
  Arrange();
}

/// Turns the controls to the musician who is chosen, and to what is there.
void VibeBrass::Arrange() {
  IGraphics* graphics = GetUI();
  if (!graphics || own_.empty()) return;
  arranged_ = band_.cast();
  room_ = band_.get(Whole::Hall) > 0.5;
  const vb::Instrument* now = Of(arranged_, chosen_);
  channel_->Follow(vb::number(chosen_, Each::Channel));
  articulation_->Follow(vb::number(chosen_, Each::Articulation));
  mute_->Follow(vb::number(chosen_, Each::Mute));
  for (const auto& [knob, x] : own_) {
    knob->Follow(vb::number(chosen_, x));
    knob->SetDisabled(x == Each::Hand && !(now && now->has(vb::Mute::Plunger)));
  }
  for (const auto& [knob, x] : shared_)
    if (x == Whole::ArrayBack || x == Whole::ArrayHeight || x == Whole::RoomLevel) knob->SetDisabled(!room_);
  controls::Keys::Range range;
  if (now) {
    const vb::Switches switches(*now);
    range = {now->lowest, now->highest, switches.first, switches.count};
  }
  graphics->GetControlWithTag(kTagKeyboard)->As<controls::Keys>()->Show(range);
  graphics->SetAllControlsDirty();
}

void VibeBrass::Choose(int chair) {
  if (chair == chosen_) return;
  chosen_ = chair;
  Arrange();
}

void VibeBrass::ShareSettings() {
  const vb::Cast now = band_.cast();
  for (int k = 0; k < vb::kChairs; ++k) {
    if (k == chosen_) continue;
    for (int x = static_cast<int>(Each::Articulation); x < vb::kEach; ++x) {
      const Each what = static_cast<Each>(x);
      const double value = GetParam(vb::number(chosen_, what))->Value();
      if (const vb::Instrument* i = Of(now, k); what == Each::Mute && i && !i->has(static_cast<vb::Mute>(static_cast<int>(value)))) continue;
      Set(vb::number(k, what), value);
    }
  }
}

/// The one that is seated, by its instruments and channels.
std::string VibeBrass::Ensemble() const {
  const Paths files = Files();
  int seated = 0;
  for (const auto& file : files) seated += !file.empty();
  for (const auto& e : vb::offered()) {
    bool same = seated == static_cast<int>(e.seats.size());
    for (std::size_t k = 0; same && k < e.seats.size(); ++k)
      same = fs::u8path(files[k]).stem() == e.seats[k].file && static_cast<int>(band_.get(static_cast<int>(k), Each::Channel)) == e.seats[k].channel;
    if (same) return e.name;
  }
  return seated ? "Ensemble of " + std::to_string(seated) : "Choose an ensemble";
}

controls::Seat::Shown VibeBrass::Look(int chair) const {
  controls::Seat::Shown out;
  const vb::Cast now = band_.cast();
  const vb::Instrument* instrument = Of(now, chair);
  const int channel = static_cast<int>(band_.get(chair, Each::Channel)), playing = band_.playing(chair);
  out.number = std::to_string(chair + 1);
  out.chosen = chair == chosen_;
  out.empty = !instrument;
  if (instrument) {
    out.channel = band_.get(Whole::Unison) > 0.5 ? "unison" : channel ? "ch " + std::to_string(channel) : "all ch";
    if (playing >= 0) out.note = vb::noteName(playing);
    out.instrument = instrument->name;
  } else out.instrument = Files()[static_cast<std::size_t>(chair)].empty() ? "Nobody" : "Missing file";
  return out;
}

controls::Plan::Shown VibeBrass::LookAround() const {
  controls::Plan::Shown out;
  const vb::Scene scene = band_.scene();
  if (scene.hall == vb::Hall::None) return out;
  const vb::HallShape& h = vb::hall(scene.hall);
  const vb::Point m = vb::microphonePlace(scene);
  out.any = true;
  out.width = h.space.width, out.length = h.space.length;
  out.conductor[0] = h.conductor[0], out.conductor[1] = h.conductor[1];
  out.microphones[0] = m[0], out.microphones[1] = m[1];
  out.angle = scene.array == vb::Array::ORTF ? 110.0 : scene.array == vb::Array::AB || scene.array == vb::Array::DeccaTree || scene.array == vb::Array::MidSide ? 0.0 : 90.0;
  const vb::Cast now = band_.cast();
  std::vector<int> chairs;
  for (int k = 0; k < vb::kChairs; ++k)
    if (Of(now, k)) chairs.push_back(k);
  if (chairs.empty()) return out;
  const auto seats = vb::seats(scene.layout, scene.spacing, static_cast<int>(chairs.size()));
  for (std::size_t k = 0; k < chairs.size(); ++k)
    out.players.push_back({std::clamp(h.conductor[0] + seats[k].x, vb::kGap, h.space.width - vb::kGap), std::clamp(h.conductor[1] + seats[k].y, vb::kGap, h.space.length - vb::kGap),
                           seats[k].yaw, chairs[k] == chosen_});
  return out;
}

controls::Live::Line VibeBrass::Status() const {
  using controls::Live;
  {
    const std::lock_guard<std::mutex> turn(state_);
    if (!message_.empty()) return Live::Line{message_, true};
  }
  if (const int waits = band_.assignments().learning(); waits >= 0) {
    const int param = waits < vb::kEach ? chosen_ * vb::kEach + waits : kFirstWhole + waits - vb::kEach;
    const std::string name = GetParam(param)->GetName();
    return Live::Line{"MIDI learn: move the controller for " + (waits < vb::kEach ? name.substr(2) : name) + ". A right click on the control cancels."};
  }
  if (First() < 0) return Live::Line{"Choose an ensemble, or the instrument of a musician. Instruments are made with \"Export to plug-in\" in the Play tab of VibeBrass."};
  std::string text = "Load " + std::to_string(static_cast<int>(std::lround(100.0 * band_.load()))) + " %";
  if (const int refused = band_.refused())
    text += "     Refused notes: " + std::to_string(refused) + " (last one " + vb::noteName(band_.refusedNote()) + ", musician " + std::to_string(band_.refusedBy() + 1) + ")";
  if (const int faults = band_.faults()) text += "     Restarted: " + std::to_string(faults);
  return Live::Line{text, band_.load() > 0.9};
}

int VibeBrass::Chosen(int param) const { return band_.assignments().of(movable(param)); }

int VibeBrass::Usual(int param) const { return vb::usualController(movable(param)); }

void VibeBrass::Choose(int param, int controller) {
  if (Learning(param)) band_.assignments().cancel();
  band_.assignments().assign(movable(param), controller);
}

bool VibeBrass::Learning(int param) const { return band_.assignments().learning() == movable(param); }

void VibeBrass::Learn(int param, bool yes) {
  if (yes) band_.assignments().learn(movable(param));
  else band_.assignments().cancel();
}
#endif
