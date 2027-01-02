// VibeBrass plug-in configuration (read by iPlug2 and by the resource compiler).
#define PLUG_NAME "VibeBrass"
#define PLUG_MFR "VibeOrgan"
#define PLUG_VERSION_HEX 0x00000106
#define PLUG_VERSION_STR "0.1.6"
#define PLUG_UNIQUE_ID 'VbBr'
#define PLUG_MFR_ID 'VbOr'
#define PLUG_URL_STR "https://github.com/pemaceelectro-cmd/vibebrass"
#define PLUG_EMAIL_STR ""
#define PLUG_COPYRIGHT_STR "Copyright 2026 VibeOrgan - GPL v3"
#define PLUG_CLASS_NAME VibeBrass

#define BUNDLE_NAME "VibeBrass"
#define BUNDLE_MFR "VibeOrgan"
#define BUNDLE_DOMAIN "com"

#define SHARED_RESOURCES_SUBPATH "VibeBrass"

#define PLUG_CHANNEL_IO "0-2"

#define PLUG_LATENCY 0
#define PLUG_TYPE 1
#define PLUG_DOES_MIDI_IN 1
#define PLUG_DOES_MIDI_OUT 0
#define PLUG_DOES_MPE 0
#define PLUG_DOES_STATE_CHUNKS 1
#define PLUG_HAS_UI 1
#define PLUG_WIDTH 1000
#define PLUG_HEIGHT 612
#define PLUG_FPS 60
#define PLUG_SHARED_RESOURCES 0
#define PLUG_HOST_RESIZE 0

#define AUV2_ENTRY VibeBrass_Entry
#define AUV2_ENTRY_STR "VibeBrass_Entry"
#define AUV2_FACTORY VibeBrass_Factory
#define AUV2_VIEW_CLASS VibeBrass_View
#define AUV2_VIEW_CLASS_STR "VibeBrass_View"

#define AAX_TYPE_IDS 'VBB1', 'VBB2'
#define AAX_PLUG_MFR_STR "VibeOrgan"
#define AAX_PLUG_NAME_STR "VibeBrass\nVBBR"
#define AAX_DOES_AUDIOSUITE 0
#define AAX_PLUG_CATEGORY_STR "Synth"

#define VST3_SUBCATEGORY "Instrument|Synth"

#define CLAP_MANUAL_URL "https://github.com/pemaceelectro-cmd/vibebrass/blob/main/docs/PLUGIN.md"
#define CLAP_SUPPORT_URL "https://github.com/pemaceelectro-cmd/vibebrass/issues"
#define CLAP_DESCRIPTION "Brass instruments computed from their physics: trumpets, horns, trombones, tubas, up to eight musicians in a room"
#define CLAP_FEATURES "instrument", "synthesizer", "stereo"

#define APP_NUM_CHANNELS 2
#define APP_N_VECTOR_WAIT 0
#define APP_MULT 1
#define APP_COPY_AUV3 0
#define APP_SIGNAL_VECTOR_SIZE 64

#define ROBOTO_FN "Roboto-Regular.ttf"
#define ROBOTO_BOLD_FN "Roboto-Bold.ttf"
