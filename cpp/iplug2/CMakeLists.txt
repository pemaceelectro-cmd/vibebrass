# The VibeBrass plug-in, with iPlug2: VST3, CLAP and a standalone application.
#
#   cd cpp/iplug2
#   cmake --preset vs2026
#   cmake --build --preset release            the result is in build/plugin/out
#
# iPlug2, with the VST3 and CLAP SDKs, is expected in dependencies/iPlug2. -DIPLUG2_DIR=<path> takes another copy.
# On Windows, the application also needs the ASIO SDK of Steinberg in dependencies/asio; -DASIO_SDK_DIR=<path> takes another copy.
cmake_minimum_required(VERSION 3.21)
project(VibeBrass VERSION 0.1.7 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# iPlug2 links the static runtime: every library must do the same.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(IPLUG2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../dependencies/iPlug2" CACHE PATH "iPlug2 root directory")
if(NOT EXISTS "${IPLUG2_DIR}/iPlug2.cmake")
  message(FATAL_ERROR "iPlug2 not found in ${IPLUG2_DIR}. Put it in the folder dependencies/iPlug2: dependencies/README.md says how.")
endif()

option(IPLUG_DEPLOY_PLUGINS "Copy the plug-ins to the folders of the system" OFF)
set(VIBEBRASS_FORMATS APP VST3 CLAP CACHE STRING "Formats to build")

# iPlug2 comes with these folders almost empty: its scripts fill them.
set(sdks "${IPLUG2_DIR}/Dependencies/IPlug")
if((VST3 IN_LIST VIBEBRASS_FORMATS AND NOT EXISTS "${sdks}/VST3_SDK/pluginterfaces")
   OR (CLAP IN_LIST VIBEBRASS_FORMATS AND NOT (EXISTS "${sdks}/CLAP_SDK/include" AND EXISTS "${sdks}/CLAP_HELPERS/include")))
  message(FATAL_ERROR "The VST3 or CLAP SDK is missing in ${sdks}. dependencies/README.md says how to download them.")
endif()

include(${IPLUG2_DIR}/iPlug2.cmake)
find_package(iPlug2 REQUIRED)

# RtAudio, in iPlug2, carries ASIO files of 2013 from before Steinberg offered the GPL v3. The same files of the SDK of 2025, which can be used under
# the GPL v3, take their place in the application.
if(WIN32 AND APP IN_LIST VIBEBRASS_FORMATS)
  set(ASIO_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../dependencies/asio" CACHE PATH "Steinberg ASIO SDK (https://github.com/audiosdk/asio)")
  if(NOT EXISTS "${ASIO_SDK_DIR}/common/asio.h")
    message(FATAL_ERROR "ASIO SDK not found in ${ASIO_SDK_DIR}. Put it in the folder dependencies/asio: dependencies/README.md says how.")
  endif()
  # All in one folder with the adapter of RtAudio (public domain), so that no file finds an old header beside it.
  set(asio "${CMAKE_BINARY_DIR}/asio")
  foreach(file common/asio.h common/asiosys.h common/asiodrvr.h common/iasiodrv.h
               host/asiodrivers.h host/asiodrivers.cpp host/ginclude.h host/pc/asiolist.h host/pc/asiolist.cpp)
    get_filename_component(name ${file} NAME)
    configure_file("${ASIO_SDK_DIR}/${file}" "${asio}/${name}" COPYONLY)
  endforeach()
  # RtAudio keeps its own list of drivers and leaves `asioDrivers` empty: without this test, ASIOExit() crashes as soon as ASIO is chosen.
  file(READ "${ASIO_SDK_DIR}/common/asio.cpp" text)
  string(REPLACE "asioDrivers->removeCurrentDriver();"
                 "if (asioDrivers) asioDrivers->removeCurrentDriver();   // test added by VibeBrass" fixed "${text}")
  if(fixed STREQUAL text)
    message(FATAL_ERROR "asio.cpp of this ASIO SDK is not as expected: ASIOExit() must be checked.")
  endif()
  file(CONFIGURE OUTPUT "${asio}/asio.cpp" CONTENT "${fixed}" @ONLY)
  foreach(name iasiothiscallresolver.h iasiothiscallresolver.cpp)
    configure_file("${RTAUDIO_DIR}/include/${name}" "${asio}/${name}" COPYONLY)
  endforeach()

  get_target_property(sources iPlug2::APP INTERFACE_SOURCES)
  set(replaced 0)
  foreach(name asio.cpp asiodrivers.cpp asiolist.cpp iasiothiscallresolver.cpp)
    if("${RTAUDIO_DIR}/include/${name}" IN_LIST sources)
      math(EXPR replaced "${replaced} + 1")
    endif()
    list(REMOVE_ITEM sources "${RTAUDIO_DIR}/include/${name}")
    list(APPEND sources "${asio}/${name}")
  endforeach()
  if(NOT replaced EQUAL 4)
    message(FATAL_ERROR "This iPlug2 does not list its ASIO files as expected: the old ones could stay in the application.")
  endif()
  set_target_properties(iPlug2::APP PROPERTIES INTERFACE_SOURCES "${sources}")
  target_include_directories(iPlug2::APP BEFORE INTERFACE "${asio}")
  # The list of drivers of the SDK is written for char, not for wchar_t.
  if(MSVC)
    set_source_files_properties("${asio}/asiolist.cpp" "${asio}/asiodrivers.cpp" PROPERTIES COMPILE_OPTIONS "/UUNICODE;/U_UNICODE")
  endif()
endif()

add_subdirectory(.. engine)

iplug_add_plugin(VibeBrass
  SOURCES
    VibeBrass.cpp
    VibeBrass.h
    Controls.cpp
    Controls.h
    Theme.h
    config.h
    resources/resource.h
  RESOURCES
    resources/fonts/Roboto-Regular.ttf
    resources/fonts/Roboto-Bold.ttf
  LINK
    vibebrass_band
  FORMATS ${VIBEBRASS_FORMATS}
)

# The formats have the same name: each needs its own place for the files that the linker writes beside them, or they fail in a parallel build.
foreach(format app vst3 clap)
  if(TARGET VibeBrass-${format})
    set_target_properties(VibeBrass-${format} PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/${format}")
    # The controls open their right-click menu themselves (Controls.cpp): that of IGraphics stays closed in the VST3 hosts that have none of
    # their own. IGraphics.cpp must see it too, and does not read config.h.
    target_compile_definitions(VibeBrass-${format} PRIVATE IGRAPHICS_NO_CONTEXT_MENU)
    # One MIDI channel for each musician, with its own controllers: iPlug2 hands over those of the first channel only.
    target_compile_definitions(VibeBrass-${format} PRIVATE VST3_NUM_MIDI_IN_CHANS=16 VST3_NUM_CC_CHANS=16)
  endif()
endforeach()
