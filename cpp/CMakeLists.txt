# The C++ side of VibeBrass: the reader of exported instruments, the engine that plays them in the plug-in, and their tools. The Python program does
# not use any of it.
#
#   cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build/cpp --config Release
cmake_minimum_required(VERSION 3.16)
project(VibeBrassCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The filters of the bells are two to three times faster with AVX2, which processors have had since about 2013. A build with it does not run on
# older ones.
option(VIBEBRASS_AVX2 "Use AVX2 and FMA" ON)

function(vibebrass_flags target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 $<$<BOOL:${VIBEBRASS_AVX2}>:/arch:AVX2 /fp:contract>)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra $<$<BOOL:${VIBEBRASS_AVX2}>:-mavx2 -mfma>)
  endif()
endfunction()

find_package(Threads REQUIRED)

add_library(vibebrass_engine STATIC
  engine/Ensemble.cpp engine/Helper.cpp engine/Instrument.cpp engine/Kernel.cpp engine/Musician.cpp engine/Performer.cpp engine/Placement.cpp
  engine/Resampler.cpp engine/Room.cpp)
target_include_directories(vibebrass_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine ${CMAKE_CURRENT_SOURCE_DIR}/adapters)
target_link_libraries(vibebrass_engine PUBLIC Threads::Threads $<$<BOOL:${WIN32}>:avrt>)
set_target_properties(vibebrass_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
vibebrass_flags(vibebrass_engine)

# What a plug-in needs around the engine, without any plug-in library.
add_library(vibebrass_band STATIC adapters/Band.cpp adapters/Library.cpp)
target_link_libraries(vibebrass_band PUBLIC vibebrass_engine)
set_target_properties(vibebrass_band PROPERTIES POSITION_INDEPENDENT_CODE ON)
vibebrass_flags(vibebrass_band)

# A plug-in that takes this directory in only needs the libraries.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  return()
endif()

foreach(tool tools/play_performer tools/play_band tools/measure_load tests/library tests/stage tests/stress)
  get_filename_component(name ${tool} NAME)
  add_executable(${name} ${tool}.cpp)
  target_link_libraries(${name} PRIVATE vibebrass_band)
  vibebrass_flags(${name})
endforeach()
